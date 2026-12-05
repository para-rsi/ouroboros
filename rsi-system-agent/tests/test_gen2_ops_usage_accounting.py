from dataclasses import replace
import json
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest

from integrations.gen2_ops.usage_accounting import UsageSource, reconcile_cost, scan_workspace, write_backfill
from rsi_agent.director_budget import ModelBudget
from rsi_agent.director_native import _record_subscription_usage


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

    def codex_rollout(self, source, *events, directory="sessions", session="session-fixture"):
        file = source.workspace / f".agent-home/{directory}/2026/12/05/rollout-{session}.jsonl"
        write_jsonl(file, {"type": "session_meta", "payload": {"id": session}}, *events)
        return file

    def native_invocation(self, source, owner, number, session, auth):
        directory = source.native_root / owner
        if number > 1:
            directory /= f"round-{number}"
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "SPEC.json").write_text(json.dumps({
            "owner": owner, "native_invocation": number, "workspace": str(source.workspace), "auth_mode": auth,
        }))
        (directory / "EXIT.json").write_text(json.dumps({"session_id": session, "auth_mode": auth}))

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

    def test_codex_cumulative_reports_keep_only_delta_tail_not_yet_included(self):
        self.codex_rollout(
            self.u,
            token_event(usage_row(10, 2, 3), usage_row(10, 2, 3)),
            token_event(None, usage_row(3, 1, 1)),
            token_event(usage_row(13, 3, 4), usage_row(3, 1, 1)),
            token_event(None, usage_row(4, 1, 1)),
            {"type": "token_usage_record", "payload": {"thread_token_usage": usage_row(13, 3, 4)}},
            token_event(None, usage_row(5, 2, 2)),
        )
        result = scan_workspace(self.u)
        self.assertEqual((result["input_tokens"], result["output_tokens"], result["cached_input_tokens"],
                          result["model_calls"]), (22, 6, 7, 4))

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

    def test_mixed_subscription_gateway_switch_reconciles_sessions_and_is_idempotent(self):
        source = replace(self.codex, native_root=self.root / "native")
        for owner, number, session, auth, tokens in (
            ("director-1", 1, "subscription-a", "chatgpt", (20, 4)),
            ("director-1", 2, "gateway-b", "gateway", (30, 6)),
            ("director-2", 1, "subscription-c", "chatgpt", (10, 2)),
        ):
            self.native_invocation(source, owner, number, session, auth)
            self.codex_rollout(source, token_event(usage_row(*tokens), None), session=session)
        cost = {"input_tokens": 35, "output_tokens": 7, "requests": [
            # A legacy gateway row owned by the same director as the prior subscription.
            {"owner": "director-1", "protocol": "responses", "usage": usage_row(30, 6)},
            {"owner": "director-2", "protocol": "codex_subscription", "usage": usage_row(5, 1),
             "session_id": "subscription-c", "native_invocation": 1},
        ]}
        for metered in (False, True):
            selected = replace(source, gateway_metered=metered)
            result = reconcile_cost(cost, [selected])
            self.assertEqual((result["input_tokens"], result["output_tokens"]), (60, 12))
            report = result["isolated_usage"]["sources"][0]
            self.assertEqual(report["added_tokens"], {"input_tokens": 25, "output_tokens": 5})
            self.assertEqual(report["session_reconciliation"], {"backfilled": 2, "covered_by_gateway": 1})
            self.assertEqual(reconcile_cost(result, [selected]), result)
        historical = reconcile_cost(cost, [replace(source, native_root=None, ledger_owners=("director-2",))])
        self.assertEqual(historical["input_tokens"], 35)
        self.assertEqual(historical["isolated_usage"]["sources"][0]["reconciliation"],
                         "ledger_coverage_unresolved")

    def test_reused_owner_needs_invocation_identity_when_route_alone_is_ambiguous(self):
        source = replace(self.codex, native_root=self.root / "native")
        for number in (1, 2):
            session = f"subscription-{number}"
            self.native_invocation(source, "director-1", number, session, "chatgpt")
            self.codex_rollout(source, token_event(usage_row(10, 2), None), session=session)
        request = {"owner": "director-1", "protocol": "codex_subscription", "usage": usage_row(5, 1)}
        cost = {"input_tokens": 5, "output_tokens": 1, "requests": [request]}
        result = reconcile_cost(cost, [source])
        self.assertEqual(result["input_tokens"], 5)
        self.assertEqual(result["isolated_usage"]["sources"][0]["session_reconciliation"],
                         {"ledger_coverage_unresolved": 2})
        request["native_invocation"] = 2
        result = reconcile_cost(cost, [source])
        self.assertEqual((result["input_tokens"], result["output_tokens"]), (20, 4))

    def test_native_accounting_producers_stamp_the_ledger_before_reconciliation(self):
        root = self.root / "run"
        source = replace(self.codex, native_root=root / "native")
        owner = "director-1"
        self.native_invocation(source, owner, 1, "subscription-fixture", "chatgpt")
        evidence = source.native_root / owner
        (evidence / "EXIT.json").write_text(json.dumps({
            "session_id": "subscription-fixture", "auth_mode": "chatgpt", "usage": usage_row(20, 4),
        }))
        config = {"started_epoch": time.time(), "backend": "native", "model": {"name": "fixture"},
                  "budget": {"deadline_epoch": time.time() + 60, "max_output_tokens": 512}}
        budget = ModelBudget(root, config)
        self.addCleanup(budget.close)
        controller = SimpleNamespace(config=config, state={}, budget=budget)
        _record_subscription_usage(controller, owner, evidence)
        budget.owner_invocations[owner] = 2
        gateway_request = budget.reserve(owner, 48, meter_api=False)
        self.assertEqual(gateway_request["native_invocation"], 2)
        row = json.loads((root / "COST.json").read_text())["requests"][0]
        self.assertEqual((row["session_id"], row["native_invocation"], row["protocol"]),
                         ("subscription-fixture", 1, "codex_subscription"))

    def test_invalid_cost_objects_and_protocols_are_reported_explicitly(self):
        self.codex_rollout(self.codex, token_event(usage_row(25, 5), None))
        for invalid in (None, [], {"original_tokens": None}, {"original_tokens": "legacy-invalid"}):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "isolated_usage or original_tokens"):
                reconcile_cost({**self.cost, "isolated_usage": invalid}, [self.codex])
        for protocol in ([], {}, 1, None):
            self.cost["requests"][0]["protocol"] = protocol
            report = reconcile_cost(self.cost, [self.codex])["isolated_usage"]["sources"][0]
            self.assertEqual(report["reconciliation"], "ledger_coverage_unresolved")
            self.assertEqual(report["added_tokens"], {"input_tokens": 0, "output_tokens": 0})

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


def test_relay_counts_interrupted_and_unattributed_requests_without_claiming_their_tokens(tmp_path):
    audit = tmp_path / "model.relay.jsonl"
    source = UsageSource("gen2.1", tmp_path / "state", "pi", gateway_metered=True, ledger_owners=("gen2.1",))
    write_jsonl(source.workspace / ".agent-home/sessions/session.jsonl",
                {"type": "session", "id": "retained"},
                {"type": "message", "message": {"role": "assistant",
                 "usage": {"input": 11, "output": 5, "cacheRead": 4, "cacheWrite": 1, "reasoning": 2}}})
    turn = dict(started_at=10, finished_at=20, usage_owner="gen2.1",
                invocation=1, execution_id="invocation-id", session_id="retained")
    complete = dict(timestamp=12, request_started_at=11, method="POST", path="/v1/responses", status=200,
                    stream_complete=True, upstream_response_id="resp-1", upstream_model="served-model",
                    usage=dict(input_tokens=16, output_tokens=5, cached_input_tokens=4,
                               cache_write_input_tokens=1, reasoning_output_tokens=2))
    write_jsonl(audit, complete)
    original = {"requests": []}
    kwargs = dict(relay_path=audit, relay_turns=[turn])
    report = reconcile_cost(original, [source], **kwargs)
    assert report["request_count"] == 1 and report["input_tokens"] == 16
    assert report["reasoning_output_tokens"] == 2
    assert report["isolated_usage"]["sources"][0]["reconciliation"] == "reconciled_zero_tariff"
    assert reconcile_cost(report, [source], **kwargs) == report

    write_jsonl(audit, complete, {**complete, "request_started_at": 4},
                {**complete, "request_started_at": 16, "upstream_response_id": "partial", "stream_complete": False})
    report = reconcile_cost(original, [source], **kwargs)
    assert report["request_count"] == 2 and report["input_tokens"] == 16
    assert report["relay_usage"]["unattributed_requests"] == 1
    assert report["relay_usage"]["verified_requests"] == 1
    assert report["isolated_usage"]["sources"][0]["reconciliation"] == "relay_stream_incomplete"
