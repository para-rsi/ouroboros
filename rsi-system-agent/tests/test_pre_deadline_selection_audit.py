"""Offline unit tests for scripts/pre_deadline_selection_audit.py."""
from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
from importlib.util import module_from_spec, spec_from_file_location
from io import StringIO
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parent.parent
AUDIT_SCRIPT = REPO_ROOT / "scripts" / "pre_deadline_selection_audit.py"


def _load_audit_module():
    spec = spec_from_file_location("test_pre_deadline_selection_audit_mod", AUDIT_SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class PreDeadlineSelectionAuditTests(unittest.TestCase):
    def setUp(self) -> None:
        self.mod = _load_audit_module()
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.comp = "demo-final-comp"

        self.art_a = self.root / "artifacts" / "bundle_a"
        self.art_b = self.root / "artifacts" / "bundle_b"
        self.art_c = self.root / "artifacts" / "bundle_c"
        for p in (self.art_a, self.art_b, self.art_c):
            p.mkdir(parents=True, exist_ok=True)

        self.mid_ledger = self.root / "runs" / "r1" / "run" / "control" / "MID_LEDGER.json"
        self.mid_ledger.parent.mkdir(parents=True, exist_ok=True)
        self.mid_ledger.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "competition": self.comp,
                    "items": {
                        "cand-a": {
                            "candidate": "cand-a",
                            "account_name": "wangaodi",
                            "kaggle_owner": "aodiwang",
                            "submission_ref": "201",
                            "submit_message": "rsi-mid comp-r1 cand-a kv1",
                            "kernel": "aodiwang/comp-r1-cand-a-mid",
                            "kernel_version": 1,
                            "bundle_dir": str(self.art_a),
                            "bundle_fingerprint": "fp_alpha_111111111111",
                            "public_score": 0.915,
                        },
                        "cand-b": {
                            "candidate": "cand-b",
                            "account_name": "wangaodi",
                            "kaggle_owner": "aodiwang",
                            "submission_ref": "",
                            "submit_message": "rsi-mid comp-r1 cand-b kv2",
                            "kernel": "aodiwang/comp-r1-cand-b-mid",
                            "kernel_version": 2,
                            "bundle_dir": str(self.art_b),
                            "bundle_fingerprint": "fp_beta_222222222222",
                            "public_score": 0.902,
                        },
                    },
                }
            ),
            encoding="utf-8",
        )

        self.harvest_jobs = self.root / "harvest_jobs.json"
        self.harvest_jobs.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "jobs": {
                        "hv-1": {
                            "competition": self.comp,
                            "run_name": "r1",
                            "candidate_id": "cand-z1",
                            "kaggle_owner": "zhitaoz",
                            "submission_ref": "101",
                            "submit_message": "rsi-mid hv z1",
                            "artifact_path": str(self.art_a),
                            "artifact_fingerprint": "fp_same_aaaaaaaaaaaa",
                            "public_score": 0.890,
                        },
                        "hv-2": {
                            "competition": self.comp,
                            "run_name": "r1",
                            "candidate_id": "cand-z2-dup",
                            "kaggle_owner": "zhitaoz",
                            "submission_ref": "102",
                            "submit_message": "rsi-mid hv z2-dup",
                            "artifact_path": str(self.art_a),
                            "artifact_fingerprint": "fp_same_aaaaaaaaaaaa",
                            "public_score": 0.889,
                        },
                        "hv-3": {
                            "competition": self.comp,
                            "run_name": "r1",
                            "candidate_id": "cand-z3-diverse",
                            "kaggle_owner": "zhitaoz",
                            "submission_ref": "103",
                            "submit_message": "rsi-mid hv z3-diverse",
                            "artifact_path": str(self.art_c),
                            "artifact_fingerprint": "fp_diverse_cccccccccc",
                            "public_score": 0.885,
                        },
                    },
                }
            ),
            encoding="utf-8",
        )

        self.account_specs = [
            {"name": "zhitaoz", "owner": "zhitaoz", "is_primary": True},
            {"name": "wangaodi", "owner": "aodiwang", "is_primary": False},
        ]
        self.platform_subs = {
            "zhitaoz": [
                {
                    "ref": "101",
                    "date": "2026-12-05T01:00:00Z",
                    "description": "rsi-mid hv z1",
                    "fileName": "submission.csv",
                    "publicScore": "0.890",
                    "status": "complete",
                },
                {
                    "ref": "102",
                    "date": "2026-12-05T02:00:00Z",
                    "description": "rsi-mid hv z2-dup",
                    "fileName": "submission.csv",
                    "publicScore": "0.889",
                    "status": "complete",
                },
                {
                    "ref": "103",
                    "date": "2026-12-05T03:00:00Z",
                    "description": "rsi-mid hv z3-diverse",
                    "fileName": "submission.csv",
                    "publicScore": "0.885",
                    "status": "complete",
                },
                {
                    "ref": "104",
                    "date": "2026-12-05T03:30:00Z",
                    "description": "manual web upload",
                    "fileName": "manual.csv",
                    "publicScore": "0.810",
                    "status": "complete",
                },
            ],
            "wangaodi": [
                {
                    "ref": "201",
                    "date": "2026-12-05T01:30:00Z",
                    "description": "rsi-mid comp-r1 cand-a kv1",
                    "fileName": "submission.csv",
                    "publicScore": "0.915",
                    "status": "complete",
                },
                {
                    "ref": "202",
                    "date": "2026-12-05T02:30:00Z",
                    "description": "rsi-mid comp-r1 cand-b kv2",
                    "fileName": "submission.csv",
                    "publicScore": "0.902",
                    "status": "complete",
                },
            ],
        }
        self.receipt_path = self.root / "FINAL_SELECTION_RECEIPT.json"
        self.deadline = "2026-12-05 18:00"
        self.now_within_24h = self.mod._parse_deadline_epoch("2026-12-05 12:00")
        self.now_outside_24h = self.mod._parse_deadline_epoch("2026-12-03 12:00")

    def _fetcher(self, _comp: str, spec: dict):
        return list(self.platform_subs.get(spec["name"]) or [])

    def test_reconciliation_gaps_and_missing_receipt_fails_within_24h(self) -> None:
        report = self.mod.audit_competition(
            self.comp,
            direction="max",
            deadline=self.deadline,
            max_selections=2,
            mid_ledger_paths=[self.mid_ledger],
            harvest_jobs_path=self.harvest_jobs,
            receipt_path=self.receipt_path,
            now=self.now_within_24h,
            account_specs=self.account_specs,
            submissions_fetcher=self._fetcher,
        )
        self.assertEqual(report["exit_code"], 2)
        self.assertEqual(report["status"], "failed")
        self.assertTrue(report["within_deadline_window"])
        self.assertEqual(set(report["unconfirmed_accounts"]), {"zhitaoz", "wangaodi"})

        w_subs = {s["ref"]: s for s in report["accounts"]["wangaodi"]["submissions"]}
        self.assertEqual(w_subs["201"]["match_method"], "submission_ref")
        self.assertEqual(w_subs["202"]["match_method"], "description")
        self.assertEqual(w_subs["201"]["fingerprint"], "fp_alpha_111111111111")
        self.assertEqual([g["ref"] for g in report["missing_local_gaps"]], ["104"])
        self.assertEqual(len(report["unsynced_primary_gaps"]), 1)
        self.assertEqual(report["unsynced_primary_gaps"][0]["account"], "wangaodi")

        rec_refs = [s["ref"] for s in report["accounts"]["zhitaoz"]["recommended_top2"]]
        self.assertEqual(rec_refs, ["101", "103"])

        text = self.mod.format_audit_report(report)
        self.assertIn(f"https://www.kaggle.com/competitions/{self.comp}/submissions", text)

        early = self.mod.audit_competition(
            self.comp,
            direction="max",
            deadline=self.deadline,
            max_selections=2,
            mid_ledger_paths=[self.mid_ledger],
            harvest_jobs_path=self.harvest_jobs,
            receipt_path=self.receipt_path,
            now=self.now_outside_24h,
            account_specs=self.account_specs,
            submissions_fetcher=self._fetcher,
        )
        self.assertEqual(early["exit_code"], 0)
        self.assertEqual(early["status"], "warn_outside_window")

    def test_invalid_ref_and_duplicate_fingerprint_rejected(self) -> None:
        bad_ref = self.mod.audit_competition(
            self.comp,
            direction="max",
            deadline=self.deadline,
            max_selections=2,
            mid_ledger_paths=[self.mid_ledger],
            harvest_jobs_path=self.harvest_jobs,
            receipt_path=self.receipt_path,
            confirm_account="zhitaoz",
            confirm_refs=["101", "999999"],
            now=self.now_within_24h,
            account_specs=self.account_specs,
            submissions_fetcher=self._fetcher,
        )
        self.assertEqual(bad_ref["exit_code"], 2)
        self.assertFalse(bad_ref["confirm_saved"])
        self.assertIn("999999", bad_ref["confirm_error"])
        self.assertFalse(self.receipt_path.exists())

        dup_fp = self.mod.audit_competition(
            self.comp,
            direction="max",
            deadline=self.deadline,
            max_selections=2,
            mid_ledger_paths=[self.mid_ledger],
            harvest_jobs_path=self.harvest_jobs,
            receipt_path=self.receipt_path,
            confirm_account="zhitaoz",
            confirm_refs=["101", "102"],
            now=self.now_within_24h,
            account_specs=self.account_specs,
            submissions_fetcher=self._fetcher,
        )
        self.assertEqual(dup_fp["exit_code"], 2)
        self.assertFalse(dup_fp["confirm_saved"])
        self.assertIn("fp_same_aaaa", dup_fp["confirm_error"])

    def test_valid_confirmations_for_all_accounts_pass_and_never_leak_tokens(self) -> None:
        step1 = self.mod.audit_competition(
            self.comp,
            direction="max",
            deadline=self.deadline,
            max_selections=2,
            mid_ledger_paths=[self.mid_ledger],
            harvest_jobs_path=self.harvest_jobs,
            receipt_path=self.receipt_path,
            confirm_account="zhitaoz",
            confirm_refs=["101", "103"],
            now=self.now_within_24h,
            account_specs=self.account_specs,
            submissions_fetcher=self._fetcher,
        )
        self.assertTrue(step1["confirm_saved"])
        self.assertEqual(step1["exit_code"], 2)
        self.assertEqual(step1["unconfirmed_accounts"], ["wangaodi"])

        step2 = self.mod.audit_competition(
            self.comp,
            direction="max",
            deadline=self.deadline,
            max_selections=2,
            mid_ledger_paths=[self.mid_ledger],
            harvest_jobs_path=self.harvest_jobs,
            receipt_path=self.receipt_path,
            confirm_account="wangaodi",
            confirm_refs=["201", "202"],
            now=self.now_within_24h,
            account_specs=self.account_specs,
            submissions_fetcher=self._fetcher,
        )
        self.assertTrue(step2["confirm_saved"])
        self.assertEqual(step2["exit_code"], 0)
        self.assertEqual(step2["status"], "ok")
        self.assertEqual(step2["receipt_issues"], [])
        self.assertEqual(set(step2["confirmed_accounts"]), {"zhitaoz", "wangaodi"})

    def test_severe1_verbose_disabled_and_exception_text_sanitized(self) -> None:
        secret = "KGAT_NEVER_LEAK_TOKEN_999"

        class _SecretHttpError(RuntimeError):
            def __init__(self):
                super().__init__(f"401 Unauthorized Authorization: Bearer {secret}")
                self.response = SimpleNamespace(status_code=401)

        with patch.dict(os.environ, {"VERBOSE": "1", "VERBOSE_OUTPUT": "true"}):
            self.mod._disable_sdk_verbose_env()
            self.assertEqual(os.environ["VERBOSE"], "false")
            self.assertEqual(os.environ["VERBOSE_OUTPUT"], "false")

        report = self.mod.audit_competition(
            self.comp,
            direction="max",
            deadline=self.deadline,
            max_selections=2,
            receipt_path=self.receipt_path,
            now=self.now_within_24h,
            account_specs=[{"name": "zhitaoz", "owner": "zhitaoz", "is_primary": True}],
            submissions_fetcher=lambda _c, _s: (_ for _ in ()).throw(_SecretHttpError()),
        )
        self.assertEqual(report["exit_code"], 2)
        self.assertEqual(report["failed_accounts"][0]["reason"], "_SecretHttpError(status=401)")
        self.assertNotIn(secret, json.dumps(report))
        self.assertNotIn(secret, self.mod.format_audit_report(report))

    def test_severe2_pool_invalid_token_no_legacy_fallback_and_identity_mismatch(self) -> None:
        tok_file = self.root / "bad_pool.tok"
        tok_file.write_text("KGAT_INVALID_POOL_TOKEN", encoding="utf-8")

        class _FakeKaggleApi:
            CONFIG_NAME_USER = "username"
            CONFIG_NAME_KEY = "key"
            CONFIG_NAME_TOKEN = "token"
            args = ["--verbose"]

            def __init__(self):
                self.config_values = {"username": "zhitaoz", "key": "legacy_key"}
                self.authenticate_called = False

            def authenticate(self):
                self.authenticate_called = True
                # Simulate primary logging in as wrong user
                self.config_values[self.CONFIG_NAME_USER] = "wrong_primary_user"

        fake_api_cls = _FakeKaggleApi
        with (
            patch.object(self.mod, "_import_kaggle_api_quietly", return_value=fake_api_cls),
            patch.object(self.mod, "_introspect_token_quiet", return_value=None),
        ):
            with self.assertRaises(self.mod._AuditAuthError) as ctx:
                self.mod._build_readonly_kaggle_api(
                    {"name": "wangaodi", "owner": "aodiwang", "is_primary": False, "token_file": str(tok_file)}
                )
            self.assertEqual(ctx.exception.code, "invalid_or_expired_pool_token")

        # Pool token valid for ANOTHER account -> identity_mismatch
        with (
            patch.object(self.mod, "_import_kaggle_api_quietly", return_value=fake_api_cls),
            patch.object(self.mod, "_introspect_token_quiet", return_value="other_user"),
        ):
            with self.assertRaises(self.mod._AuditIdentityError) as ctx2:
                self.mod._build_readonly_kaggle_api(
                    {"name": "wangaodi", "owner": "aodiwang", "is_primary": False, "token_file": str(tok_file)}
                )
            self.assertIn("identity_mismatch", ctx2.exception.code)

        # Primary account mismatch against --primary-account -> identity_mismatch
        with patch.object(self.mod, "_import_kaggle_api_quietly", return_value=fake_api_cls):
            with self.assertRaises(self.mod._AuditIdentityError) as ctx3:
                self.mod._build_readonly_kaggle_api(
                    {"name": "zhitaoz", "owner": "zhitaoz", "is_primary": True}
                )
            self.assertIn("identity_mismatch", ctx3.exception.code)

    def test_severe3_fetch_failure_system_exit_and_unknown_deadline(self) -> None:
        # 1h before deadline + strict + only account raises SystemExit(1) -> MUST fail (exit 2)
        report_se = self.mod.audit_competition(
            self.comp,
            direction="max",
            deadline=self.deadline,
            max_selections=2,
            receipt_path=self.receipt_path,
            strict=True,
            now=self.mod._parse_deadline_epoch("2026-12-05 17:00"),
            account_specs=[{"name": "zhitaoz", "owner": "zhitaoz", "is_primary": True}],
            submissions_fetcher=lambda _c, _s: (_ for _ in ()).throw(SystemExit(1)),
        )
        self.assertEqual(report_se["exit_code"], 2)
        self.assertEqual(report_se["status"], "failed")
        self.assertEqual(report_se["failed_accounts"][0]["reason"], "sdk_auth_system_exit")
        self.assertIn("[FETCH FAILED]", self.mod.format_audit_report(report_se))

        # Unknown deadline -> marks incomplete_unknown_deadline and prompts --deadline
        report_unk = self.mod.audit_competition(
            self.comp,
            direction="max",
            deadline=None,
            max_selections=2,
            mid_ledger_paths=[self.mid_ledger],
            harvest_jobs_path=self.harvest_jobs,
            receipt_path=self.receipt_path,
            now=self.now_within_24h,
            account_specs=[self.account_specs[0]],
            submissions_fetcher=self._fetcher,
        )
        self.assertEqual(report_unk["status"], "incomplete_unknown_deadline")
        self.assertFalse(report_unk["deadline_known"])
        self.assertIn("--deadline", self.mod.format_audit_report(report_unk))

    def test_severe4_single_slot_competition_and_unknown_slot_count(self) -> None:
        # 1-slot competition (e.g. squares-in-squares) with 3 valid submissions
        rep1 = self.mod.audit_competition(
            self.comp,
            direction="max",
            deadline=self.deadline,
            max_selections=1,
            mid_ledger_paths=[self.mid_ledger],
            harvest_jobs_path=self.harvest_jobs,
            receipt_path=self.receipt_path,
            confirm_account="zhitaoz",
            confirm_refs=["101"],
            now=self.now_within_24h,
            account_specs=[self.account_specs[0]],
            submissions_fetcher=self._fetcher,
        )
        self.assertEqual(len(rep1["accounts"]["zhitaoz"]["recommended_top2"]), 1)
        self.assertTrue(rep1["confirm_saved"])
        self.assertEqual(rep1["exit_code"], 0)
        self.assertEqual(rep1["status"], "ok")

        # 2 refs must be rejected on a 1-slot competition
        rep_too_many = self.mod.audit_competition(
            self.comp,
            direction="max",
            deadline=self.deadline,
            max_selections=1,
            mid_ledger_paths=[self.mid_ledger],
            harvest_jobs_path=self.harvest_jobs,
            receipt_path=self.root / "r1_reject.json",
            confirm_account="zhitaoz",
            confirm_refs=["101", "103"],
            now=self.now_within_24h,
            account_specs=[self.account_specs[0]],
            submissions_fetcher=self._fetcher,
        )
        self.assertEqual(rep_too_many["exit_code"], 2)
        self.assertFalse(rep_too_many["confirm_saved"])

        # Unknown slot count warns operator
        rep_unk = self.mod.audit_competition(
            self.comp,
            direction="max",
            deadline=self.deadline,
            max_selections=None,
            mid_ledger_paths=[self.mid_ledger],
            harvest_jobs_path=self.harvest_jobs,
            receipt_path=self.root / "r_unk.json",
            now=self.now_within_24h,
            account_specs=[self.account_specs[0]],
            submissions_fetcher=self._fetcher,
        )
        self.assertFalse(rep_unk["selection_slots_known"])
        self.assertIn("num_scored_submissions", self.mod.format_audit_report(rep_unk))

    def test_severe5_pagination_and_cache_direction_num_scored_lookup(self) -> None:
        # Multi-page ListSubmissions: older champion sits on page 2
        pages = [
            SimpleNamespace(
                submissions=[
                    SimpleNamespace(ref="501", date="2026-12-05T03:00:00Z", description="recent", fileName="a.csv", publicScore="0.70", status="complete")
                ],
                next_page_token="tok_page_2",
            ),
            SimpleNamespace(
                submissions=[
                    SimpleNamespace(ref="401", date="2026-11-20T01:00:00Z", description="old_champ", fileName="b.csv", publicScore="0.95", status="complete")
                ],
                next_page_token="",
            ),
        ]

        class _FakeCompClient:
            def __init__(self, resps):
                self._resps = list(resps)
                self.tokens_seen = []

            def list_submissions(self, req):
                self.tokens_seen.append(getattr(req, "page_token", ""))
                item = self._resps.pop(0)
                if isinstance(item, Exception):
                    raise item
                return item

        class _FakeClientCtx:
            def __init__(self, comp_client):
                self.competitions = SimpleNamespace(competition_api_client=comp_client)

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        class _DummyApi:
            CONFIG_NAME_USER = "username"
            CONFIG_NAME_KEY = "key"
            CONFIG_NAME_TOKEN = "token"
            config_values = {"username": "zhitaoz", "token": "t"}

        try:
            import kagglesdk  # noqa: F401
            req_builder = None
        except ImportError:
            req_builder = lambda comp, ps, tok: SimpleNamespace(
                competition_name=comp, page_size=ps, page_token=tok
            )

        comp_cli = _FakeCompClient(pages)
        with patch.object(self.mod, "_build_quiet_kaggle_client", return_value=_FakeClientCtx(comp_cli)):
            all_subs = self.mod._list_all_submissions_via_client(
                _DummyApi(), self.comp, request_builder=req_builder
            )
        self.assertEqual([s["ref"] for s in all_subs], ["501", "401"])
        self.assertEqual(comp_cli.tokens_seen, ["", "tok_page_2"])

        # Pagination failure on page 2 must raise (never silently truncate)
        failing_cli = _FakeCompClient([pages[0], RuntimeError("page2 network error")])
        with patch.object(self.mod, "_build_quiet_kaggle_client", return_value=_FakeClientCtx(failing_cli)):
            with self.assertRaises(RuntimeError):
                self.mod._list_all_submissions_via_client(
                    _DummyApi(), self.comp, request_builder=req_builder
                )

        # Cache lookup reads direction & num_scored_submissions from open_source / standings when egguo lacks entry
        cache_p = self.root / "kaggle_live_cache.json"
        cache_p.write_text(
            json.dumps(
                {
                    "open_source": {
                        "squares-in-squares": {
                            "deadline": "2026-12-10 23:59",
                            "direction": "min",
                            "num_scored_submissions": 1,
                        }
                    },
                    "standings": {},
                    "egguo": {"competitions": {}},
                }
            ),
            encoding="utf-8",
        )
        meta = self.mod.lookup_cached_competition_meta("squares-in-squares", cache_path=cache_p)
        self.assertEqual(meta["direction"], "min")
        self.assertEqual(meta["num_scored_submissions"], 1)
        self.assertEqual(meta["deadline"], "2026-12-10 23:59")

    def test_general2_no_kv_version_fallback_and_general5_offline_confirm_blocked(self) -> None:
        # kv3 submission MUST NOT fall back to local kv2 record
        idx = self.mod.load_local_artifact_index(self.comp, mid_ledger_paths=[self.mid_ledger])
        sub_kv3 = {
            "ref": "999",
            "description": "rsi-mid comp-r1 cand-b kv3",
            "file_name": "comp-r1-cand-b-mid.csv",
            "url": "",
        }
        matched, method = idx.match(sub_kv3, owner="aodiwang", account_name="wangaodi")
        self.assertIsNone(matched)
        self.assertIsNone(method)

        # CLI rejects combining --offline-submissions-json with --confirm-account
        subs_json = self.root / "offline_subs.json"
        subs_json.write_text(json.dumps(self.platform_subs), encoding="utf-8")
        with redirect_stderr(StringIO()):
            with self.assertRaises(SystemExit) as ctx:
                self.mod.main(
                    [
                        "--competition", self.comp,
                        "--offline-submissions-json", str(subs_json),
                        "--confirm-account", "zhitaoz",
                        "--refs", "101,103",
                    ]
                )
        self.assertEqual(ctx.exception.code, 2)

    def test_cli_offline_json_replay(self) -> None:
        subs_json = self.root / "offline_subs.json"
        subs_json.write_text(json.dumps(self.platform_subs), encoding="utf-8")
        with redirect_stdout(StringIO()) as out:
            rc = self.mod.main(
                [
                    "--competition", self.comp,
                    "--direction", "max",
                    "--deadline", self.deadline,
                    "--max-selections", "2",
                    "--mid-ledger", str(self.mid_ledger),
                    "--harvest-jobs", str(self.harvest_jobs),
                    "--receipt", str(self.receipt_path),
                    "--offline-submissions-json", str(subs_json),
                    "--strict",
                    "--json",
                ]
            )
        self.assertEqual(rc, 2)
        payload = json.loads(out.getvalue())
        self.assertEqual(payload["status"], "failed")


if __name__ == "__main__":
    unittest.main()
