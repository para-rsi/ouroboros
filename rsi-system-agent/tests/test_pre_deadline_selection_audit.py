"""Offline unit tests for scripts/pre_deadline_selection_audit.py."""
from __future__ import annotations

from contextlib import redirect_stdout
from importlib.util import module_from_spec, spec_from_file_location
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest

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

        # Local MID_LEDGER.json and harvest_jobs.json fixtures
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
        # Deadline is 6 hours from fixed `now`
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

        # Verify multi-method reconciliation (ref + description) & gap flags
        w_subs = {s["ref"]: s for s in report["accounts"]["wangaodi"]["submissions"]}
        self.assertEqual(w_subs["201"]["match_method"], "submission_ref")
        self.assertEqual(w_subs["202"]["match_method"], "description")
        self.assertEqual(w_subs["201"]["fingerprint"], "fp_alpha_111111111111")

        # Missing local gap caught for manual upload ref=104
        self.assertEqual([g["ref"] for g in report["missing_local_gaps"]], ["104"])

        # Unsynced primary gap caught because wangaodi (0.915) > zhitaoz (0.890)
        self.assertEqual(len(report["unsynced_primary_gaps"]), 1)
        self.assertEqual(report["unsynced_primary_gaps"][0]["account"], "wangaodi")

        # Recommended top2 for zhitaoz skips duplicate-fingerprint 102 and selects 101 + 103
        rec_refs = [s["ref"] for s in report["accounts"]["zhitaoz"]["recommended_top2"]]
        self.assertEqual(rec_refs, ["101", "103"])

        text = self.mod.format_audit_report(report)
        self.assertIn(f"https://www.kaggle.com/competitions/{self.comp}/submissions", text)

        # Outside 24h window without --strict exits 0
        early = self.mod.audit_competition(
            self.comp,
            direction="max",
            deadline=self.deadline,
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
        # Invalid ref rejected and does not write corrupt receipt
        bad_ref = self.mod.audit_competition(
            self.comp,
            direction="max",
            deadline=self.deadline,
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

        # Same-fingerprint two slots (101 & 102) rejected
        dup_fp = self.mod.audit_competition(
            self.comp,
            direction="max",
            deadline=self.deadline,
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
        # Confirm account 1 (zhitaoz: 101 + 103 distinct fingerprints)
        step1 = self.mod.audit_competition(
            self.comp,
            direction="max",
            deadline=self.deadline,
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
        # Still fails because wangaodi is not yet confirmed
        self.assertEqual(step1["exit_code"], 2)
        self.assertEqual(step1["unconfirmed_accounts"], ["wangaodi"])

        # Confirm account 2 (wangaodi: 201 + 202)
        step2 = self.mod.audit_competition(
            self.comp,
            direction="max",
            deadline=self.deadline,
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

        # Verify pool credential file content is never echoed anywhere
        secret_tok = "KGAT_SUPER_SECRET_NEVER_PRINT_12345"
        tok_file = self.root / "tok.txt"
        tok_file.write_text(secret_tok, encoding="utf-8")
        pool_file = self.root / "pool.json"
        pool_file.write_text(
            json.dumps(
                {
                    "accounts": [
                        {"name": "wangaodi", "owner": "aodiwang", "token_file": str(tok_file), "enabled": True}
                    ]
                }
            ),
            encoding="utf-8",
        )
        specs = self.mod.load_account_specs(pool_path=pool_file)
        self.assertNotIn(secret_tok, json.dumps(specs))
        self.assertNotIn(secret_tok, self.receipt_path.read_text(encoding="utf-8"))

    def test_cli_offline_json_replay(self) -> None:
        subs_json = self.root / "offline_subs.json"
        subs_json.write_text(json.dumps(self.platform_subs), encoding="utf-8")
        with redirect_stdout(StringIO()) as out:
            rc = self.mod.main(
                [
                    "--competition", self.comp,
                    "--direction", "max",
                    "--deadline", self.deadline,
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
