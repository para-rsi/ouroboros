"""Read-only ownership evidence. Never follow paths in a receipt or publish the platform message."""
import json
import math
import os
import re
from datetime import datetime, timezone
from pathlib import Path


def document(path):
    try:
        if not path.is_symlink() and path.is_file() and path.stat().st_size <= 4_000_000:
            data = json.loads(path.read_bytes())
            if isinstance(data, dict):
                return data
    except (OSError, ValueError, RecursionError):
        pass
    return {}


def complete(value):
    return str(value).strip().lower() in ("complete", "submissionstatus.complete")


def _sealed_match(state_dir, row):
    rid, eid = row.get("run_id"), row.get("eval_id")
    if not state_dir or not re.fullmatch(r"[\w-][\w.-]{0,179}", str(rid or "")):
        return False
    if not isinstance(eid, str) or not re.fullmatch(r"e-[0-9a-f]{10,64}", eid):
        return False
    folder = Path(state_dir) / rid
    if folder.is_symlink() or (folder/"host").is_symlink():
        return False
    judge = document(folder/"JUDGE.json").get("kaggle") or {}
    if not isinstance(judge, dict) or judge.get("competition") != row["competition"]:
        return False
    final = document(folder/"host/FINAL_SELECTION_RECEIPT.json")
    seat = final["seats"][eid]
    return (final["artifact_sha256s"][eid] == row["artifact_sha"]
            and seat["entry_sha256"] == row["entry_sha256"]
            and seat["sha256"] == row["directory_sha256"])


def registered(roots, state_dir):
    """Only accept Host-registered, already cross-checked Kaggle submission snapshots."""
    refs = {}
    for root in roots:
        folder = Path(root)/"owned-submission-receipts"
        if not root or folder.is_symlink() or not folder.is_dir():
            continue
        for path in folder.glob("*_receipt.json"):
            row = document(path)
            try:
                if path.stat().st_uid != os.getuid() or path.stat().st_mode & 0o022:
                    continue
                ref = row["submission_ref"]
                if (not re.fullmatch(r"[0-9]{6,}", ref) or path.name != ref+"_receipt.json"
                        or row["source"] != "kaggle.competition_submissions" or not complete(row["status"])
                        or not re.fullmatch(r"[A-Za-z0-9-]+", row["competition"])
                        or not re.fullmatch(r"[\w-]+", row["account"], re.ASCII)
                        or not row.get("file_name") or type(row.get("total_bytes")) is not int
                        or type(row["public_score"]) not in (int, float) or not math.isfinite(row["public_score"])
                        or not re.fullmatch("[a-f0-9]{64}", row["artifact_sha"])
                        or not re.fullmatch("[a-f0-9]{64}", row["entry_sha256"])):
                    continue
                observed = datetime.fromisoformat(row["observed_at"].replace("Z", "+00:00"))
                if observed.tzinfo is None:
                    continue
                bound = any(k in row for k in ("run_id","eval_id","directory_sha256"))
                if bound and not _sealed_match(state_dir, row):
                    continue
                if not bound and not row.get("artifact_kind"):
                    continue
                # Match the actual submission message to this artifact, not just the score.
                desc = row["description"]
                if not (isinstance(desc, str) and (row["artifact_sha"] in desc or
                        (bound and row["entry_sha256"][:13] in desc and row["eval_id"][:14] in desc))):
                    continue
                receipt = {k:row[k] for k in ("competition","account","submission_ref","public_score",
                                               "observed_at","run_id","eval_id","artifact_sha",
                                               "description","submitted_at","file_name","total_bytes") if k in row}
                prior = refs.setdefault(ref, receipt)
                if prior != receipt:
                    refs[ref] = None
            except (KeyError, TypeError, AttributeError, ValueError, OverflowError, OSError):
                continue
    return [r for r in refs.values() if r]


def matches_submission(claim, sub, score):
    """The authorization record is a claim; only the authenticated public list confirms it."""
    if not isinstance(claim, dict):
        return True
    try:
        def when(text):
            # The REST response trims trailing zeros; Python 3.10 expects 3 or 6 digits.
            text = re.sub(r"\.(\d{1,6})(?=Z|[+-]|$)", lambda m: "."+m[1].ljust(6,"0"), text)
            dt = datetime.fromisoformat(text.replace("Z","+00:00"))
            return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
        if when(sub["date"]) != when(claim["submitted_at"]):
            return False
    except (ValueError, TypeError, AttributeError, KeyError):
        return False
    return (score == claim["public_score"] and sub.get("description") == claim["description"]
            and sub.get("fileName") == claim.get("file_name")
            and sub.get("totalBytes") == claim.get("total_bytes"))


def confirmed_receipts(config):
    """Use only previously matched public receipts. Never initiate network I/O here."""
    if not config.benchmark_cache_path:
        return
    standings = document(config.benchmark_cache_path).get("standings") or {}
    for claim in registered(config.gen2_roots, config.gen2_state_dir):
        data = standings.get(claim["competition"]) or {}
        proof = (data.get("owned_confirmed") or {}).get(claim["submission_ref"])
        if (isinstance(proof, dict) and proof.get("account") == claim["account"].lower()
                and proof.get("score") == claim["public_score"] and
                all(proof.get(k) == claim.get(k) for k in ("run_id","eval_id","artifact_sha"))):
            yield claim


def platform_records(standing):
    """Combine scoped pool confirmations with the existing primary submission window."""
    proofs = dict(standing.get("owned_confirmed") or {})
    for row in standing.get("recent_submissions") or []:
        if not isinstance(row, dict) or not row.get("submission_ref"):
            continue
        if complete(row.get("status")) and row.get("public_score") is not None:
            proofs.setdefault(str(row["submission_ref"]), dict(account=row.get("account"),
                              score=row.get("public_score"), observed_at=row.get("epoch")))
    return proofs
