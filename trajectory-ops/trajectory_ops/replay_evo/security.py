"""G2 Dual-Scanner (0/0) and Rule 0 Firewall audit helpers for `replay_evo`.

Directly invokes `trajectory_ops.redactor.RuleStructuredScanner`,
`trajectory_ops.redactor.IndependentByteEntropyScanner`, and
`trajectory_ops.rule0.Rule0Firewall` without duplicating or relaxing security logic.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..redactor import IndependentByteEntropyScanner, LaneDenyList, RuleStructuredScanner
from ..rule0 import Rule0Firewall, Rule0LaneConfig, load_rule0_config
from . import DEFAULT_RULE0_CONFIG

_TEXT_SUFFIXES = frozenset({".md", ".py", ".json", ".jsonl", ".txt", ".yaml", ".yml", ".csv"})


@dataclass(frozen=True)
class AuditBundleResult:
    passed: bool
    files_scanned: int
    scanner_a_findings: int
    scanner_b_findings: int
    rule0_status: str
    rule0_single_hits: int
    rule0_cumulative_hits: int
    rule0_config_sha256: str
    findings_detail: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "files_scanned": self.files_scanned,
            "g2_dual_scan": {
                "scanner_a_findings": self.scanner_a_findings,
                "scanner_b_findings": self.scanner_b_findings,
                "zero_zero": self.scanner_a_findings == 0 and self.scanner_b_findings == 0,
            },
            "rule0_audit": {
                "status": self.rule0_status,
                "single_card_hits": self.rule0_single_hits,
                "cumulative_hits": self.rule0_cumulative_hits,
                "config_sha256": self.rule0_config_sha256,
            },
            "findings_detail": self.findings_detail,
        }


def resolve_rule0_config(
    rule0_config_path: str | Path | None = DEFAULT_RULE0_CONFIG,
    *,
    lane: str = "live",
) -> Rule0LaneConfig:
    """Load the lane-bound Rule 0 config fail-closed (never silently fallback to empty)."""
    if rule0_config_path is None:
        raise ValueError("rule0_config_path must be explicitly provided")
    return load_rule0_config(Path(rule0_config_path), expected_lane=lane)


def sanitize_text_with_deny_list(text: str, deny_list: LaneDenyList) -> str:
    """Strip any lane deny-list hits and host-specific absolute paths/usernames before LLM prompting."""
    import os
    import re

    out, _ = deny_list.redact(text)
    out = re.sub(
        r"(?:/mnt/[A-Za-z0-9._-]+|/home/[A-Za-z0-9._-]+|/Users/[A-Za-z0-9._-]+)(?:/[A-Za-z0-9._/@:+-]+)*",
        "[REDACTED_PATH]",
        out,
    )
    out = re.sub(
        r"(?<![0-9.])(?:10(?:\.\d{1,3}){3}|172\.(?:1[6-9]|2\d|3[01])(?:\.\d{1,3}){2}|192\.168(?:\.\d{1,3}){2})(?![0-9.])",
        "[REDACTED_IP]",
        out,
    )
    for var in ("USER", "LOGNAME"):
        u = os.environ.get(var, "").strip()
        if len(u) >= 4 and u.lower() not in {"root", "user", "admin", "test"}:
            out = re.sub(rf"(?<![A-Za-z0-9_]){re.escape(u)}(?![A-Za-z0-9_])", "[REDACTED_USER]", out, flags=re.I)
    return out


def audit_directory_artifacts(
    root: Path,
    *,
    rule0_config: Rule0LaneConfig,
    lane: str = "live",
) -> AuditBundleResult:
    """Run G2 dual-scan (0/0) and Rule 0 single + cumulative session audit over all text files in `root`."""
    deny_list = rule0_config.to_lane_deny_list()
    scanner_a = RuleStructuredScanner(deny_list=deny_list)
    scanner_b = IndependentByteEntropyScanner(deny_list=deny_list)
    firewall = Rule0Firewall(rule0_config)

    root = Path(root)
    if root.is_file():
        files = [root]
    elif root.is_dir():
        files = sorted(
            p
            for p in root.rglob("*")
            if p.is_file()
            and not p.is_symlink()
            and "__pycache__" not in p.parts
            and p.suffix.lower() in _TEXT_SUFFIXES
        )
    else:
        raise FileNotFoundError(f"Audit target not found: {root}")

    a_count = 0
    b_count = 0
    detail: list[dict[str, Any]] = []
    cards: list[dict[str, Any]] = []

    for idx, fpath in enumerate(files):
        rel = fpath.name if root.is_file() else str(fpath.relative_to(root))
        text = fpath.read_text(encoding="utf-8", errors="replace")
        rec = {
            "artifact_index": idx,
            "relative_name": rel,
            "lane": lane,
            "body": text,
        }
        cards.append(rec)

        fa = scanner_a.scan_record(rec, root_location=f"artifact[{idx}]")
        fb = scanner_b.scan_record(rec, root_location=f"artifact[{idx}]")
        a_count += len(fa)
        b_count += len(fb)
        for f in (*fa, *fb):
            detail.append(
                {
                    "file": rel,
                    "scanner": f.scanner,
                    "category": f.category,
                    "carrier": f.carrier,
                    "location": f.location,
                }
            )

    r0 = firewall.check_cumulative_session(cards, lane=lane)
    for h in (*r0["single_card_hits"], *r0["cumulative_hits"]):
        detail.append(
            {
                "file": "<rule0_firewall>",
                "scanner": "rule0",
                "category": h.get("category", "rule0_hit"),
                "carrier": h.get("scope", "session"),
                "location": h.get("rule_id", "unknown"),
            }
        )

    passed = (
        len(files) > 0
        and a_count == 0
        and b_count == 0
        and r0["status"] == "passed"
    )
    return AuditBundleResult(
        passed=passed,
        files_scanned=len(files),
        scanner_a_findings=a_count,
        scanner_b_findings=b_count,
        rule0_status=str(r0["status"]),
        rule0_single_hits=int(r0["single_card_hit_count"]),
        rule0_cumulative_hits=int(r0["cumulative_hit_count"]),
        rule0_config_sha256=rule0_config.config_sha256(),
        findings_detail=detail,
    )
