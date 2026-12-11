"""G2 Dual-Scanner (0/0), structured Rule 0 Firewall, and boundary audit helpers for `replay_evo`.

Directly invokes `trajectory_ops.redactor.RuleStructuredScanner`,
`trajectory_ops.redactor.IndependentByteEntropyScanner`, `trajectory_ops.redactor.redact_string`,
and `trajectory_ops.rule0.Rule0Firewall` without duplicating or relaxing security logic.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
from typing import Any, Sequence

from ..redactor import (
    ChainIdMapper,
    IndependentByteEntropyScanner,
    LaneDenyList,
    RuleStructuredScanner,
    redact_string,
)
from ..rule0 import Rule0Firewall, Rule0LaneConfig, load_rule0_config
from . import (
    DEFAULT_RULE0_CONFIG,
    DEFAULT_SKILLS_ROOT,
    DEFAULT_STAGE_B_ROOT,
)

_TEXT_SUFFIXES = frozenset({".md", ".py", ".json", ".jsonl", ".txt", ".yaml", ".yml", ".csv"})
_MD_HEADING_RE = re.compile(r"^#{1,6}\s+(.+)$")
_MD_BULLET_KV_RE = re.compile(r"^[-*]\s+\*\*([^*]+)\*\*\s*[:：]\s*(.+)$")


class SymlinkRejectedError(ValueError):
    """Raised fail-closed whenever a symlink is encountered in an audited or output path."""


class SecurityAuditError(RuntimeError):
    """Raised fail-closed when outbound or persisted data fails G2 dual-scan or Rule 0."""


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


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a regular file (rejecting symlinks)."""
    p = Path(path)
    if p.is_symlink():
        raise SymlinkRejectedError(f"Symlink rejected when hashing file: {p}")
    if not p.is_file():
        raise FileNotFoundError(f"File not found for sha256: {p}")
    h = hashlib.sha256()
    with p.open("rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def sha256_directory_manifest(root: Path) -> str:
    """Compute deterministic SHA-256 digest of all regular files under `root` (rejecting symlinks)."""
    root_p = Path(root)
    if root_p.is_symlink():
        raise SymlinkRejectedError(f"Symlink rejected when hashing directory: {root_p}")
    if not root_p.is_dir():
        raise FileNotFoundError(f"Directory not found for manifest hash: {root_p}")
    entries: list[str] = []
    for dirpath, dirnames, filenames in os.walk(root_p, followlinks=False):
        dirnames[:] = sorted(d for d in dirnames if d != "__pycache__")
        dp = Path(dirpath)
        for d in dirnames:
            cand = dp / d
            if cand.is_symlink():
                raise SymlinkRejectedError(f"Symlink directory rejected: {cand}")
        for fn in sorted(filenames):
            cand = dp / fn
            if cand.is_symlink():
                raise SymlinkRejectedError(f"Symlink file rejected: {cand}")
            if cand.is_file():
                rel = str(cand.relative_to(root_p)).replace("\\", "/")
                entries.append(f"{rel}:{sha256_file(cand)}")
    payload = "\n".join(sorted(entries)).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def validate_output_trial_root(
    trial_root: str | Path,
    *,
    forbidden_roots: Sequence[str | Path] = (),
    forbidden_files: Sequence[str | Path] = (),
) -> Path:
    """Hard-validate that `trial_root` is safe to write/chmod and never overlaps source/protected dirs."""
    raw = Path(trial_root).expanduser()
    if raw.is_symlink():
        raise SymlinkRejectedError(f"Output trial_root cannot be a symlink: {raw}")
    resolved = raw.resolve(strict=False)

    if resolved == resolved.parent:
        raise ValueError(f"Unsafe trial_root cannot be filesystem root: {resolved}")
    try:
        home_res = Path.home().resolve()
        if resolved == home_res:
            raise ValueError(f"Unsafe trial_root cannot be user home directory: {resolved}")
    except RuntimeError:
        pass

    protected: list[Path] = [
        Path(DEFAULT_STAGE_B_ROOT).expanduser().resolve(strict=False),
        Path(DEFAULT_SKILLS_ROOT).expanduser().resolve(strict=False),
        Path(DEFAULT_RULE0_CONFIG).expanduser().resolve(strict=False).parent,
    ]
    for fr in forbidden_roots:
        if fr is None:
            continue
        p = Path(fr).expanduser().resolve(strict=False)
        protected.append(p)

    for prot in protected:
        if resolved == prot or resolved.is_relative_to(prot) or prot.is_relative_to(resolved):
            raise ValueError(
                f"Unsafe trial_root {resolved}: overlaps protected/source directory {prot}"
            )

    for ff in forbidden_files:
        if ff is None:
            continue
        fp = Path(ff).expanduser().resolve(strict=False)
        if resolved == fp or resolved == fp.parent or fp.is_relative_to(resolved):
            raise ValueError(
                f"Unsafe trial_root {resolved}: overlaps protected input file {fp}"
            )
    return raw


def _default_mapper(lane: str = "live") -> ChainIdMapper:
    return ChainIdMapper(lane=lane, lane_salt="replay_evo_g2_redactor_v1", chain_root="replay_evo")


def sanitize_text_with_deny_list(text: str, deny_list: LaneDenyList, *, lane: str | None = None) -> str:
    """Apply full G2 Step-2 redaction (secrets, SS58, base64, IPs, paths, usernames, emails, deny list)."""
    if not text:
        return ""
    effective_lane = lane or deny_list.lane or "live"
    mapper = _default_mapper(effective_lane)
    stats: dict[str, int] = {
        "pattern_redactions": 0,
        "ss58_redactions": 0,
        "encoded_secret_redactions": 0,
        "entropy_redactions": 0,
        "ip_redactions": 0,
        "path_redactions": 0,
        "deny_list_redactions": 0,
    }
    out = redact_string(text, mapper=mapper, deny_list=deny_list, stats=stats)
    # Catch any extra host path shapes not covered by default host path regex
    out = re.sub(
        r"(?:/mnt/[A-Za-z0-9._-]+|/home/[A-Za-z0-9._-]+|/Users/[A-Za-z0-9._-]+)(?:/[A-Za-z0-9._/@:+-]+)*",
        "[REDACTED_PATH]",
        out,
    )
    return out


def sanitize_structured_value(value: Any, *, deny_list: LaneDenyList, lane: str = "live") -> Any:
    """Recursively G2-redact all strings inside a structured JSON-compatible object."""
    if isinstance(value, str):
        return sanitize_text_with_deny_list(value, deny_list, lane=lane)
    if isinstance(value, list):
        return [sanitize_structured_value(elem, deny_list=deny_list, lane=lane) for elem in value]
    if isinstance(value, dict):
        return {
            sanitize_text_with_deny_list(str(k), deny_list, lane=lane): sanitize_structured_value(
                v, deny_list=deny_list, lane=lane
            )
            for k, v in value.items()
        }
    return value


def _attach_lane_if_absent(obj: Any, lane: str) -> Any:
    """Preserve explicit lane (so cross-lane raises Rule0LaneMismatchError); otherwise attach `lane`."""
    if isinstance(obj, dict):
        if "lane" in obj:
            return obj
        return {"lane": lane, **obj}
    return {"lane": lane, "value": obj}


def _extract_markdown_structured_card(text: str, *, rel: str, lane: str) -> dict[str, Any]:
    """Parse Markdown sections and bullet key-values into structured fields for cross-field Rule 0 checks."""
    fields: dict[str, Any] = {"lane": lane, "relative_name": rel}
    current_section = "header"
    section_buf: list[str] = []
    sec_idx = 0

    def _flush() -> None:
        nonlocal sec_idx
        content = "\n".join(line for line in section_buf if line.strip()).strip()
        if content:
            key = f"section_{sec_idx}_{current_section}"
            fields[key] = content
            sec_idx += 1
        section_buf.clear()

    for line in text.splitlines():
        hm = _MD_HEADING_RE.match(line.strip())
        if hm:
            _flush()
            current_section = re.sub(r"[^a-zA-Z0-9\u4e00-\u9fff]+", "_", hm.group(1)).strip("_")[:32] or "sec"
            continue
        bm = _MD_BULLET_KV_RE.match(line.strip())
        if bm:
            k = re.sub(r"[^a-zA-Z0-9\u4e00-\u9fff]+", "_", bm.group(1)).strip("_")[:32] or f"kv_{sec_idx}"
            fields[f"meta_{k}"] = bm.group(2).strip()
            continue
        section_buf.append(line)
    _flush()
    if len(fields) <= 2:
        fields["body"] = text
    return fields


def _structured_records_from_file(fpath: Path, *, rel: str, text: str, lane: str) -> list[Any]:
    """Extract structured card records preserving nested JSON/JSONL/Markdown fields for native Rule 0."""
    suffix = fpath.suffix.lower()
    if suffix == ".json":
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            return [{"lane": lane, "relative_name": rel, "body": text}]
        if isinstance(parsed, dict):
            extracted: list[Any] = []
            top_meta = {k: v for k, v in parsed.items() if k not in ("cards", "cases")}
            if top_meta:
                extracted.append(_attach_lane_if_absent(top_meta, lane))
            for list_key in ("cards", "cases"):
                items = parsed.get(list_key)
                if isinstance(items, list):
                    for item in items:
                        extracted.append(_attach_lane_if_absent(item, lane))
            return extracted or [_attach_lane_if_absent(parsed, lane)]
        if isinstance(parsed, list):
            return [_attach_lane_if_absent(item, lane) for item in parsed] or [{"lane": lane, "relative_name": rel, "body": text}]
        return [{"lane": lane, "relative_name": rel, "value": parsed}]

    if suffix == ".jsonl":
        records: list[Any] = []
        for ln in text.splitlines():
            st = ln.strip()
            if not st:
                continue
            try:
                parsed = json.loads(st)
                records.append(_attach_lane_if_absent(parsed, lane))
            except json.JSONDecodeError:
                records.append({"lane": lane, "relative_name": rel, "raw_line": st})
        return records or [{"lane": lane, "relative_name": rel, "body": text}]

    if suffix == ".md":
        return [_extract_markdown_structured_card(text, rel=rel, lane=lane)]

    return [{"lane": lane, "relative_name": rel, "body": text}]


def _records_from_structured_payload(payload: Any, *, lane: str) -> list[Any]:
    if isinstance(payload, list):
        return [_attach_lane_if_absent(item, lane) for item in payload]
    if isinstance(payload, dict):
        extracted: list[Any] = []
        list_keys = [k for k in ("cards", "cases", "messages", "anonymized_u_local_runs", "anonymized_u_local_summary") if isinstance(payload.get(k), list)]
        if list_keys:
            top = {k: v for k, v in payload.items() if k not in list_keys}
            if top:
                extracted.append(_attach_lane_if_absent(top, lane))
            for lk in list_keys:
                for item in payload[lk]:
                    extracted.append(_attach_lane_if_absent(item, lane))
            return extracted or [_attach_lane_if_absent(payload, lane)]
        return [_attach_lane_if_absent(payload, lane)]
    return [{"lane": lane, "body": str(payload)}]


def audit_structured_payload(
    payload: Any,
    *,
    rule0_config: Rule0LaneConfig,
    lane: str = "live",
    label: str = "payload",
) -> AuditBundleResult:
    """Run G2 dual-scan (0/0) and native structured Rule 0 Firewall audit on an in-memory payload."""
    deny_list = rule0_config.to_lane_deny_list()
    scanner_a = RuleStructuredScanner(deny_list=deny_list)
    scanner_b = IndependentByteEntropyScanner(deny_list=deny_list)
    firewall = Rule0Firewall(rule0_config)

    records = _records_from_structured_payload(payload, lane=lane)
    a_count = 0
    b_count = 0
    detail: list[dict[str, Any]] = []

    for idx, rec in enumerate(records):
        fa = scanner_a.scan_record(rec, root_location=f"{label}[{idx}]")
        fb = scanner_b.scan_record(rec, root_location=f"{label}[{idx}]")
        a_count += len(fa)
        b_count += len(fb)
        for f in (*fa, *fb):
            detail.append(
                {
                    "file": label,
                    "scanner": f.scanner,
                    "category": f.category,
                    "carrier": f.carrier,
                    "location": f.location,
                }
            )

    r0 = firewall.check_cumulative_session(records, lane=lane)
    for h in (*r0["single_card_hits"], *r0["cumulative_hits"]):
        detail.append(
            {
                "file": label,
                "scanner": "rule0",
                "category": h.get("category", "rule0_hit"),
                "carrier": h.get("scope", "session"),
                "location": h.get("rule_id", "unknown"),
            }
        )

    passed = a_count == 0 and b_count == 0 and r0["status"] == "passed"
    return AuditBundleResult(
        passed=passed,
        files_scanned=len(records),
        scanner_a_findings=a_count,
        scanner_b_findings=b_count,
        rule0_status=str(r0["status"]),
        rule0_single_hits=int(r0["single_card_hit_count"]),
        rule0_cumulative_hits=int(r0["cumulative_hit_count"]),
        rule0_config_sha256=rule0_config.config_sha256(),
        findings_detail=detail,
    )


def assert_outbound_clean(
    payload: Any,
    *,
    rule0_config: Rule0LaneConfig,
    lane: str = "live",
    label: str = "outbound",
) -> AuditBundleResult:
    """Fail-closed gate verifying an outbound LLM payload or persisted report passes G2 (0/0) + Rule 0."""
    res = audit_structured_payload(payload, rule0_config=rule0_config, lane=lane, label=label)
    if not res.passed:
        cats = [f"{d['scanner']}:{d['category']}" for d in res.findings_detail[:6]]
        raise SecurityAuditError(
            f"Security audit failed fail-closed on {label}: "
            f"G2=({res.scanner_a_findings}/{res.scanner_b_findings}), "
            f"rule0={res.rule0_status} (single={res.rule0_single_hits}, cumulative={res.rule0_cumulative_hits}), "
            f"findings={cats}"
        )
    return res


def audit_directory_artifacts(
    root: Path,
    *,
    rule0_config: Rule0LaneConfig,
    lane: str = "live",
) -> AuditBundleResult:
    """Run G2 dual-scan (0/0) and structured Rule 0 audit over `root`, explicitly rejecting any symlink."""
    deny_list = rule0_config.to_lane_deny_list()
    scanner_a = RuleStructuredScanner(deny_list=deny_list)
    scanner_b = IndependentByteEntropyScanner(deny_list=deny_list)
    firewall = Rule0Firewall(rule0_config)

    root = Path(root)
    if root.is_symlink():
        raise SymlinkRejectedError(f"Symlink audit target rejected: {root}")

    files: list[Path] = []
    if root.is_file():
        files = [root]
    elif root.is_dir():
        for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
            dp = Path(dirpath)
            clean_dirs: list[str] = []
            for d in sorted(dirnames):
                cand = dp / d
                if cand.is_symlink():
                    raise SymlinkRejectedError(f"Symlink directory rejected during audit: {cand}")
                if d != "__pycache__":
                    clean_dirs.append(d)
            dirnames[:] = clean_dirs
            for fn in sorted(filenames):
                cand = dp / fn
                if cand.is_symlink():
                    raise SymlinkRejectedError(f"Symlink file rejected during audit: {cand}")
                if cand.is_file() and cand.suffix.lower() in _TEXT_SUFFIXES:
                    files.append(cand)
        files.sort()
    else:
        raise FileNotFoundError(f"Audit target not found: {root}")

    a_count = 0
    b_count = 0
    detail: list[dict[str, Any]] = []
    structured_cards: list[Any] = []

    for idx, fpath in enumerate(files):
        rel = fpath.name if root.is_file() else str(fpath.relative_to(root))
        text = fpath.read_text(encoding="utf-8", errors="replace")

        # 1. Raw text scan via G2 dual scanners (catches leaks in raw syntax/comments)
        raw_rec = {
            "artifact_index": idx,
            "relative_name": rel,
            "lane": lane,
            "body": text,
        }
        fa = scanner_a.scan_record(raw_rec, root_location=f"artifact[{idx}]")
        fb = scanner_b.scan_record(raw_rec, root_location=f"artifact[{idx}]")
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

        # 2. Structured records for native Rule 0 cross-field & cross-card splice detection
        file_cards = _structured_records_from_file(fpath, rel=rel, text=text, lane=lane)
        structured_cards.extend(file_cards)
        # Also scan structured JSON/JSONL records with G2 to catch structured cred dicts / forbidden keys
        if fpath.suffix.lower() in (".json", ".jsonl"):
            for s_idx, s_rec in enumerate(file_cards):
                s_fa = scanner_a.scan_record(s_rec, root_location=f"artifact[{idx}].struct[{s_idx}]")
                s_fb = scanner_b.scan_record(s_rec, root_location=f"artifact[{idx}].struct[{s_idx}]")
                # Only add findings not already captured by raw scan if structured-specific
                for f in (*s_fa, *s_fb):
                    if f.category in (
                        "structured_kaggle_cred",
                        "ind_structured_kaggle_cred",
                        "forbidden_opaque_key",
                        "forbidden_metadata_key",
                        "forbidden_generic_secret_key",
                        "forbidden_secret_suffix_key",
                        "ind_structured_cred_key",
                    ):
                        if f.scanner == "scanner_a":
                            a_count += 1
                        else:
                            b_count += 1
                        detail.append(
                            {
                                "file": rel,
                                "scanner": f.scanner,
                                "category": f.category,
                                "carrier": f.carrier,
                                "location": f.location,
                            }
                        )

    r0 = firewall.check_cumulative_session(structured_cards, lane=lane)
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
