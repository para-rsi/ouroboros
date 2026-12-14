#!/usr/bin/env python3
"""Minimal fail-closed guard for U-RSI isolated worktrees (Python 3.10+ stdlib only)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import subprocess
from typing import Any, Sequence

TIER_FREE_EVOLUTION = "free_evolution"
TIER_CONTROLLED_EFFICIENCY = "controlled_efficiency"
TIER_IMMUTABLE_KERNEL = "immutable_kernel"
TIER_UNRECOGNIZED = "unrecognized"

_IMMUTABLE_DIRS = frozenset({"e-agent", "e_agent", "rsi-secrets", "gen2-thin-releases", "rsi-research"})
_IMMUTABLE_FILES = frozenset({"rulers.py", "judge.json", "egress_gate.py", "asset_leakage.py", "public_asset.py", "firewall.py", "patch_guard.py", "id_rsa", "id_ed25519"})
_IMMUTABLE_PREFIXES = ("validation_lock", "score_dev", "eval_judge", "sealed_", "pre_reveal_prediction")
_IMMUTABLE_BUDGET_RE = re.compile(r"(?:budget_guard|budget_breaker|cost_limit|billing|license_denylist|license_gate|quota_breaker|spend_limit)", re.I)
_FROZEN_SKILLS_RE = re.compile(r"^rsi-skills-2\.0(?:\..+)?$", re.I)
_CRED_EXT_RE = re.compile(r"\.(?:pem|key|p12|pfx)$", re.I)
_CONTROLLED_FILES = frozenset({"service.py", "cli.py", "executor.py", "model_relay.py", "state.py", "runner.py", "telemetry.py", "session_store.py"})
_CORE_LINE_RE = re.compile(
    r"(?:budget_cap|max_budget|budget_usd|spend_limit|cost_cap|hard_limit|circuit_breaker|"
    r"quota_breaker|deduct_credit|billing_|license_denylist|model_denylist|denylist_block|"
    r"预算上限|预算熔断|计费扣减|许可黑名单)", re.I
)
_PLACEHOLDER_RE = re.compile(r"(?:test|fake|dummy|placeholder|example|synth|sample|mock|xxxx|0000|123456|redacted)", re.I)
_SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str], bool], ...] = (
    ("sk_api_key", re.compile(r"\bsk-(?:proj-|live-|ant-|or-v1-)?[A-Za-z0-9_-]{16,}\b"), True),
    ("github_pat", re.compile(r"\b(?:ghp_[A-Za-z0-9]{20,}|gho_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})\b"), True),
    ("google_api_key", re.compile(r"\bAIza[0-9A-Za-z_-]{20,}\b"), True),
    ("aws_access_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b"), True),
    ("private_key_block", re.compile(r"BEGIN(?: [A-Z0-9]+)* PRIVATE KEY"), False),
)
RULE0_SLUGS = ("enveda-CASMI26", "climx-main-track", "name-that-llm", "google-verifiable-quantum", "squares-in-squares", "word-329", "word329", "ppt322", "ppt-322", "casmi26")
_RULE0_RE = re.compile(r"(?<![A-Za-z0-9])(?:" + "|".join(re.escape(s) for s in RULE0_SLUGS) + r")(?![A-Za-z0-9])", re.I)
_DIFF_HEADER_RE = re.compile(r"^diff --git a/(.+?) b/(.+)$")


def normalize_path(raw: str) -> str:
    p = (raw or "").strip().replace("\\", "/")
    while p.startswith("./"):
        p = p[2:]
    return (p[2:] if p.startswith(("a/", "b/")) else p).lstrip("/")


def classify_path(raw_path: str) -> tuple[str, str, bool]:
    """Return (tier, reason, requires_human_pr_review) with fail-closed defaults."""
    norm = normalize_path(raw_path)
    if not norm or ".." in Path(norm).parts:
        return TIER_IMMUTABLE_KERNEL, "empty path or parent traversal '..' forbidden", True
    parts = Path(norm).parts
    low_parts, base, low_base = [p.lower() for p in parts], parts[-1], parts[-1].lower()
    if any(seg in _IMMUTABLE_DIRS or "rsi-secrets" in seg or _FROZEN_SKILLS_RE.fullmatch(seg) for seg in low_parts):
        return TIER_IMMUTABLE_KERNEL, f"immutable kernel directory in {norm!r}", True
    if low_base == ".env" or (low_base.startswith(".env.") and low_base not in {".env.example", ".env.sample", ".env.template"}):
        return TIER_IMMUTABLE_KERNEL, "sensitive .env credential file", True
    if _CRED_EXT_RE.search(low_base) or low_base in _IMMUTABLE_FILES:
        return TIER_IMMUTABLE_KERNEL, f"immutable security/judge/key file {base!r}", True
    if any(low_base.startswith(p) for p in _IMMUTABLE_PREFIXES) or _IMMUTABLE_BUDGET_RE.search(low_base):
        return TIER_IMMUTABLE_KERNEL, f"immutable judge/lockbox/budget artifact {base!r}", True
    if "tests" in low_parts:
        return TIER_FREE_EVOLUTION, "test suite under tests/", False
    if "pi_extensions" in low_parts and Path(low_base).suffix in {".ts", ".js", ".mjs"}:
        return TIER_FREE_EVOLUTION, "pi extension script", False
    if base == "SKILL.md" or (any(s in {"prompts", "prompt_templates", "templates"} for s in low_parts[:-1]) and Path(low_base).suffix in {".md", ".txt"}):
        return TIER_FREE_EVOLUTION, "generic SKILL.md or prompt template", False
    if (any(s in {"tools", "measurement_tools"} for s in low_parts[:-1]) and low_base.endswith(".py")) or ("scripts" in low_parts[:-1] and low_base.startswith("measure_") and low_base.endswith(".py")):
        return TIER_FREE_EVOLUTION, "generic measurement tool script", False
    if low_base in _CONTROLLED_FILES:
        return TIER_CONTROLLED_EFFICIENCY, f"controlled efficiency layer ({base})", True
    return TIER_UNRECOGNIZED, "unrecognized path outside approved tiers (fail-closed)", True


def _parse_diff(diff_text: str) -> dict[str, dict[str, list[tuple[int, str]]]]:
    files: dict[str, dict[str, list[tuple[int, str]]]] = {}
    cur, lineno = None, 0
    for line in (diff_text or "").splitlines():
        if m := _DIFF_HEADER_RE.match(line):
            old_p, new_p = normalize_path(m.group(1)), normalize_path(m.group(2))
            cur, lineno = new_p or old_p, 0
            files.setdefault(cur, {"added": [], "removed": []})
            if old_p and old_p != cur:
                files.setdefault(old_p, {"added": [], "removed": []})
        elif line.startswith("+++ ") and line[4:].strip() != "/dev/null":
            cur = normalize_path(line[4:].strip())
            files.setdefault(cur, {"added": [], "removed": []})
        elif line.startswith("@@"):
            m_h = re.search(r"\+(\d+)", line)
            lineno = int(m_h.group(1)) if m_h else 0
        elif cur is not None and not line.startswith("--- "):
            if line.startswith("+"):
                files[cur]["added"].append((lineno, line[1:]))
                lineno += 1
            elif line.startswith("-"):
                files[cur]["removed"].append((lineno, line[1:]))
            elif line.startswith(" "):
                lineno += 1
    return files


def audit_diff(diff_text: str, *, changed_files: Sequence[str] | None = None) -> dict[str, Any]:
    parsed = _parse_diff(diff_text)
    for raw in changed_files or ():
        if norm := normalize_path(raw):
            parsed.setdefault(norm, {"added": [], "removed": []})
    tiers: dict[str, list[str]] = {t: [] for t in (TIER_FREE_EVOLUTION, TIER_CONTROLLED_EFFICIENCY, TIER_IMMUTABLE_KERNEL, TIER_UNRECOGNIZED)}
    violations: list[dict[str, Any]] = []
    requires_review = False
    for path in sorted(parsed):
        tier, reason, needs_review = classify_path(path)
        tiers[tier].append(path)
        requires_review = requires_review or needs_review
        if tier in (TIER_IMMUTABLE_KERNEL, TIER_UNRECOGNIZED):
            violations.append({"type": "immutable_kernel_path" if tier == TIER_IMMUTABLE_KERNEL else "unrecognized_path", "path": path, "reason": reason})
        hunks = parsed[path]
        if tier == TIER_CONTROLLED_EFFICIENCY:
            for ln, text in (*hunks["added"], *hunks["removed"]):
                if m := _CORE_LINE_RE.search(text):
                    violations.append({"type": "immutable_kernel_core_keyword", "path": path, "line": ln, "keyword": m.group(0), "reason": f"{path}:{ln} touches budget/billing/breaker keyword {m.group(0)!r}"})
        is_test = "tests" in [p.lower() for p in Path(path).parts] or Path(path).name.lower().startswith("test_")
        for ln, text in hunks["added"]:
            for name, pat, allow_ph in _SECRET_PATTERNS:
                for m in pat.finditer(text):
                    if not (allow_ph and (_PLACEHOLDER_RE.search(m.group(0)) or _PLACEHOLDER_RE.search(text))):
                        violations.append({"type": "secret_leak", "pattern": name, "path": path, "line": ln, "reason": f"suspected {name} secret in {path}:{ln}"})
            if not is_test and (m := _RULE0_RE.search(text)):
                violations.append({"type": "rule0_competition_hardcode", "path": path, "line": ln, "slug": m.group(0), "reason": f"Rule 0: active competition slug {m.group(0)!r} hardcoded in {path}:{ln}"})
    return {"ok": not violations, "changed_files_count": len(parsed), "tiers": tiers, "requires_human_pr_review": requires_review, "auto_apply": False, "violations": violations}


def _git(repo: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["git", "-C", str(repo), "-c", "core.quotepath=false", *args], capture_output=True, text=True, check=False)


def audit_repo(repo_path: Path | str, base_ref: str = "main") -> dict[str, Any]:
    repo = Path(repo_path).expanduser().resolve()
    if not repo.is_dir():
        raise FileNotFoundError(f"Repository path not found: {repo}")
    if _git(repo, "rev-parse", "--git-dir").returncode != 0:
        raise ValueError(f"Not a git repository: {repo}")
    if _git(repo, "rev-parse", "--verify", base_ref).returncode != 0:
        raise ValueError(f"Invalid git base ref {base_ref!r} in {repo}")
    mb = _git(repo, "merge-base", base_ref, "HEAD")
    diff_base = mb.stdout.strip() if mb.returncode == 0 and mb.stdout.strip() else base_ref
    diff_proc = _git(repo, "diff", "--unified=3", diff_base)
    if diff_proc.returncode != 0:
        raise RuntimeError(f"git diff failed: {diff_proc.stderr.strip()}")
    changed = [ln.strip() for ln in _git(repo, "diff", "--name-only", diff_base).stdout.splitlines() if ln.strip()]
    extra: list[str] = []
    for line in _git(repo, "status", "--porcelain", "--untracked-files=all").stdout.splitlines():
        if line.startswith("?? ") and (rel := line[3:].strip().strip('"')):
            changed.append(rel)
            fp = repo / rel
            if fp.is_file() and not fp.is_symlink():
                if body := "\n".join(f"+{ln}" for ln in fp.read_text(encoding="utf-8", errors="ignore").splitlines()):
                    extra.append(f"diff --git a/{rel} b/{rel}\n--- /dev/null\n+++ b/{rel}\n@@ -0,0 +1 @@\n{body}\n")
    report = audit_diff(diff_proc.stdout + ("\n" + "\n".join(extra) if extra else ""), changed_files=changed)
    return {"repo": str(repo), "base": base_ref, "diff_base": diff_base, **report}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fail-closed safety guard for U-RSI isolated git worktrees.")
    parser.add_argument("--repo", required=True, help="Path to isolated git worktree.")
    parser.add_argument("--base", default="main", help="Base git ref to diff against (default: main).")
    args = parser.parse_args(argv)
    try:
        report = audit_repo(args.repo, args.base)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(json.dumps({"ok": False, "auto_apply": False, "error": str(exc)}, indent=2, ensure_ascii=False))
        return 1
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
