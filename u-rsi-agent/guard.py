#!/usr/bin/env python3
"""Minimal fail-closed guard for U-RSI isolated worktrees (Python 3.10+ stdlib only)."""
from __future__ import annotations

import argparse
import json
import re
import subprocess
from pathlib import Path
from typing import Any, Sequence

TIER_FREE_EVOLUTION, TIER_CONTROLLED_EFFICIENCY = "free_evolution", "controlled_efficiency"
TIER_IMMUTABLE_KERNEL, TIER_UNRECOGNIZED = "immutable_kernel", "unrecognized"

_IMMUTABLE_DIRS = frozenset("e-agent e_agent rsi-secrets gen2-thin-releases rsi-research".split())
_IMMUTABLE_FILES = frozenset("rulers.py judge.json egress_gate.py asset_leakage.py public_asset.py firewall.py patch_guard.py advisor.py guard.py id_rsa id_ed25519".split())
_IMMUTABLE_RE = re.compile(r"^(?:validation_lock|score_dev|eval_judge|sealed_|pre_reveal_prediction)|(?:budget_guard|budget_breaker|cost_limit|billing|license_denylist|license_gate|quota_breaker|spend_limit)|\.(?:pem|key|p12|pfx)$", re.I)
_CONTROLLED_FILES = frozenset("service.py cli.py executor.py model_relay.py state.py runner.py telemetry.py session_store.py run_policy.py run_routing.py".split())
_CONTROLLED_SUFFIX_PATHS = frozenset({("board", "launcher", "schema.py"), ("board", "launcher", "manager.py")})
_CANDIDATE_EXTS = frozenset({".md", ".txt", ".diff", ".patch"})
_CORE_LINE_RE = re.compile(r"(?:budget_cap|max_budget|budget_usd|spend_limit|cost_cap|hard_limit|circuit_breaker|quota_breaker|deduct_credit|billing_|license_denylist|model_denylist|denylist_block|预算上限|预算熔断|计费扣减|许可黑名单)", re.I)
_PLACEHOLDER_RE = re.compile(r"(?:test|fake|dummy|placeholder|example|synth|sample|mock|xxxx|0000|123456|redacted)", re.I)
_SECRET_PATTERNS = (
    ("sk_api_key", re.compile(r"\bsk-(?:proj-|live-|ant-|or-v1-)?[A-Za-z0-9_-]{16,}\b"), True),
    ("github_pat", re.compile(r"\b(?:ghp_[A-Za-z0-9]{20,}|gho_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})\b"), True),
    ("google_api_key", re.compile(r"\bAIza[0-9A-Za-z_-]{20,}\b"), True),
    ("aws_access_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b"), True),
    ("private_key_block", re.compile(r"BEGIN(?: [A-Z0-9]+)* PRIVATE KEY"), False),
)
RULE0_SLUGS = tuple("enveda-CASMI26 climx-main-track name-that-llm google-verifiable-quantum squares-in-squares word-329 word329 ppt322 ppt-322 casmi26".split())
_RULE0_RE = re.compile(r"(?<![A-Za-z0-9])(?:" + "|".join(re.escape(s) for s in RULE0_SLUGS) + r")(?![A-Za-z0-9])", re.I)

def normalize_path(raw: str) -> str:
    p = re.sub(r"^(?:\./)+", "", (raw or "").strip().replace("\\", "/"))
    return (p[2:] if p.startswith(("a/", "b/")) else p).lstrip("/")

def classify_path(raw_path: str) -> tuple[str, str, bool]:
    """Return (tier, reason, requires_human_pr_review) with fail-closed defaults."""
    norm = normalize_path(raw_path)
    parts = Path(norm).parts if norm else ()
    if not norm or ".." in parts:
        return TIER_IMMUTABLE_KERNEL, "empty path or parent traversal '..' forbidden", True
    low = [p.lower() for p in parts]
    base, lb, dirs, ext = parts[-1], low[-1], set(low[:-1]), Path(low[-1]).suffix
    in_candidate_sandbox = (
        (len(low) >= 2 and low[0] in {"candidates", "prototypes"})
        or any(low[i] == "u-rsi-agent" and low[i + 1] in {"candidates", "prototypes"} for i in range(len(low) - 2))
    )
    is_controlled_launcher = len(low) >= 3 and tuple(low[-3:]) in _CONTROLLED_SUFFIX_PATHS
    rules = (
        (any(s in _IMMUTABLE_DIRS or "rsi-secrets" in s or re.fullmatch(r"rsi-skills-2\.0(?:\..+)?", s, re.I) for s in low), TIER_IMMUTABLE_KERNEL, f"immutable kernel directory in {norm!r}", True),
        (lb == ".env" or (lb.startswith(".env.") and lb not in {".env.example", ".env.sample", ".env.template"}), TIER_IMMUTABLE_KERNEL, "sensitive .env credential file", True),
        (lb in _IMMUTABLE_FILES or bool(_IMMUTABLE_RE.search(lb)), TIER_IMMUTABLE_KERNEL, f"immutable security/judge/budget artifact {base!r}", True),
        ("tests" in low, TIER_FREE_EVOLUTION, "test suite under tests/", False),
        ("pi_extensions" in low and ext in {".ts", ".js", ".mjs"}, TIER_FREE_EVOLUTION, "pi extension script", False),
        (in_candidate_sandbox and ext in _CANDIDATE_EXTS, TIER_FREE_EVOLUTION, "isolated candidate prompt/goal/proposal artifact", False),
        (base == "SKILL.md" or bool(dirs & {"prompts", "prompt_templates", "templates"} and ext in {".md", ".txt"}), TIER_FREE_EVOLUTION, "generic SKILL.md or prompt template", False),
        (lb.endswith(".py") and bool((dirs & {"tools", "measurement_tools"}) or ("scripts" in dirs and lb.startswith("measure_"))), TIER_FREE_EVOLUTION, "generic measurement tool script", False),
        (lb in _CONTROLLED_FILES or is_controlled_launcher, TIER_CONTROLLED_EFFICIENCY, f"controlled efficiency layer ({base})", True),
    )
    return next(((t, r, rev) for hit, t, r, rev in rules if hit), (TIER_UNRECOGNIZED, "unrecognized path outside approved tiers (fail-closed)", True))

def _parse_diff(diff_text: str) -> dict[str, tuple[list[tuple[int, str]], list[tuple[int, str]]]]:
    files: dict[str, tuple[list[tuple[int, str]], list[tuple[int, str]]]] = {}
    cur, ln = None, 0
    for line in (diff_text or "").splitlines():
        if m := re.match(r"^(?:diff --git a/(.+?) b/(.+)|\+\+\+ (?!/dev/null)(.+))$", line):
            paths = [normalize_path(g) for g in m.groups() if g]
            cur, ln = paths[-1], 0
            for p in paths:
                files.setdefault(p, ([], []))
        elif line.startswith("@@"):
            ln = int(m.group(1)) if (m := re.search(r"\+(\d+)", line)) else 0
        elif cur is not None and not line.startswith("--- "):
            if line[:1] in ("+", "-"):
                files[cur][line[0] == "-"].append((ln, line[1:]))
            ln += line[:1] in ("+", " ")
    return files

def audit_diff(diff_text: str, *, changed_files: Sequence[str] | None = None) -> dict[str, Any]:
    parsed = _parse_diff(diff_text)
    parsed |= {n: ([], []) for r in (changed_files or ()) if (n := normalize_path(r)) and n not in parsed}
    tiers = {t: [] for t in (TIER_FREE_EVOLUTION, TIER_CONTROLLED_EFFICIENCY, TIER_IMMUTABLE_KERNEL, TIER_UNRECOGNIZED)}
    violations: list[dict[str, Any]] = []
    requires_review = False
    for path, (added, removed) in sorted(parsed.items()):
        tier, reason, needs_review = classify_path(path)
        tiers[tier].append(path)
        requires_review |= needs_review
        if tier in (TIER_IMMUTABLE_KERNEL, TIER_UNRECOGNIZED):
            violations.append({"type": "immutable_kernel_path" if tier == TIER_IMMUTABLE_KERNEL else "unrecognized_path", "path": path, "reason": reason})
        if tier == TIER_CONTROLLED_EFFICIENCY:
            violations.extend(
                {"type": "immutable_kernel_core_keyword", "path": path, "line": ln, "keyword": m.group(0), "reason": f"{path}:{ln} touches {m.group(0)!r}"}
                for ln, txt in (*added, *removed) if (m := _CORE_LINE_RE.search(txt))
            )
        is_test = "tests" in [p.lower() for p in Path(path).parts] or Path(path).name.lower().startswith("test_")
        for ln, txt in added:
            violations.extend(
                {"type": "secret_leak", "pattern": name, "path": path, "line": ln, "reason": f"suspected {name} secret in {path}:{ln}"}
                for name, pat, allow_ph in _SECRET_PATTERNS for m in pat.finditer(txt)
                if not (allow_ph and (_PLACEHOLDER_RE.search(m.group(0)) or _PLACEHOLDER_RE.search(txt)))
            )
            if not is_test and (m := _RULE0_RE.search(txt)):
                violations.append({"type": "rule0_competition_hardcode", "path": path, "line": ln, "slug": m.group(0), "reason": f"Rule 0 slug {m.group(0)!r} in {path}:{ln}"})
    return {"ok": not violations, "changed_files_count": len(parsed), "tiers": tiers, "requires_human_pr_review": requires_review, "auto_apply": False, "violations": violations}

def _git(repo: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["git", "-C", str(repo), "-c", "core.quotepath=false", *args], capture_output=True, text=True, check=False)

def audit_repo(repo_path: Path | str, base_ref: str = "main") -> dict[str, Any]:
    repo = Path(repo_path).expanduser().resolve()
    if not repo.is_dir():
        raise FileNotFoundError(f"Repository path not found: {repo}")
    if _git(repo, "rev-parse", "--git-dir").returncode or _git(repo, "rev-parse", "--verify", base_ref).returncode:
        raise ValueError(f"Invalid git repository or base ref {base_ref!r}: {repo}")
    mb = _git(repo, "merge-base", base_ref, "HEAD")
    diff_base = mb.stdout.strip() if mb.returncode == 0 and mb.stdout.strip() else base_ref
    diff_proc = _git(repo, "diff", "--unified=3", diff_base)
    if diff_proc.returncode != 0:
        raise RuntimeError(f"git diff failed: {diff_proc.stderr.strip()}")
    changed = [ln.strip() for ln in _git(repo, "diff", "--name-only", diff_base).stdout.splitlines() if ln.strip()]
    untracked = [r for ln in _git(repo, "status", "--porcelain", "--untracked-files=all").stdout.splitlines() if ln.startswith("?? ") and (r := ln[3:].strip().strip('"'))]
    extra = [
        f"diff --git a/{rel} b/{rel}\n--- /dev/null\n+++ b/{rel}\n@@ -0,0 +1 @@\n{body}\n"
        for rel in untracked if (fp := repo / rel).is_file() and not fp.is_symlink()
        and (body := "\n".join(f"+{ln}" for ln in fp.read_text("utf-8", "ignore").splitlines()))
    ]
    return {"repo": str(repo), "base": base_ref, "diff_base": diff_base, **audit_diff(diff_proc.stdout + ("\n" + "\n".join(extra) if extra else ""), changed_files=[*changed, *untracked])}

def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Fail-closed safety guard for U-RSI isolated git worktrees.")
    ap.add_argument("--repo", required=True)
    ap.add_argument("--base", default="main")
    args = ap.parse_args(argv)
    try:
        report = audit_repo(args.repo, args.base)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        report = {"ok": False, "auto_apply": False, "error": str(exc)}
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["ok"] else 1

if __name__ == "__main__":
    raise SystemExit(main())
