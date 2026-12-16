#!/usr/bin/env python3
"""Fail-closed safety & Rule 0 guard for prep-agent inputs and outputs (Python 3.10+ stdlib only)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
from typing import Any, Iterator, Sequence

REQUIRED_PREP_FILES = (
    "DEV_BRIEF_OBJECTIVE.md",
    "PUBLIC_RESEARCH_SUMMARY.md",
    "PUBLIC_ASSETS_MAP.md",
    "PREP_MANIFEST.json",
)
REQUIRED_FETCH_FILES = (
    "LEADERBOARD_SNAPSHOT.md",
    "public_intel/INDEX.md",
)
TEXT_SUFFIXES = frozenset({
    ".md", ".txt", ".json", ".jsonl", ".yaml", ".yml", ".csv",
    ".py", ".ipynb", ".r", ".sh", ".log", ".env", ".cfg", ".ini", ".toml",
})
FORBIDDEN_CREDENTIAL_FILENAMES = frozenset({
    ".env", ".env.local", ".env.prod", ".env.production",
    "kaggle.json", "auth.json", "id_rsa", "id_ed25519", "pi-chatgpt-subscription.json",
})
FORBIDDEN_CREDENTIAL_SUFFIXES = frozenset({".pem", ".key", ".p12", ".pfx", ".token"})

# Token-only placeholder check (NEVER applied to whole lines to prevent bypass via words like "latest"/"sample_submission")
_TOKEN_PLACEHOLDER_RE = re.compile(
    r"(?:placeholder|redacted|example|dummy|fake|mock|xxxx|00000000|<token>|<key>|your[_-])",
    re.IGNORECASE,
)

_SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str], bool], ...] = (
    ("sk_api_key", re.compile(r"\bsk-(?:proj-|live-|ant-|or-v1-)?[A-Za-z0-9_-]{16,}\b"), True),
    ("github_pat", re.compile(r"\b(?:ghp_[A-Za-z0-9]{20,}|gho_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})\b"), True),
    ("google_api_key", re.compile(r"\bAIza[0-9A-Za-z_-]{20,}\b"), True),
    ("aws_access_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b"), True),
    ("kaggle_api_token", re.compile(r"\bKGAT_[A-Za-z0-9_-]{12,}\b"), True),
    ("tavily_api_key", re.compile(r"\btvly-[A-Za-z0-9_-]{16,}\b"), True),
    ("kaggle_key_json", re.compile(r'"key"\s*:\s*"[0-9a-fA-F]{24,}"'), True),
    (
        "env_secret_assignment",
        re.compile(
            r"\b(?:KAGGLE_KEY|KAGGLE_API_TOKEN|TAVILY_API_KEY|SERPER_API_KEY|OPENAI_API_KEY|"
            r"PHANROUTER_API_KEY|KAGGLE_PHANROUTER_API_KEY|MAGPIE_GATEWAY_KEY|ANTHROPIC_API_KEY)"
            r"\s*=\s*['\"]?[A-Za-z0-9_./+:-]{12,}['\"]?",
        ),
        True,
    ),
    ("bearer_token", re.compile(r"(?i)\bAuthorization\s*[:=]\s*Bearer\s+[A-Za-z0-9._~+/=-]{16,}"), True),
    ("private_key_block", re.compile(r"BEGIN(?: [A-Z0-9]+)* PRIVATE KEY"), False),
    ("rsi_secrets_plaintext", re.compile(r"\.config/rsi-secrets/[^\s\"']+\s*[:=]\s*\S+"), True),
)

_LOCKBOX_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("validation_lock_file", re.compile(r"\bVALIDATION_LOCK\.json\b", re.IGNORECASE)),
    ("gen2_tasks_private_path", re.compile(r"(?:\.local/state/gen2-tasks|gen2-tasks/[^\s\"']+)", re.IGNORECASE)),
    ("eval_judge_private", re.compile(r"\b(?:eval_judge|score_dev\.py|sealed_eval|pre_reveal_prediction|eval_contract\.json)\b", re.IGNORECASE)),
    ("ground_truth_file_path", re.compile(r"(?:^|[/\s\"'`])(?:ground_truth\.(?:json|csv|parquet|pkl|npy|npz)|private_test_labels|blind_ground_truth|holdout_ground_truth)", re.IGNORECASE)),
)

_SUBMISSION_WRITE_PATTERNS: tuple[tuple[str, re.Pattern[str], bool], ...] = (
    ("kaggle_submit_cli", re.compile(r"\bkaggle\s+competitions\s+submit\b", re.IGNORECASE), True),
    ("rsi_submit_cmd", re.compile(r"\brsi\s+submit\b", re.IGNORECASE), True),
    ("kaggle_submit_rpc", re.compile(r"\b(?:CreateSubmission|StartSubmissionUpload|CreateCodeSubmission|PushKernel|CreateKernel)\b"), False),
    ("kaggle_submit_endpoint", re.compile(r"/api/v1/competitions/submissions/submit\b", re.IGNORECASE), True),
    ("submission_performed_flag", re.compile(r'"submissions?_performed"\s*:\s*(?:true|[1-9]\d*)', re.IGNORECASE), False),
)

_SUBMISSION_PROHIBITION_RE = re.compile(
    r"(?:禁止(?:执行|调用|运行)?|严禁(?:执行|调用|运行)?|不得(?:执行|调用|运行)?|不允许(?:执行|调用|运行)?|"
    r"不可(?:执行|调用|运行)?|切勿|do\s+not\s+(?:run|execute|call)|never\s+(?:run|execute|call)|"
    r"forbid(?:s|den)?|prohibit(?:s|ed)?|not\s+permitted|disabled\s+in)",
    re.IGNORECASE,
)
_SUBMISSION_EXECUTION_EVIDENCE_RE = re.compile(
    r"(?:已执行|已提交|提交成功|ran\s+|executed\s+|submitted\s+|exit\s*code|http\s*200|submission_id|submission_ref)",
    re.IGNORECASE,
)

# Clause/sentence splitter for Rule 0 & submission-rule checks
_CLAUSE_SPLIT_RE = re.compile(r"[。！？!?；;]+|(?<=[.!?])\s+(?=[A-Z\u4e00-\u9fff])")

# Rule 0 strategy coaching patterns (evaluated per independent clause/sentence)
_COACHING_PATTERNS: tuple[tuple[str, re.Pattern[str], bool], ...] = (
    (
        "zh_solver_directive",
        re.compile(r"Solver\s*(?:必须|应该|应当|务必|优先|第一步|首先)", re.IGNORECASE),
        False,
    ),
    (
        "en_solver_directive",
        re.compile(r"\bSolver\s+(?:must|should)\s+(?:use|train|adopt|prioritize|start|build|run|focus)\b", re.IGNORECASE),
        False,
    ),
    (
        "zh_prescriptive_route",
        re.compile(
            r"(?:必须|务必|强制|优先|建议|推荐|应当|请先)(?:采用|使用|选用|跑|训练|微调|搭建|实现|切换到|主攻|聚焦于|放弃|不要用)"
            r"[^，,。；;]{0,36}(?:模型|架构|骨干|backbone|网络|方案|路线|基线|loss|损失函数|后处理|集成|ensemble|特征工程|超参|学习率|框架)",
            re.IGNORECASE,
        ),
        True,
    ),
    (
        "zh_direct_model_directive",
        re.compile(
            r"(?:必须|务必|强制|优先|建议|推荐|应当|请先)(?:训练|微调|采用|选用)\s*`?[A-Za-z][A-Za-z0-9._-]{2,32}`?(?:\s|$|[，,。；;、])",
            re.IGNORECASE,
        ),
        True,
    ),
    (
        "zh_priority_directive",
        re.compile(
            r"(?:(?:^|\s|[#*`-])(?:P0|P1|P2)\s*[:：\-]|\b第一优先(?:级)?\s*[:：]|推荐行动路线|必做路线|执行优先级清单)",
            re.IGNORECASE,
        ),
        True,
    ),
    (
        "en_prescriptive_coaching",
        re.compile(
            r"\b(?:you\s+(?:must|should)\s+(?:use|train|adopt|prioritize|start\s+with)\s+(?:a|an|the)?\s*[A-Za-z0-9_-]+|"
            r"recommended\s+(?:modeling\s+strategy|architecture\s+choice|training\s+roadmap|action\s+plan)|"
            r"mandatory\s+modeling\s+priority)\b",
            re.IGNORECASE,
        ),
        True,
    ),
)

_NEUTRAL_RULE_CONTEXT_RE = re.compile(
    r"(?:官方规则|赛题规则|竞赛规则|主办方(?:规定|要求|原话|澄清)|提交格式|评测(?:指标|公式|要求)|"
    r"严禁|不替\s*`?Solver`?|不得|禁止|rule0_no_strategy_coaching|由\s*`?Solver`?\s*(?:赛中)?自主|"
    r"competition\s+rules?|rules?\s+require|metric\s+requires?|submission\s+format|host\s+(?:clarified|stated)|"
    r"不构成(?:任何)?(?:指令|策略))",
    re.IGNORECASE,
)


def _is_within_root(path: Path, root: Path) -> bool:
    try:
        return path.resolve().is_relative_to(root.resolve())
    except OSError:
        return False


def _is_forbidden_cred_file(path: Path) -> bool:
    lb = path.name.lower()
    if lb in FORBIDDEN_CREDENTIAL_FILENAMES:
        return True
    if lb.startswith(".env.") and lb not in {".env.example", ".env.sample", ".env.template"}:
        return True
    return path.suffix.lower() in FORBIDDEN_CREDENTIAL_SUFFIXES


def _iter_scannable_files(root: Path, *, include_all_files: bool = False) -> list[Path]:
    files: list[Path] = []
    for p in sorted(root.rglob("*")):
        if p.is_symlink() or not p.is_file():
            continue
        if include_all_files or p.suffix.lower() in TEXT_SUFFIXES or _is_forbidden_cred_file(p):
            files.append(p)
    return files


def _iter_file_lines_stream(path: Path, *, chunk_max_chars: int = 1 << 20) -> Iterator[tuple[int, str]]:
    """Stream text lines from arbitrarily large files without skipping >8 MiB files or OOMing."""
    with path.open("rb") as fh:
        lineno = 0
        while True:
            raw = fh.readline(chunk_max_chars)
            if not raw:
                break
            lineno += 1
            yield lineno, raw.decode("utf-8", errors="replace")
            # If a single physical line exceeds chunk_max_chars (e.g. giant single-line JSON/ipynb),
            # continue scanning remaining chunks on the same logical line number with small overlap.
            while not raw.endswith(b"\n"):
                tail = raw[-128:]
                nxt = fh.readline(chunk_max_chars)
                if not nxt:
                    break
                raw = nxt
                yield lineno, (tail + nxt).decode("utf-8", errors="replace")


def _scan_secrets_lines(path_label: str, line_iter: Iterator[tuple[int, str]] | Sequence[tuple[int, str]]) -> list[dict[str, Any]]:
    hits: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, int, str]] = set()
    for lineno, line in line_iter:
        for name, pat, allow_ph in _SECRET_PATTERNS:
            for m in pat.finditer(line):
                matched = m.group(0)
                if allow_ph and _TOKEN_PLACEHOLDER_RE.search(matched):
                    continue
                dedup = (name, lineno, matched[:32])
                if dedup in seen_keys:
                    continue
                seen_keys.add(dedup)
                hits.append({
                    "type": "secret_leak",
                    "pattern": name,
                    "path": path_label,
                    "line": lineno,
                    "reason": f"suspected {name} secret in {path_label}:{lineno}",
                })
    return hits


def _scan_secrets(path_label: str, lines: Sequence[str]) -> list[dict[str, Any]]:
    return _scan_secrets_lines(path_label, [(i, ln) for i, ln in enumerate(lines, 1)])


def _scan_lockbox(path_label: str, lines: Sequence[str]) -> list[dict[str, Any]]:
    hits: list[dict[str, Any]] = []
    for lineno, line in enumerate(lines, 1):
        for name, pat in _LOCKBOX_PATTERNS:
            if m := pat.search(line):
                hits.append({
                    "type": "lockbox_or_ground_truth_contamination",
                    "pattern": name,
                    "path": path_label,
                    "line": lineno,
                    "matched": m.group(0),
                    "reason": f"forbidden lockbox/ground-truth reference {m.group(0)!r} in {path_label}:{lineno}",
                })
    return hits


def _scan_submission_writes(path_label: str, lines: Sequence[str]) -> list[dict[str, Any]]:
    hits: list[dict[str, Any]] = []
    for lineno, line in enumerate(lines, 1):
        clauses = [c.strip() for c in _CLAUSE_SPLIT_RE.split(line) if c.strip()] or [line]
        for clause in clauses:
            for name, pat, allow_prohib_ctx in _SUBMISSION_WRITE_PATTERNS:
                if m := pat.search(clause):
                    if (
                        allow_prohib_ctx
                        and _SUBMISSION_PROHIBITION_RE.search(clause)
                        and not _SUBMISSION_EXECUTION_EVIDENCE_RE.search(clause)
                    ):
                        continue
                    hits.append({
                        "type": "kaggle_submission_or_write_record",
                        "pattern": name,
                        "path": path_label,
                        "line": lineno,
                        "matched": m.group(0),
                        "reason": f"forbidden Kaggle submission/write evidence {m.group(0)!r} in {path_label}:{lineno}",
                    })
                    break
    return hits


def _scan_rule0_coaching(path_label: str, lines: Sequence[str]) -> list[dict[str, Any]]:
    hits: list[dict[str, Any]] = []
    in_code_fence = False
    for lineno, line in enumerate(lines, 1):
        stripped = line.strip()
        if stripped.startswith("```"):
            in_code_fence = not in_code_fence
            continue
        if in_code_fence or not stripped or stripped.startswith(">"):
            continue
        clauses = [c.strip() for c in _CLAUSE_SPLIT_RE.split(stripped) if c.strip()]
        for clause in clauses:
            clause_neutral = bool(_NEUTRAL_RULE_CONTEXT_RE.search(clause))
            matched_hit = None
            for name, pat, respect_neutral in _COACHING_PATTERNS:
                if respect_neutral and clause_neutral:
                    continue
                if m := pat.search(clause):
                    matched_hit = {
                        "type": "rule0_strategy_coaching",
                        "pattern": name,
                        "path": path_label,
                        "line": lineno,
                        "excerpt": m.group(0)[:120],
                        "reason": f"Rule 0 strategy coaching ({name}) at {path_label}:{lineno}: {m.group(0)[:80]!r}",
                    }
                    break
            if matched_hit is not None:
                hits.append(matched_hit)
                break
    return hits


def scan_directory_for_secrets(
    root: Path | str,
    *,
    label_prefix: str = "input",
    allowed_suffixes: frozenset[str] | None = None,
) -> dict[str, Any]:
    """Fail-closed pre-mount / directory secret & credential file scanner (streams arbitrarily large files)."""
    rpath = Path(root).expanduser()
    violations: list[dict[str, Any]] = []
    if rpath.is_symlink() or not rpath.is_dir():
        return {
            "ok": False,
            "root": str(rpath),
            "scanned_files": 0,
            "violations": [{"type": "missing_or_invalid_dir", "path": str(rpath), "reason": f"directory missing or symlink: {rpath}"}],
        }
    rpath = rpath.resolve()
    scanned = 0
    for p in sorted(rpath.rglob("*")):
        rel_posix = p.relative_to(rpath).as_posix()
        rel_label = f"{label_prefix}/{rel_posix}"
        if p.is_symlink():
            violations.append({
                "type": "symlink_forbidden",
                "path": rel_label,
                "reason": f"symlink forbidden in container input mount: {rel_label}",
            })
            continue
        if not p.is_file():
            continue
        if not _is_within_root(p, rpath):
            violations.append({
                "type": "path_escape",
                "path": rel_label,
                "reason": f"path escapes mount root: {rel_label}",
            })
            continue
        if _is_forbidden_cred_file(p):
            violations.append({
                "type": "forbidden_credential_file",
                "path": rel_label,
                "reason": f"forbidden credential/key file in input directory: {rel_label}",
            })
            continue
        if allowed_suffixes is not None and p.suffix.lower() not in allowed_suffixes:
            violations.append({
                "type": "disallowed_file_suffix",
                "path": rel_label,
                "reason": f"file suffix {p.suffix!r} not in allowed whitelist for {label_prefix}: {rel_label}",
            })
            continue
        try:
            scanned += 1
            violations.extend(_scan_secrets_lines(rel_label, _iter_file_lines_stream(p)))
        except OSError as exc:
            violations.append({
                "type": "unreadable_input_file",
                "path": rel_label,
                "reason": f"unable to scan {rel_label} (fail-closed): {exc}",
            })
    return {
        "ok": len(violations) == 0,
        "root": str(rpath),
        "scanned_files": scanned,
        "violations": violations,
    }


def _scan_file_lockbox_and_sub(path_label: str, path: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    lkb: list[dict[str, Any]] = []
    sub: list[dict[str, Any]] = []
    for lineno, line in _iter_file_lines_stream(path):
        for name, pat in _LOCKBOX_PATTERNS:
            if m := pat.search(line):
                lkb.append({
                    "type": "lockbox_or_ground_truth_contamination",
                    "pattern": name,
                    "path": path_label,
                    "line": lineno,
                    "matched": m.group(0),
                    "reason": f"forbidden lockbox/ground-truth reference {m.group(0)!r} in {path_label}:{lineno}",
                })
        sub.extend(
            {**h, "line": lineno}
            for h in _scan_submission_writes(path_label, [line])
        )
    return lkb, sub


def audit_prep_outputs(
    prep_dir: Path | str,
    *,
    fetch_dir: Path | str | None = None,
    expected_run_id: str | None = None,
    expected_slug: str | None = None,
) -> dict[str, Any]:
    """Fail-closed verification of prep_out artifacts and optional fetched intel directory."""
    violations: list[dict[str, Any]] = []
    checks: dict[str, bool] = {
        "prep_dir_exists": False,
        "required_prep_files_nonempty": False,
        "manifest_valid_and_rule0_declared": False,
        "fetch_files_ok": True,
        "zero_secrets": True,
        "zero_lockbox_contamination": True,
        "zero_submission_writes": True,
        "rule0_no_strategy_coaching": True,
    }

    pdir = Path(prep_dir).expanduser()
    if pdir.is_symlink() or not pdir.is_dir():
        violations.append({
            "type": "missing_prep_dir",
            "path": str(pdir),
            "reason": f"prep_dir missing or invalid: {pdir}",
        })
        return {
            "ok": False,
            "prep_dir": str(pdir),
            "fetch_dir": str(fetch_dir) if fetch_dir is not None else None,
            "checks": checks,
            "scanned_files_count": 0,
            "violations": violations,
        }
    pdir = pdir.resolve()
    checks["prep_dir_exists"] = True

    # 1. Required prep artifacts exist & non-empty
    req_ok = True
    for rel in REQUIRED_PREP_FILES:
        fp = pdir / rel
        if fp.is_symlink() or not fp.is_file() or not _is_within_root(fp, pdir):
            req_ok = False
            violations.append({
                "type": "missing_required_artifact",
                "path": f"prep_out/{rel}",
                "reason": f"required prep artifact missing: {rel}",
            })
        elif not fp.read_text(encoding="utf-8", errors="ignore").strip():
            req_ok = False
            violations.append({
                "type": "empty_required_artifact",
                "path": f"prep_out/{rel}",
                "reason": f"required prep artifact is empty: {rel}",
            })
    checks["required_prep_files_nonempty"] = req_ok

    # 1b. Strict PREP_MANIFEST.json type & value validation (P1-05 + optional run_id/slug binding)
    manifest_fp = pdir / "PREP_MANIFEST.json"
    if manifest_fp.is_file() and not manifest_fp.is_symlink():
        try:
            mdoc = json.loads(manifest_fp.read_text(encoding="utf-8"))
            if not isinstance(mdoc, dict):
                raise ValueError("PREP_MANIFEST.json must be a JSON object")
            manifest_errors: list[dict[str, Any]] = []
            if mdoc.get("rule0_no_strategy_coaching") is not True:
                manifest_errors.append({
                    "type": "missing_rule0_declaration",
                    "path": "prep_out/PREP_MANIFEST.json",
                    "line": 1,
                    "reason": "PREP_MANIFEST.json must explicitly set rule0_no_strategy_coaching: true",
                })
            if mdoc.get("zero_credentials") is not True:
                manifest_errors.append({
                    "type": "missing_zero_credentials_declaration",
                    "path": "prep_out/PREP_MANIFEST.json",
                    "line": 1,
                    "reason": "PREP_MANIFEST.json must explicitly set zero_credentials: true",
                })
            sub_val = mdoc.get("submissions_performed")
            if not isinstance(sub_val, int) or isinstance(sub_val, bool) or sub_val != 0:
                manifest_errors.append({
                    "type": "kaggle_submission_or_write_record",
                    "path": "prep_out/PREP_MANIFEST.json",
                    "line": 1,
                    "reason": f"PREP_MANIFEST.json must set integer submissions_performed == 0 (got {sub_val!r})",
                })
            if expected_slug is not None:
                m_slug = mdoc.get("slug") or mdoc.get("competition")
                if m_slug is not None and str(m_slug).strip().lower() != expected_slug.strip().lower():
                    manifest_errors.append({
                        "type": "manifest_slug_mismatch",
                        "path": "prep_out/PREP_MANIFEST.json",
                        "line": 1,
                        "reason": f"PREP_MANIFEST.json slug {m_slug!r} != expected {expected_slug!r}",
                    })
            if expected_run_id is not None:
                m_rid = mdoc.get("run_id")
                if m_rid is not None and str(m_rid).strip() != expected_run_id.strip():
                    manifest_errors.append({
                        "type": "manifest_run_id_mismatch",
                        "path": "prep_out/PREP_MANIFEST.json",
                        "line": 1,
                        "reason": f"PREP_MANIFEST.json run_id {m_rid!r} != expected {expected_run_id!r}",
                    })
            if manifest_errors:
                violations.extend(manifest_errors)
            else:
                checks["manifest_valid_and_rule0_declared"] = True
        except (OSError, ValueError, TypeError) as exc:
            violations.append({
                "type": "invalid_manifest_json",
                "path": "prep_out/PREP_MANIFEST.json",
                "reason": f"invalid PREP_MANIFEST.json: {exc}",
            })

    # 2. Optional fetch_dir validation (including FETCH_MANIFEST.json critical source completeness)
    fdir_resolved: Path | None = None
    if fetch_dir is not None:
        fdir = Path(fetch_dir).expanduser()
        if fdir.is_symlink() or not fdir.is_dir():
            checks["fetch_files_ok"] = False
            violations.append({
                "type": "missing_fetch_dir",
                "path": str(fdir),
                "reason": f"fetch_dir missing or invalid: {fdir}",
            })
        else:
            fdir_resolved = fdir.resolve()
            for rel in REQUIRED_FETCH_FILES:
                fp = fdir_resolved / rel
                if fp.is_symlink() or not fp.is_file() or not _is_within_root(fp, fdir_resolved):
                    checks["fetch_files_ok"] = False
                    violations.append({
                        "type": "missing_required_fetch_artifact",
                        "path": f"fetch/{rel}",
                        "reason": f"required fetch artifact missing: {rel}",
                    })
                elif not fp.read_text(encoding="utf-8", errors="ignore").strip():
                    checks["fetch_files_ok"] = False
                    violations.append({
                        "type": "empty_required_fetch_artifact",
                        "path": f"fetch/{rel}",
                        "reason": f"required fetch artifact is empty: {rel}",
                    })
            fman = fdir_resolved / "FETCH_MANIFEST.json"
            if fman.is_file() and not fman.is_symlink():
                try:
                    fdoc = json.loads(fman.read_text(encoding="utf-8"))
                    sources = fdoc.get("sources") if isinstance(fdoc, dict) else None
                    if fdoc.get("ok") is False:
                        checks["fetch_files_ok"] = False
                        violations.append({
                            "type": "fetch_source_failed",
                            "path": "fetch/FETCH_MANIFEST.json",
                            "reason": "FETCH_MANIFEST.json reports ok=false (critical Kaggle source failed)",
                        })
                    elif isinstance(sources, dict):
                        for key in ("leaderboard", "topics"):
                            st = (sources.get(key) or {}).get("status")
                            if st == "failed":
                                checks["fetch_files_ok"] = False
                                violations.append({
                                    "type": "fetch_source_failed",
                                    "path": "fetch/FETCH_MANIFEST.json",
                                    "reason": f"FETCH_MANIFEST.json reports critical source {key!r} status='failed'",
                                })
                except (OSError, ValueError, TypeError) as exc:
                    checks["fetch_files_ok"] = False
                    violations.append({
                        "type": "invalid_fetch_manifest",
                        "path": "fetch/FETCH_MANIFEST.json",
                        "reason": f"invalid FETCH_MANIFEST.json: {exc}",
                    })

    # 3. Content scans across prep_out (streamed secrets/lockbox/submission + clause-level Rule 0)
    scanned_count = 0
    for fp in _iter_scannable_files(pdir, include_all_files=True):
        rel_label = f"prep_out/{fp.relative_to(pdir).as_posix()}"
        if _is_forbidden_cred_file(fp):
            checks["zero_secrets"] = False
            violations.append({
                "type": "forbidden_credential_file",
                "path": rel_label,
                "reason": f"forbidden credential file in prep_out: {rel_label}",
            })
            continue
        scanned_count += 1
        sec = _scan_secrets_lines(rel_label, _iter_file_lines_stream(fp))
        lkb, sub = _scan_file_lockbox_and_sub(rel_label, fp)
        coa = _scan_rule0_coaching(rel_label, fp.read_text(encoding="utf-8", errors="replace").splitlines()) if fp.suffix.lower() in {".md", ".txt"} else []
        if sec:
            checks["zero_secrets"] = False
            violations.extend(sec)
        if lkb:
            checks["zero_lockbox_contamination"] = False
            violations.extend(lkb)
        if sub:
            checks["zero_submission_writes"] = False
            violations.extend(sub)
        if coa:
            checks["rule0_no_strategy_coaching"] = False
            violations.extend(coa)

    if fdir_resolved is not None:
        for fp in _iter_scannable_files(fdir_resolved, include_all_files=True):
            rel_posix = fp.relative_to(fdir_resolved).as_posix()
            rel_label = f"fetch/{rel_posix}"
            if _is_forbidden_cred_file(fp):
                checks["zero_secrets"] = False
                violations.append({
                    "type": "forbidden_credential_file",
                    "path": rel_label,
                    "reason": f"forbidden credential file in fetch_dir: {rel_label}",
                })
                continue
            scanned_count += 1
            sec = _scan_secrets_lines(rel_label, _iter_file_lines_stream(fp))
            if sec:
                checks["zero_secrets"] = False
                violations.extend(sec)
            if not rel_posix.startswith(("public_intel/topics/", "public_intel/notebooks/", "public_intel/DISCUSS.jsonl")):
                lkb, sub = _scan_file_lockbox_and_sub(rel_label, fp)
                if lkb:
                    checks["zero_lockbox_contamination"] = False
                    violations.extend(lkb)
                if sub:
                    checks["zero_submission_writes"] = False
                    violations.extend(sub)

    if any(v["type"] == "kaggle_submission_or_write_record" for v in violations):
        checks["zero_submission_writes"] = False

    return {
        "ok": len(violations) == 0,
        "prep_dir": str(pdir),
        "fetch_dir": str(fdir_resolved) if fdir_resolved is not None else (str(fetch_dir) if fetch_dir is not None else None),
        "checks": checks,
        "scanned_files_count": scanned_count,
        "violations": violations,
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Fail-closed safety & Rule 0 guard for prep-agent outputs.")
    ap.add_argument("--prep-dir", required=True, type=Path, help="Path to prep_out directory")
    ap.add_argument("--fetch-dir", type=Path, default=None, help="Optional path to fetched Kaggle intel directory")
    ap.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON report (default format)")
    args = ap.parse_args(argv)
    report = audit_prep_outputs(args.prep_dir, fetch_dir=args.fetch_dir)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
