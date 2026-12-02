"""Self-hosted native U runner for RSI Competition Profile.

Automates the two-speed post-round self-evolution loop natively inside `rsi-system-agent`
(using the system's own `ModelBudget` gateway, `director_native.run_native_turn` Linux sandbox,
`u_sys.build_wave_pack`, `u_sys.prepare_worktree`, and immutable L3 `tcb_gate.verify_worktree`):

1. Track B (Competition-Specific M = `<slug>_TREE.md`):
   - Automatically updated at round closeout by a native read-only Tree Compiler turn.
   - Mechanically verified (UTF-8 cap, required sections, grounded Kaggle refs & SHA256 hashes)
     with versioned history archive + atomic replacement.
2. Track A/C (Generic Framework Code Bugfixes + Global P/M):
   - Audited inside an isolated Git worktree (`usys/<proposal_id>` branch, never `main`).
   - `NO_PR_NEEDED` is the explicit preferred default when no real bug or cross-competition
     meta-law exists (temporary worktree cleanly removed, zero noise).
   - When real generic changes exist, commits ONLY on the isolated PR branch, verifies via
     immutable L3 `tcb_gate.verify_worktree()`, checks global P/M byte caps & zero-leakage,
     and writes a human-ready `PR_REVIEW.md` bundle with one-line `promote --apply` command.
3. Multi-Arm Closeout Hook (`post_round_hook`):
   - Idempotent `flock`-guarded trigger for single- or multi-arm (e.g. Astra + Fable) rounds:
     waits until all sibling arms reach terminal `RESULT.json`, then runs `run_u_cycle` once.
"""
from __future__ import annotations

from datetime import datetime, timezone
import difflib
import fcntl
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import time
from typing import Any, Callable
import uuid

_KA_DIR = Path(__file__).resolve().parents[1]
if str(_KA_DIR) not in sys.path:
    sys.path.insert(0, str(_KA_DIR))

import tcb_gate  # noqa: E402

DEFAULT_TREE_MAX_BYTES = 8192
DEFAULT_GLOBAL_M_MAX_BYTES = 14800
DEFAULT_GLOBAL_P_MAX_BYTES = 3072
DEFAULT_CODEX_BIN = Path("/home/zengzhitao/.local/bin/codex")
DEFAULT_CLAUDE_BIN = Path("/usr/local/node-v20.20.2/lib/node_modules/@anthropic-ai/claude-code/bin/claude.exe")
DEFAULT_HOST_SOURCE = Path("/mnt/disk1/zengzhitao/rsi-lab/rsi-research-host")
DEFAULT_HOST_PYTHON = Path("/mnt/disk1/zengzhitao/rsi-lab/rsi-research-host/.venv/bin/python")
DEFAULT_AGENT_PYTHON = Path("/mnt/disk1/zengzhitao/rsi-lab/rsi-system-agent/.venv/bin/python")
DEFAULT_GLOBAL_M_PATH = Path("/mnt/disk1/zengzhitao/rsi-lab/memory/competition/INDEX.md")
DEFAULT_HISTORY_SCAN_ROOTS = (Path("/mnt/disk3/zengzhitao"),)

_SKIP_SCAN_DIR_NAMES = frozenset({
    "data", "hf", "gpu-runtime", "workspaces", "candidates", "evaluations",
    "evidence", "native", "probe", "prior-art", "staged-p", "zoo-out", "repo",
    "__pycache__", ".git", ".venv", "venv", "node_modules", "rsi-shared-hf-cache",
    "rsi-gpu-pool", "cache", "out",
})

_TERMINAL_RUN_STATUSES = frozenset({"completed", "stopped", "budget_exhausted", "failed"})
_SANDBOX_SCRATCH_NAMES = frozenset({
    "USYS_PROPOSAL_BRIEF.md",
    "U_GENERIC_RETURN.json",
    "PROPOSED_GLOBAL_M_INDEX.md",
    "control",
    "artifacts",
    ".agent-home",
    "__pycache__",
})


def _safe_read_json(path: Path) -> Any:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except Exception:
        return None


def _resolve_run_dir(root: Path) -> Path:
    root = Path(root).resolve()
    if (root / "STATE.json").is_file() or (root / "CONFIG.json").is_file():
        return root
    if (root / "run").is_dir():
        return root / "run"
    return root


def _extract_env_file_value(path: Path, keys: tuple[str, ...]) -> str:
    if not path.is_file():
        return ""
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        for k in keys:
            m = re.match(rf"^\s*(?:export\s+)?{re.escape(k)}\s*=\s*(.+)$", line)
            if m:
                try:
                    parts = shlex.split(m.group(1), comments=True)
                    if parts:
                        return parts[0].strip()
                except ValueError:
                    return m.group(1).strip().strip("'\"")
    return ""


def _resolve_gateway_api_keys(executor: str) -> tuple[str, str]:
    primary = os.environ.get("KAGGLE_AUTO_API_KEY", "").strip()
    fallback = os.environ.get("KAGGLE_AUTO_FALLBACK_API_KEY", "").strip()
    provider_env = Path("/mnt/disk1/zengzhitao/rsi-lab/dsh-home/kaggle-provider.env")
    phan_key = os.environ.get("KAGGLE_PHANROUTER_API_KEY", "").strip() or _extract_env_file_value(
        provider_env, ("KAGGLE_PHANROUTER_API_KEY", "RSI_MODEL_API_KEY")
    )
    local_key_file = Path.home() / ".config/phanthy-local-api/api-key"
    local_key = local_key_file.read_text(encoding="utf-8").strip() if local_key_file.is_file() else ""
    if executor == "codex":
        if not primary:
            primary = local_key or phan_key
        if not fallback:
            fallback = phan_key or primary
    else:
        if not primary:
            primary = phan_key
        if not fallback:
            fallback = primary
    return primary, fallback


def _default_model_cfg(
    executor: str,
    model_name: str | None = None,
    auth_mode: str | None = None,
) -> dict[str, Any]:
    if executor == "codex" and auth_mode == "chatgpt":
        return {
            "name": model_name or "gpt-6.2-astra",
            "auth_mode": "chatgpt",
            "reasoning_effort": "high",
            "protocol": "responses",
            "max_output_tokens": 32768,
        }
    if executor == "codex":
        return {
            "name": model_name or "gpt-6.2-astra",
            "auth_mode": "gateway",
            "reasoning_effort": "high",
            "base_url": "http://127.0.0.1:8789",
            "fallback_base_url": "https://cloud.phanthy.com/phanrouter",
            "protocol": "responses",
            "max_output_tokens": 32768,
        }
    return {
        "name": model_name or "claude-fable-5-2",
        "base_url": "https://cloud.phanthy.com/phanrouter",
        "protocol": "anthropic-messages",
        "max_output_tokens": 32768,
    }


def _normalize_competition_slug(raw: Any) -> str:
    if not isinstance(raw, str):
        return ""
    return re.sub(r"[^a-z0-9]+", "-", raw.strip().lower()).strip("-")


def _infer_run_competition(run_root: Path) -> str:
    run_dir = _resolve_run_dir(run_root)
    cfg = _safe_read_json(run_dir / "CONFIG.json") or _safe_read_json(run_root / "LAUNCH_CONFIG.json") or {}
    launch_cfg = _safe_read_json(run_root / "LAUNCH_CONFIG.json") or {}
    ledger = _safe_read_json(run_dir / "control" / "MID_LEDGER.json") or {}
    for cand in (
        (cfg.get("mid_submissions") or {}).get("competition"),
        (cfg.get("mcp", {}).get("binding") or {}).get("competition"),
        cfg.get("competition"),
        (cfg.get("task") or {}).get("competition"),
        (launch_cfg.get("mid_submissions") or {}).get("competition"),
        launch_cfg.get("competition"),
        ledger.get("competition"),
    ):
        if isinstance(cand, str) and cand.strip():
            return cand.strip().lower()
    return ""


def _run_started_epoch(run_root: Path) -> float:
    run_dir = _resolve_run_dir(run_root)
    cfg = _safe_read_json(run_dir / "CONFIG.json") or {}
    val = cfg.get("started_epoch")
    if isinstance(val, (int, float)) and val > 0:
        return float(val)
    for p in (run_dir / "STATE.json", run_dir / "CONFIG.json"):
        if p.is_file():
            try:
                return float(p.stat().st_mtime)
            except OSError:
                pass
    return 0.0


def discover_competition_runs(
    competition: str,
    *,
    search_roots: list[Path] | tuple[Path, ...] | None = None,
    exclude_runs: list[Path] | None = None,
    max_depth: int = 3,
    completed_only: bool = True,
) -> list[Path]:
    """Fast bounded scan finding all earlier historical runs belonging to `competition`."""
    comp_norm = str(competition or "").strip().lower()
    comp_slug = _normalize_competition_slug(comp_norm)
    if not comp_norm:
        return []
    excluded = {Path(r).resolve() for r in (exclude_runs or [])}
    excluded_run_dirs = {_resolve_run_dir(r) for r in excluded}
    roots = [Path(r).resolve() for r in (search_roots if search_roots is not None else DEFAULT_HISTORY_SCAN_ROOTS)]

    found: dict[Path, float] = {}

    def _matches(inferred: str) -> bool:
        if not inferred:
            return False
        if inferred == comp_norm:
            return True
        inf_slug = _normalize_competition_slug(inferred)
        return bool(comp_slug and inf_slug and inf_slug == comp_slug)

    def _walk(cur: Path, depth: int, restrict_top_prefix: bool) -> None:
        if depth > max_depth or not cur.is_dir():
            return
        # Check if `cur` itself is a run root (has `run/STATE.json` or direct `STATE.json` + `CONFIG.json`)
        has_sub_run = (cur / "run" / "STATE.json").is_file() and (
            (cur / "run" / "CONFIG.json").is_file() or (cur / "LAUNCH_CONFIG.json").is_file()
        )
        has_direct_run = (cur / "STATE.json").is_file() and (cur / "CONFIG.json").is_file()
        if has_sub_run or has_direct_run:
            rr = cur.resolve()
            rd = _resolve_run_dir(rr)
            if rr not in excluded and rd not in excluded_run_dirs:
                if completed_only and not _is_run_terminal(rr)[0]:
                    return
                inf = _infer_run_competition(rr)
                if _matches(inf):
                    found[rr] = _run_started_epoch(rr)
            return
        try:
            entries = sorted(cur.iterdir())
        except OSError:
            return
        for child in entries:
            if not child.is_dir() or child.is_symlink():
                continue
            name = child.name
            if name in _SKIP_SCAN_DIR_NAMES or name.startswith("."):
                continue
            # At broad parent roots like `/mnt/disk3/zengzhitao`, only descend into `rsi-*` run containers
            if restrict_top_prefix and depth == 0 and not name.startswith("rsi-"):
                continue
            _walk(child, depth + 1, restrict_top_prefix)

    for root in roots:
        if not root.is_dir():
            continue
        restrict = root.name == "zengzhitao"
        _walk(root, 0, restrict)

    return [p for p, _ts in sorted(found.items(), key=lambda kv: (kv[1], str(kv[0])))]


def build_earlier_trajectories_index(
    earlier_runs: list[Path],
    out_dir: Path,
    *,
    max_md_bytes: int = 18000,
) -> dict[str, Any]:
    """Deterministically index all earlier runs of the same competition for Track B Tree Compiler."""
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []

    for rr in earlier_runs:
        rd = _resolve_run_dir(rr)
        cfg = _safe_read_json(rd / "CONFIG.json") or _safe_read_json(rr / "LAUNCH_CONFIG.json") or {}
        st = _safe_read_json(rd / "STATE.json") or {}
        res = _safe_read_json(rd / "RESULT.json") or {}
        sel = cfg.get("selection") or {}
        metric = str(sel.get("metric") or (cfg.get("evaluation") or {}).get("metric") or "score")
        mode = str(sel.get("mode") or (cfg.get("evaluation") or {}).get("mode") or "max")
        t0_lb = (cfg.get("mid_submissions") or {}).get("t0_public_score")
        started_ep = _run_started_epoch(rr)
        started_str = datetime.fromtimestamp(started_ep, timezone.utc).strftime("%Y-%m-%d %H:%M UTC") if started_ep else "unknown"

        # Extract MID LB receipts
        mid_rows: list[dict[str, Any]] = []
        ledger = _safe_read_json(rd / "control" / "MID_LEDGER.json") or {}
        for k, row in (ledger.get("items") or {}).items():
            if not isinstance(row, dict):
                continue
            if row.get("public_score") is not None or row.get("submission_ref"):
                mid_rows.append({
                    "key": k,
                    "phase": row.get("phase"),
                    "ref": str(row.get("submission_ref") or ""),
                    "public_score": row.get("public_score"),
                    "dev_score": row.get("dev_score"),
                })

        # Extract top completed candidates & refuted/failed tasks
        scored_cands: list[tuple[float, dict[str, Any]]] = []
        for rec in (st.get("candidates") or []):
            if not isinstance(rec, dict):
                continue
            ret = rec.get("return")
            if not isinstance(ret, dict):
                continue
            he_raw = ret.get("host_evaluation")
            if isinstance(he_raw, str) and Path(he_raw).is_file():
                he_raw = _safe_read_json(Path(he_raw))
            ev_raw = ret.get("evaluation")
            he = (
                (he_raw.get("results") if isinstance(he_raw, dict) else None)
                or (ev_raw.get("results") if isinstance(ev_raw, dict) else None)
                or {}
            )
            if not isinstance(he, dict):
                he = {}
            val = he.get(metric)
            if val is None:
                for alt in ("oof_mcrmse", "dev_score", "score"):
                    if isinstance(he.get(alt), (int, float)):
                        val = he[alt]
                        break
            if isinstance(val, (int, float)):
                scored_cands.append((
                    float(val),
                    {
                        "id": rec.get("id"),
                        "score": round(float(val), 6),
                        "sha": str(rec.get("candidate_sha256") or "")[:16],
                        "conclusion": str(ret.get("conclusion") or "")[:140],
                    },
                ))
        scored_cands.sort(key=lambda item: item[0], reverse=(mode == "max"))
        top_cands = [item[1] for item in scored_cands[:3]]

        refuted_lines: list[dict[str, str]] = []
        for tid, tent in (st.get("tasks") or {}).items():
            if not isinstance(tent, dict):
                continue
            tst = str(tent.get("status") or "")
            if tst in ("refuted", "failed", "blocked"):
                tret = tent.get("return") or {}
                refuted_lines.append({
                    "task_id": str(tid),
                    "status": tst,
                    "reason": str(tret.get("conclusion") or tret.get("reason") or "")[:140],
                })

        records.append({
            "run_root": str(rr),
            "started_utc": started_str,
            "status": str(res.get("status") or st.get("status") or "unknown"),
            "metric": metric,
            "mode": mode,
            "t0_public_score": t0_lb,
            "mid_receipts": mid_rows,
            "top_candidates": top_cands,
            "refuted_tasks": refuted_lines[:5],
            "num_tasks": len(st.get("tasks") or {}),
            "num_candidates": len(st.get("candidates") or []),
        })

    json_path = out_dir / "EARLIER_TRAJECTORIES_INDEX.json"
    json_path.write_text(json.dumps({"count": len(records), "runs": records}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    header_lines = [
        f"# Earlier Trajectories Index ({len(records)} historical runs, chronological)",
        "",
        "Use this deterministic index to preserve earlier-round lineage, LB receipts, and refuted leaves in `COMPETITION_TREE.md`.",
        "",
    ]
    blocks: list[list[str]] = []
    for r in records:
        head = (
            f"## `{Path(r['run_root']).parent.name}/{Path(r['run_root']).name}` "
            f"({r['started_utc']}, status={r['status']}, T0_LB={r['t0_public_score']}, "
            f"tasks={r['num_tasks']}, cands={r['num_candidates']})"
        )
        block = [head]
        if r["mid_receipts"]:
            mids = "; ".join(
                f"{m['key']} LB={m['public_score']} (ref={m['ref']}, dev={m['dev_score']})"
                for m in r["mid_receipts"][:6]
            )
            block.append(f"- **MID LB**: {mids}")
        if r["top_candidates"]:
            tops = "; ".join(f"{c['id']}={c['score']} (sha={c['sha']})" for c in r["top_candidates"])
            block.append(f"- **Top local ({r['metric']}/{r['mode']})**: {tops}")
        if r["refuted_tasks"]:
            refs = "; ".join(f"{t['task_id']}({t['status']}): {t['reason']}" for t in r["refuted_tasks"][:3])
            block.append(f"- **Refuted/Failed**: {refs}")
        blocks.append(block + [""])

    # Keep the newest earlier runs in full detail first, then render chronologically
    kept_rev: list[list[str]] = []
    used_bytes = len(("\n".join(header_lines) + "\n").encode("utf-8")) + 160
    skipped_older = 0
    for block in reversed(blocks):
        b_bytes = len(("\n".join(block) + "\n").encode("utf-8"))
        if used_bytes + b_bytes > max_md_bytes:
            skipped_older += 1
            continue
        kept_rev.append(block)
        used_bytes += b_bytes

    md_lines = list(header_lines)
    if skipped_older:
        md_lines.append(f"- *({skipped_older} oldest earlier run(s) omitted from Markdown cap; full list in `{json_path}`)*")
        md_lines.append("")
    for block in reversed(kept_rev):
        md_lines.extend(block)

    md_path = out_dir / "EARLIER_TRAJECTORIES_INDEX.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return {
        "count": len(records),
        "json_path": str(json_path),
        "md_path": str(md_path),
        "runs": [r["run_root"] for r in records],
    }


# ---------------------------------------------------------------------------
# Deterministic Grounding & Mechanical Validators (Zero LLM)
# ---------------------------------------------------------------------------
def extract_grounding_facts(
    run_roots: list[Path],
    prior_tree_path: Path | None = None,
    extra_evidence_paths: list[Path] | None = None,
) -> dict[str, Any]:
    """Collect real verified submission refs, SHA256 prefixes, candidate IDs, and competition terms."""
    known_refs: set[str] = set()
    known_shas: set[str] = set()
    known_candidates: set[str] = set()
    competitions: set[str] = set()
    target_columns: set[str] = set()

    def _scan_text_for_refs_and_shas(text: str) -> None:
        for m in re.findall(r"\b(?:ref[=:\s#]*)?(\d{8})\b", text, flags=re.IGNORECASE):
            known_refs.add(m)
        for m in re.findall(r"\b([0-9a-f]{16,64})\b", text.lower()):
            known_shas.add(m[:16])

    if prior_tree_path and Path(prior_tree_path).is_file():
        _scan_text_for_refs_and_shas(Path(prior_tree_path).read_text(encoding="utf-8", errors="replace"))

    for extra in (extra_evidence_paths or []):
        ep = Path(extra)
        if ep.is_file():
            _scan_text_for_refs_and_shas(ep.read_text(encoding="utf-8", errors="replace"))

    for root in run_roots:
        run_dir = _resolve_run_dir(root)
        cfg = _safe_read_json(run_dir / "CONFIG.json") or _safe_read_json(Path(root) / "LAUNCH_CONFIG.json") or {}
        comp = (cfg.get("mid_submissions") or {}).get("competition") or (cfg.get("mcp", {}).get("binding") or {}).get("competition")
        if isinstance(comp, str) and comp.strip():
            competitions.add(comp.strip().lower())

        state = _safe_read_json(run_dir / "STATE.json") or {}
        for rec in (state.get("candidates") or []):
            if not isinstance(rec, dict):
                continue
            cid = rec.get("id")
            if isinstance(cid, str) and cid:
                known_candidates.add(cid)
            sha = rec.get("candidate_sha256")
            if isinstance(sha, str) and len(sha) >= 16:
                known_shas.add(sha[:16].lower())
        for tid in (state.get("tasks") or {}).keys():
            known_candidates.add(str(tid))

        for ledger_rel in ("control/MID_LEDGER.json", "live/MID_FEEDBACK.json"):
            lp = run_dir / ledger_rel
            if lp.is_file():
                _scan_text_for_refs_and_shas(lp.read_text(encoding="utf-8", errors="replace"))

        sp_sub = run_dir / "inputs" / "startpoint" / "submission.csv"
        if sp_sub.is_file():
            try:
                header = sp_sub.read_text(encoding="utf-8", errors="replace").splitlines()[0]
                for col in [c.strip() for c in header.split(",")]:
                    if col and col.lower() not in ("id", "sample_id", "row_id", "target", "y", "pred", "prediction"):
                        if len(col) >= 4:
                            target_columns.add(col.lower())
            except Exception:
                pass

    return {
        "competitions": sorted(competitions),
        "target_columns": sorted(target_columns),
        "known_refs": sorted(known_refs),
        "known_shas": sorted(known_shas),
        "known_candidates": sorted(known_candidates),
    }


def validate_competition_tree(
    tree_text: str,
    grounding: dict[str, Any],
    *,
    max_bytes: int = DEFAULT_TREE_MAX_BYTES,
) -> dict[str, Any]:
    """Zero-LLM mechanical verification gate for auto-updated competition `<slug>_TREE.md`."""
    errors: list[str] = []
    warnings: list[str] = []
    encoded = tree_text.encode("utf-8")
    byte_len = len(encoded)
    if byte_len == 0:
        errors.append("Tree markdown is empty")
    if byte_len > max_bytes:
        errors.append(f"Tree exceeds UTF-8 byte ceiling: {byte_len} > {max_bytes}")

    low = tree_text.lower()
    # Structural section check (supports English or Chinese headers)
    if not any(tok in low for tok in ("parent", "dag", "lineage", "父本", "谱系")):
        errors.append("Missing Parent->Child DAG / lineage section")
    if not any(tok in low for tok in ("refut", "closed", "reopen", "闭叶", "证伪", "重开")):
        errors.append("Missing Scoped Refutations / Closed Leaves section")
    if not any(tok in low for tok in ("residual", "champion", "standing", "残差", "冠军")):
        errors.append("Missing Champion Residual Map / Standing section")
    if not any(tok in low for tok in ("frontier", "unexplored", "next", "前沿", "未探索")):
        errors.append("Missing Unexplored Frontiers section")

    # Grounded Kaggle submission ref check (explicit `ref 12345678`, `ref=12345678`, or `|12345678|` table cell)
    known_refs = set(grounding.get("known_refs") or [])
    if known_refs:
        cited_refs = set(re.findall(r"(?:ref[=:\s#]+|\|\s*)(\d{8})(?:\b|\s*\|)", tree_text, flags=re.IGNORECASE))
        ungrounded_refs = sorted(cited_refs - known_refs)
        if ungrounded_refs:
            errors.append(f"Ungrounded Kaggle submission refs not present in run receipts/prior tree: {ungrounded_refs[:8]}")

    # Grounded 16-hex SHA256 check (only when labeled sha/sha256/hash or backticked 16-hex token)
    known_shas = set(grounding.get("known_shas") or [])
    if known_shas:
        cited_shas = set()
        for m in re.findall(r"(?:sha256[:\s=]*|`)([0-9a-f]{16})(?:`|\b)", low):
            # Ignore pure-digit strings
            if re.search(r"[a-f]", m):
                cited_shas.add(m)
        ungrounded_shas = sorted(cited_shas - known_shas)
        if ungrounded_shas:
            warnings.append(f"SHA256 prefixes not in automatic receipt index (check if newly hashed): {ungrounded_shas[:6]}")

    return {
        "passed": len(errors) == 0,
        "bytes": byte_len,
        "max_bytes": max_bytes,
        "errors": errors,
        "warnings": warnings,
    }


def validate_global_pm_update(
    text: str,
    *,
    kind: str,
    max_bytes: int,
    forbidden_terms: list[str] | None = None,
) -> dict[str, Any]:
    """Deterministic byte-cap and zero-single-competition-leakage check for Global M / Global P."""
    errors: list[str] = []
    byte_len = len(text.encode("utf-8"))
    if byte_len == 0:
        errors.append(f"Global {kind} content is empty")
    if kind == "P":
        if byte_len >= max_bytes:
            errors.append(f"Global P must be strictly < {max_bytes} B, got {byte_len} B")
    else:
        if byte_len > max_bytes:
            errors.append(f"Global M must be <= {max_bytes} B, got {byte_len} B")

    low = text.lower()
    leaks = []
    for term in sorted(set(t.lower() for t in (forbidden_terms or []) if t and len(t) >= 4)):
        if re.search(rf"(?<![a-z0-9_]){re.escape(term)}(?![a-z0-9_])", low):
            leaks.append(term)
    if leaks:
        errors.append(f"Single-competition leakage detected in Global {kind}: {leaks[:10]}")

    return {
        "passed": len(errors) == 0,
        "kind": kind,
        "bytes": byte_len,
        "max_bytes": max_bytes,
        "leaks": leaks,
        "errors": errors,
    }


def apply_validated_tree(
    tree_path: Path,
    new_text: str,
    out_dir: Path,
    validation: dict[str, Any],
) -> dict[str, Any]:
    """Archive previous `<slug>_TREE.md` and atomically publish the mechanically verified update."""
    tree_path = Path(tree_path).resolve()
    out_dir = Path(out_dir).resolve()
    if not validation.get("passed"):
        raise ValueError(f"Refusing to apply unvalidated competition tree: {validation.get('errors')}")

    prior_text = tree_path.read_text(encoding="utf-8") if tree_path.is_file() else ""
    archived_path: str | None = None
    changed = prior_text != new_text

    tree_path.parent.mkdir(parents=True, exist_ok=True)
    if changed and tree_path.is_file():
        hist_dir = tree_path.parent / "history"
        hist_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        arc = hist_dir / f"{tree_path.stem}.{ts}{tree_path.suffix}"
        shutil.copy2(tree_path, arc)
        archived_path = str(arc)

    if changed or not tree_path.is_file():
        tmp = tree_path.with_suffix(tree_path.suffix + ".tmp")
        tmp.write_text(new_text, encoding="utf-8")
        os.replace(tmp, tree_path)

    diff_lines = list(difflib.unified_diff(
        prior_text.splitlines(keepends=True),
        new_text.splitlines(keepends=True),
        fromfile=f"a/{tree_path.name}",
        tofile=f"b/{tree_path.name}",
        n=2,
    ))
    diff_path = out_dir / "TREE_DIFF.patch"
    diff_path.write_text("".join(diff_lines), encoding="utf-8")

    receipt = {
        "applied": True,
        "changed": changed,
        "tree_path": str(tree_path),
        "archived_prior_path": archived_path,
        "diff_path": str(diff_path),
        "bytes": validation["bytes"],
        "max_bytes": validation["max_bytes"],
        "validation": validation,
        "updated_utc": datetime.now(timezone.utc).isoformat(),
    }
    (out_dir / "TREE_UPDATE_RECEIPT.json").write_text(
        json.dumps(receipt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return receipt


# ---------------------------------------------------------------------------
# Structured Schemas & Prompts for Native U Agents
# ---------------------------------------------------------------------------
def _tree_compiler_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "status": {"type": "string", "enum": ["updated", "unchanged", "blocked"]},
            "tree_file": {"type": "string"},
            "summary": {"type": "string"},
            "new_nodes_added": {"type": "array", "items": {"type": "string"}},
            "refuted_leaves_updated": {"type": "array", "items": {"type": "string"}},
            "frontiers_updated": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["status", "tree_file", "summary", "new_nodes_added", "refuted_leaves_updated", "frontiers_updated"],
        "additionalProperties": False,
    }


def _generic_auditor_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "pr_needed": {"type": "boolean"},
            "scope": {"type": "string", "enum": ["none", "agent_l1", "host_ops_l2"]},
            "title": {"type": "string"},
            "summary": {"type": "string"},
            "findings_addressed": {"type": "array", "items": {"type": "string"}},
            "changed_files": {"type": "array", "items": {"type": "string"}},
            "global_m_proposed": {"type": "boolean"},
            "global_p_changed": {"type": "boolean"},
            "test_commands_run": {"type": "array", "items": {"type": "string"}},
            "rationale": {"type": "string"},
        },
        "required": [
            "pr_needed", "scope", "title", "summary", "findings_addressed",
            "changed_files", "global_m_proposed", "global_p_changed",
            "test_commands_run", "rationale",
        ],
        "additionalProperties": False,
    }


def _build_tree_prompt(
    *,
    wave_pack_dir: Path,
    run_roots: list[Path],
    prior_tree_path: Path | None,
    tree_max_bytes: int,
    earlier_index_md: Path | None = None,
    repair_feedback: list[str] | None = None,
) -> str:
    lines = [
        "# Native Self-Hosted Competition Trajectory Tree Compiler (Track B)",
        "",
        "You are an independent native RSI U-Agent updating the competition-specific memory tree.",
        f"Write the updated Markdown file to `COMPETITION_TREE.md` inside your current workspace (strictly `<= {tree_max_bytes}` UTF-8 bytes).",
        "",
        "## Inputs (Read-Only)",
        f"- Step-1 deterministic wave pack: `{wave_pack_dir}` (`WAVE_BRIEF.md`, `DIAGNOSIS.json`, `CV_LB_CALIBRATION.json`, `ACCOUNT_SYNC_TODO.json`)",
        f"- Current-round run directories to inspect: {', '.join(f'`{r}`' for r in run_roots)}",
        f"- Earlier-rounds deterministic index of the SAME competition (include verified earlier-round milestones & closed leaves!): `{earlier_index_md}`" if (earlier_index_md and earlier_index_md.is_file()) else "- Earlier-rounds index: none discovered",
        f"- Prior tree (incrementally extend & preserve verified lineage): `{prior_tree_path}`" if (prior_tree_path and prior_tree_path.is_file()) else "- Prior tree: none (initialize cleanly across earlier + current runs)",
        "",
        "## Required Sections & Invariants",
        "1. **Verified Parent->Child DAG**: Exact direct-parent deltas (OOF, shifted slice, stress, real Public LB & 8-digit Kaggle ref). NEVER fabricate any ref, score, or SHA256; copy only values verified from `STATE.json`, `MID_LEDGER.json`, `evaluations/`, or prior tree.",
        "2. **Scoped Refuted / Closed Leaves**: Bind every negative finding to exact parent, mechanism, failure evidence, and concrete reopen condition.",
        "3. **Champion Residual Map & Standing**: Per-target/per-slice error breakdown & artifact paths/hashes of the current verified champion.",
        "4. **Unexplored Frontiers**: Ranked concrete zero-tested next-round hypotheses.",
        "",
        f"Hard cap: `len(open('COMPETITION_TREE.md','rb').read()) <= {tree_max_bytes}` bytes. Verify byte count before returning JSON.",
    ]
    if repair_feedback:
        lines.extend([
            "",
            "## Mechanical Validator Feedback (Fix ALL items before returning)",
            *[f"- {err}" for err in repair_feedback],
        ])
    return "\n".join(lines) + "\n"


def _build_generic_auditor_prompt(
    *,
    wave_pack_dir: Path,
    run_roots: list[Path],
    worktree_dir: Path,
    scope: str,
    global_m_path: Path | None,
    competition_terms: list[str],
) -> str:
    lines = [
        "# Native Self-Hosted Generic RSI U-Auditor (Track A Code + Track C Global P/M -> Human PR)",
        "",
        "You are an independent native RSI U-Agent running inside an isolated Git worktree (`usys/` branch, NEVER `main`).",
        "Follow HERO Anti-OverDefense strictly: **`pr_needed: false` (zero changes) is the preferred default** unless this round exposed a genuine reproducible engineering bug or a domain-general cross-competition P/M law.",
        "",
        "## Inputs (Read-Only)",
        f"- Step-1 deterministic wave pack: `{wave_pack_dir}` (`WAVE_BRIEF.md`, `DIAGNOSIS.json`, `CV_LB_CALIBRATION.json`)",
        f"- Run directories: {', '.join(f'`{r}`' for r in run_roots)}",
        f"- Current Global M (read-only): `{global_m_path}`" if (global_m_path and global_m_path.is_file()) else "- Current Global M: none",
        "",
        "## Hard Boundaries (Enforced by Immutable L3 `tcb_gate.py`)",
        f"- Working isolated Git worktree: `{worktree_dir}` (`scope={scope}`)",
        "- Read `USYS_PROPOSAL_BRIEF.md` in your workspace for exact L1/L2/L3 mutable file lists.",
        "- NEVER modify L3 TCB files (`tcb_gate.py`, `director_budget.py`, `score_dev.py`, `delivery_validate.py`, `policy.py`, `namespace.py`, registries, `.env`).",
        "- NEVER edit `main`, NEVER run `git push`, NEVER add speculative flags/frameworks for non-occurring issues.",
        "- Any code fix MUST include a minimal regression unit test under `tests/` and pass unit tests before returning.",
        "- For **Global P** (`skills/rsi-agent-competition-u3/SKILL.md`): keep strictly `< 3072` UTF-8 bytes and 100% domain-general.",
        "- For **Global M**: NEVER overwrite live `memory/competition/INDEX.md`; if a genuinely cross-competition ACE refinement is warranted, write the proposed file to `PROPOSED_GLOBAL_M_INDEX.md` in the worktree (`<= 14800` UTF-8 bytes) and set `global_m_proposed: true`.",
        f"- **Zero single-competition leakage** in Global P/M: forbidden domain tokens include `{', '.join(competition_terms[:16])}`.",
        "",
        "If no real generic bug or cross-competition meta-law warrants a PR, leave all tracked files untouched and return `pr_needed: false`.",
    ]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Native Turn Dispatcher (Host Sandbox + ModelBudget Gateway)
# ---------------------------------------------------------------------------
_RUN_ROOT_RO_EVIDENCE_NAMES = frozenset({
    "run",
    "prior-art",
    "run-meta",
    "gpu-evidence",
    "docs",
    "LAUNCH_CONFIG.json",
    "LAUNCH_PLAN.json",
    "director.stderr.log",
})

_PRIVATE_RO_SUBSTRINGS = (
    "private-truth",
    "private_truth",
    "host-private",
    "host_private",
    "private-holdout",
    "private_holdout",
    "secret",
)
_PRIVATE_RO_EXACT_NAMES = frozenset({"private", "secrets", "credentials"})


def _is_private_path_component(name: str) -> bool:
    low = str(name or "").strip().lower()
    if not low:
        return False
    if low in _PRIVATE_RO_EXACT_NAMES:
        return True
    return any(tok in low for tok in _PRIVATE_RO_SUBSTRINGS)


def _is_private_path(p: Path) -> bool:
    return any(_is_private_path_component(part) for part in p.parts)


def _collect_forbidden_ro_roots(root: Path) -> list[Path]:
    """Collect declared `forbidden_symlink_roots` and private-truth children under a run root."""
    out: list[Path] = []
    seen: set[Path] = set()

    def _add(raw: str | Path) -> None:
        try:
            rp = Path(raw).resolve()
        except OSError:
            return
        if rp not in seen:
            seen.add(rp)
            out.append(rp)

    if root.is_dir():
        for cfg_p in (root / "LAUNCH_CONFIG.json", root / "run" / "CONFIG.json", root / "CONFIG.json"):
            doc = _safe_read_json(cfg_p)
            if not isinstance(doc, dict):
                continue
            for container in (doc, doc.get("task"), doc.get("native"), doc.get("sandbox")):
                if not isinstance(container, dict):
                    continue
                roots_val = container.get("forbidden_symlink_roots")
                if isinstance(roots_val, list):
                    for item in roots_val:
                        if isinstance(item, str) and item.strip():
                            _add(item.strip())
        try:
            for child in sorted(root.iterdir()):
                if _is_private_path_component(child.name):
                    _add(child)
        except OSError:
            pass
    return out


def _is_run_container_dir(p: Path) -> bool:
    """Return True if `p` is a run container root (which may hold private truth or scratch siblings)."""
    if not p.is_dir():
        return False
    if (p / "LAUNCH_CONFIG.json").is_file():
        return True
    if (p / "run").is_dir() and (
        (p / "run" / "STATE.json").is_file()
        or (p / "run" / "CONFIG.json").is_file()
        or (p / "run" / "RESULT.json").is_file()
        or (p / "run" / "events.jsonl").is_file()
    ):
        return True
    try:
        for child in p.iterdir():
            if _is_private_path_component(child.name):
                return True
    except OSError:
        pass
    return False


def _conflicts_with_forbidden(cand: Path, forbidden: list[Path]) -> bool:
    if _is_private_path(cand):
        return True
    for fb in forbidden:
        if cand == fb or cand.is_relative_to(fb) or fb.is_relative_to(cand):
            return True
    return False


def _expand_non_ancestor_ro_paths(
    raw_ro: str | Path,
    workspace: Path,
    *,
    forbidden_roots: list[Path] | None = None,
) -> list[str]:
    """Return safe read-only mount path(s) for `raw_ro` without exposing private truth or workspace ancestors.

    Always expands run containers (current, historical, or cross-wave) into allowlisted safe evidence
    children (`run/`, `prior-art/`, `run-meta/`, `gpu-evidence/`, `*-docs/`, `LAUNCH_CONFIG.json`, etc.)
    while strictly excluding `host-private-truth`, `*private*`, `*secret*`, `post-round-u`, any declared
    `forbidden_symlink_roots`, and any ancestor of `workspace` or of a forbidden root.
    """
    ro_p = Path(raw_ro).resolve()
    ws_p = Path(workspace).resolve()
    if ws_p == ro_p or not ro_p.exists():
        return []
    forbidden = list(forbidden_roots or [])
    for fb in _collect_forbidden_ro_roots(ro_p):
        if fb not in forbidden:
            forbidden.append(fb)
    if _is_private_path(ro_p) or any(ro_p == fb or ro_p.is_relative_to(fb) for fb in forbidden):
        return []

    contains_forbidden = any(fb.is_relative_to(ro_p) for fb in forbidden)
    must_expand = ws_p.is_relative_to(ro_p) or _is_run_container_dir(ro_p) or contains_forbidden
    if not must_expand:
        return [str(ro_p)]
    expanded: list[str] = []
    if not ro_p.is_dir():
        return expanded
    try:
        children = sorted(ro_p.iterdir())
    except OSError:
        return expanded
    for child in children:
        cname = child.name
        if _is_private_path_component(cname):
            continue
        if not (cname in _RUN_ROOT_RO_EVIDENCE_NAMES or cname.endswith("-docs")):
            continue
        try:
            child_res = child.resolve()
        except OSError:
            continue
        if ws_p == child_res or ws_p.is_relative_to(child_res):
            continue
        if _conflicts_with_forbidden(child_res, forbidden):
            continue
        expanded.append(str(child_res))
    return expanded


def _invoke_native_u_turn(
    *,
    owner: str,
    workspace: Path,
    evidence: Path,
    prompt: str,
    schema: dict[str, Any],
    output_path: Path,
    readonly_paths: list[str],
    tools_str: str,
    model_cfg: dict[str, Any],
    executor: str,
    host_source: Path,
    host_python: Path,
    gateway_port: int,
    deadline_epoch: float,
    max_turns: int = 36,
) -> tuple[int, dict[str, Any] | None]:
    import director_native  # noqa: E402

    workspace = Path(workspace).resolve()
    evidence = Path(evidence).resolve()
    workspace.mkdir(parents=True, exist_ok=True)
    evidence.mkdir(parents=True, exist_ok=True)

    native_cfg: dict[str, Any] = {
        "executor": executor,
        "host_source": str(host_source),
        "host_python": str(host_python),
        "python": str(DEFAULT_AGENT_PYTHON if DEFAULT_AGENT_PYTHON.is_file() else sys.executable),
        "python_bin": str((DEFAULT_AGENT_PYTHON if DEFAULT_AGENT_PYTHON.is_file() else Path(sys.executable)).parent),
        "threads": 4,
        "memory_gib": 16,
        "cpu_slot": 0,
        "public_hosts": [],
        "readonly_paths": [],
    }
    if executor == "codex":
        native_cfg["codex"] = str(DEFAULT_CODEX_BIN)
        if model_cfg.get("auth_mode") == "chatgpt":
            codex_auth = Path.home() / ".codex/auth.json"
            if codex_auth.is_file():
                native_cfg["codex_auth_file"] = str(codex_auth)
    else:
        native_cfg["claude"] = str(DEFAULT_CLAUDE_BIN)

    extra_py_ro: list[str] = []
    py_exe = Path(native_cfg["python"])
    if py_exe.parent.parent.is_dir():
        extra_py_ro.append(str(py_exe.parent.parent))
    if py_exe.resolve().parent.parent.is_dir():
        extra_py_ro.append(str(py_exe.resolve().parent.parent))
    uv_py_root = Path.home() / ".local/share/uv/python"
    if uv_py_root.is_dir():
        extra_py_ro.append(str(uv_py_root))
    forbidden_all: list[Path] = []
    for raw_ro in readonly_paths:
        for fb in _collect_forbidden_ro_roots(Path(raw_ro).resolve()):
            if fb not in forbidden_all:
                forbidden_all.append(fb)
    readonly_all: list[str] = []
    seen_ro: set[str] = set()
    for raw_ro in [*readonly_paths, *extra_py_ro]:
        for expanded_ro in _expand_non_ancestor_ro_paths(raw_ro, workspace, forbidden_roots=forbidden_all):
            if expanded_ro not in seen_ro:
                seen_ro.add(expanded_ro)
                readonly_all.append(expanded_ro)

    cli: dict[str, Any] = {
        "model": model_cfg["name"],
        "tools": tools_str,
        "allowed_tools": tools_str,
        "disallowed_tools": "Agent,Task,TeamCreate,TeamDelete,SendMessage",
        "max_turns": max_turns,
        "max_output_tokens": int(model_cfg.get("max_output_tokens", 32768)),
        "json_schema": schema,
        "output_path": str(output_path),
    }
    if model_cfg.get("auth_mode"):
        cli["auth_mode"] = model_cfg["auth_mode"]
    if model_cfg.get("reasoning_effort"):
        cli["reasoning_effort"] = model_cfg["reasoning_effort"]

    request = {
        "schema_version": 1,
        "workspace": str(workspace),
        "evidence": str(evidence),
        "prompt": prompt,
        "session": str(uuid.uuid4()),
        "resume": False,
        "deadline_epoch": deadline_epoch,
        "native": native_cfg,
        "cli": cli,
        "readonly": readonly_all,
        "model_gateway": {"port": gateway_port, "owner": owner},
        "mcp": {},
        "services": [],
    }
    rc = director_native.run_native_turn(host_source, request, evidence, host_python=host_python)
    parsed = _safe_read_json(output_path) if output_path.is_file() else None
    return rc, parsed if isinstance(parsed, dict) else None


def _clean_sandbox_scratch(worktree_dir: Path) -> None:
    """Remove Host sandbox artifacts from an isolated Git worktree before committing PR changes."""
    for name in _SANDBOX_SCRATCH_NAMES:
        p = worktree_dir / name
        if p.is_dir() and not p.is_symlink():
            shutil.rmtree(p, ignore_errors=True)
        elif p.exists() or p.is_symlink():
            try:
                p.unlink()
            except OSError:
                pass


def _git_dirty_entries(worktree_dir: Path) -> list[str]:
    out = subprocess.check_output(["git", "-C", str(worktree_dir), "status", "--porcelain"], text=True)
    res: list[str] = []
    for ln in out.splitlines():
        if not ln.strip():
            continue
        rel = ln[3:].strip()
        if " -> " in rel:
            rel = rel.split(" -> ", 1)[1].strip()
        top = rel.split("/", 1)[0]
        if top in _SANDBOX_SCRATCH_NAMES or rel in _SANDBOX_SCRATCH_NAMES:
            continue
        res.append(rel)
    return res


def _remove_unused_worktree(repo_root: Path, worktree_dir: Path, branch: str) -> None:
    subprocess.run(["git", "-C", str(repo_root), "worktree", "remove", "--force", str(worktree_dir)], capture_output=True, check=False)
    subprocess.run(["git", "-C", str(repo_root), "branch", "-D", branch], capture_output=True, check=False)
    if worktree_dir.exists():
        shutil.rmtree(worktree_dir, ignore_errors=True)


def _render_pr_review_md(
    *,
    proposal_id: str,
    branch: str,
    base_commit: str,
    head_commit: str | None,
    worktree_dir: Path,
    scope: str,
    auditor_return: dict[str, Any],
    verify_report: dict[str, Any] | None,
    patch_path: Path | None,
    diff_stat: str,
    global_p_check: dict[str, Any] | None,
    global_m_check: dict[str, Any] | None,
    global_m_candidate_path: Path | None,
    global_m_diff_path: Path | None,
    global_m_live_path: Path | None,
    tcb_gate_script: Path,
) -> str:
    has_material = bool(head_commit) or bool(global_m_candidate_path and global_m_candidate_path.is_file())
    all_ok = has_material
    if head_commit and not (verify_report and verify_report.get("all_gates_passed")):
        all_ok = False
    if global_p_check and not global_p_check.get("passed"):
        all_ok = False
    if global_m_check and not global_m_check.get("passed"):
        all_ok = False
    if not has_material:
        verdict = "NO_MATERIAL_PROPOSAL"
    else:
        verdict = "READY_FOR_HUMAN_REVIEW" if all_ok else "GATES_FAILED_DO_NOT_MERGE"

    lines = [
        f"# U Generic PR Review Packet — `{proposal_id}`",
        "",
        f"- **Verdict**: `{verdict}`",
        f"- **Branch**: `{branch}` (`base={base_commit[:10]}` -> `head={(head_commit or 'uncommitted')[:10]}`)",
        f"- **Isolated Worktree**: `{worktree_dir}` (main repo untouched; never pushed)",
        f"- **Scope**: `{scope}`",
        f"- **Title**: {auditor_return.get('title') or proposal_id}",
        "",
        "## Root Cause & Summary",
        auditor_return.get("summary") or "(no summary)",
        "",
        f"- **Findings Addressed**: {', '.join(auditor_return.get('findings_addressed') or []) or 'none'}",
        f"- **Rationale**: {auditor_return.get('rationale') or ''}",
        "",
        "## Objective Gate Verification",
    ]
    if verify_report:
        lines.extend([
            f"- **`tcb_gate.py verify`**: `all_gates_passed={verify_report.get('all_gates_passed')}` (`review_level={verify_report.get('review_level')}`)",
            f"- **Report JSON**: `{verify_report.get('report_json')}`",
            f"- **Gate Review Bundle**: `{verify_report.get('review_bundle_md')}`",
        ])
    elif global_m_candidate_path and global_m_candidate_path.is_file():
        lines.append("- **`tcb_gate.py verify`**: skipped (no tracked repo files modified; global M proposal only)")
    else:
        lines.append("- **`tcb_gate.py verify`**: skipped (no tracked repo files modified and no global M proposal produced)")
    if global_p_check:
        lines.append(f"- **Global P (`SKILL.md`) Check**: `passed={global_p_check['passed']}`, `{global_p_check['bytes']}/{global_p_check['max_bytes']} B`, errors={global_p_check['errors']}")
    if global_m_check:
        lines.append(f"- **Global M (`INDEX.md`) Check**: `passed={global_m_check['passed']}`, `{global_m_check['bytes']}/{global_m_check['max_bytes']} B`, errors={global_m_check['errors']}")
        lines.append(f"- **Proposed Global M File**: `{global_m_candidate_path}`")
        lines.append(f"- **Global M Diff**: `{global_m_diff_path}`")

    if diff_stat:
        lines.extend(["", "## Git Diff Stat", "```", diff_stat.strip(), "```"])
    if patch_path and patch_path.is_file():
        lines.append(f"- Full patch: `{patch_path}`")

    lines.extend(["", "## Human Approval Commands (Execute ONLY After Reviewing Diff)"])
    if head_commit and verify_report and verify_report.get("all_gates_passed"):
        lines.extend([
            "```bash",
            f"# 1. Inspect full diff",
            f"git -C {worktree_dir} show --stat HEAD",
            f"# 2. Promote via frozen L3 tcb_gate (dry-run first, then add --apply)",
            f"python3 {tcb_gate_script} promote \\",
            f"  --worktree {worktree_dir} \\",
            f"  --report {verify_report.get('report_json')} \\",
            f"  --release-id {proposal_id} \\",
            f"  --registry /mnt/disk1/zengzhitao/rsi-lab/local-notes/director-multiline-20261112/PAIRED_REPOS.json \\",
            f"  --scope {shlex.quote(auditor_return.get('title') or proposal_id)}",
            "```",
        ])
    if global_m_candidate_path and global_m_live_path and global_m_check and global_m_check.get("passed"):
        lines.extend([
            "```bash",
            f"# Apply approved Global M update (after reviewing {global_m_diff_path})",
            f"cp {shlex.quote(str(global_m_candidate_path))} {shlex.quote(str(global_m_live_path))}",
            "```",
        ])
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Main Self-Hosted Native U Cycle (`u_sys.py run-u`)
# ---------------------------------------------------------------------------
def run_u_cycle(
    *,
    run_roots: list[Path],
    out_dir: Path,
    tree_path: Path | None = None,
    mode: str = "full",
    repo_root: Path | None = None,
    base_ref: str = "HEAD",
    scope: str = "agent_l1",
    global_m_path: Path | None = DEFAULT_GLOBAL_M_PATH,
    sched_files: list[Path] | None = None,
    extra_evidence_paths: list[Path] | None = None,
    include_earlier_runs: bool = True,
    history_roots: list[Path] | None = None,
    competition: str | None = None,
    executor: str = "codex",
    model_name: str | None = None,
    auth_mode: str | None = None,
    host_source: Path = DEFAULT_HOST_SOURCE,
    host_python: Path = DEFAULT_HOST_PYTHON,
    venv_python: Path = DEFAULT_AGENT_PYTHON,
    proposal_id: str | None = None,
    tree_max_bytes: int = DEFAULT_TREE_MAX_BYTES,
    timeout_seconds: int = 1200,
    dry_run_no_apply_tree: bool = False,
    turn_runner: Callable[..., tuple[int, dict[str, Any] | None]] | None = None,
) -> dict[str, Any]:
    """Execute the native self-hosted U cycle:
    - Step 1: Deterministic `u_sys.build_wave_pack` (current round) + optional earlier-round trajectory index (same competition)
    - Track B (`mode in ('tree-only', 'full')` and `tree_path`): native Tree Compiler -> mechanical gate -> auto-update `<slug>_TREE.md`
    - Track A/C (`mode in ('pr-only', 'full')`): native Generic PR Auditor (current round only!) in isolated worktree -> `NO_PR_NEEDED.json` or verified `PR_REVIEW.md`
    """
    import u_sys  # noqa: E402

    if mode not in ("tree-only", "pr-only", "full"):
        raise ValueError(f"Unknown mode {mode!r}; expected 'tree-only', 'pr-only', or 'full'")

    run_roots = [Path(r).resolve() for r in run_roots]
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    repo_root = Path(repo_root).resolve() if repo_root else _KA_DIR.parents[1]
    tag = proposal_id or f"u-auto-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}"
    wave_dir = out_dir / "wave-pack"

    # Step 1: Deterministic Wave-Pack (strictly current round so Generic PR Auditor never flags fixed ancient bugs)
    wave_res = u_sys.build_wave_pack(
        run_roots,
        wave_dir,
        sched_files=[Path(s) for s in (sched_files or [])],
    )

    # Step 1b: Discover earlier historical trajectories of the SAME competition for Track B Tree completeness
    comp_name = (competition or "").strip().lower()
    if not comp_name:
        for rr in run_roots:
            comp_name = _infer_run_competition(rr)
            if comp_name:
                break
    earlier_runs: list[Path] = []
    earlier_index: dict[str, Any] | None = None
    if include_earlier_runs and mode in ("tree-only", "full") and tree_path is not None and comp_name:
        earlier_runs = discover_competition_runs(
            comp_name,
            search_roots=history_roots,
            exclude_runs=run_roots,
        )
        if earlier_runs:
            earlier_index = build_earlier_trajectories_index(earlier_runs, out_dir / "earlier-index")

    grounding = extract_grounding_facts(
        [*earlier_runs, *run_roots],
        prior_tree_path=tree_path,
        extra_evidence_paths=[
            wave_dir / "CV_LB_CALIBRATION.json",
            wave_dir / "DIAGNOSIS.json",
            *([Path(earlier_index["json_path"])] if earlier_index else []),
            *(extra_evidence_paths or []),
        ],
    )
    (out_dir / "GROUNDING_FACTS.json").write_text(
        json.dumps(grounding, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    # Start local ModelBudget gateway for real native runs (records COST.json inside out_dir)
    model_cfg = _default_model_cfg(executor, model_name=model_name, auth_mode=auth_mode)
    budget = None
    gateway_port = 0
    started = time.time()
    deadline_epoch = started + max(120, int(timeout_seconds))
    if turn_runner is None:
        from director_budget import ModelBudget  # noqa: E402

        primary_key, fallback_key = _resolve_gateway_api_keys(executor)
        if auth_mode == "chatgpt":
            primary_key = primary_key or "chatgpt-subscription"
        elif not primary_key:
            raise RuntimeError(f"Missing gateway API key for native U executor={executor}")
        if fallback_key:
            os.environ.setdefault("KAGGLE_AUTO_FALLBACK_API_KEY", fallback_key)
        b_cfg = {
            "backend": "native",
            "started_epoch": started,
            "model": model_cfg,
            "director_model": model_cfg,
            "budget": {
                "deadline_epoch": deadline_epoch,
                "model_requests": None,
                "request_bytes": None,
                "max_output_tokens": int(model_cfg.get("max_output_tokens", 32768)),
                "gpu_seconds": 0,
            },
        }
        budget = ModelBudget(out_dir, b_cfg)
        gateway_port = budget.start(primary_key)

    def _run_turn(
        *,
        owner: str,
        workspace: Path,
        evidence: Path,
        prompt: str,
        schema: dict[str, Any],
        output_path: Path,
        readonly_paths: list[str],
        tools_str: str,
    ) -> tuple[int, dict[str, Any] | None]:
        if turn_runner is not None:
            return turn_runner(
                owner=owner,
                workspace=workspace,
                evidence=evidence,
                prompt=prompt,
                schema=schema,
                output_path=output_path,
                readonly_paths=readonly_paths,
                tools_str=tools_str,
            )
        assert budget is not None
        budget.owner_models[owner] = model_cfg
        budget.owner_phases[owner] = "u_postmortem"
        budget.owner_deadlines[owner] = deadline_epoch
        budget.owner_workspaces[owner] = str(workspace)
        return _invoke_native_u_turn(
            owner=owner,
            workspace=workspace,
            evidence=evidence,
            prompt=prompt,
            schema=schema,
            output_path=output_path,
            readonly_paths=readonly_paths,
            tools_str=tools_str,
            model_cfg=model_cfg,
            executor=executor,
            host_source=Path(host_source),
            host_python=Path(host_python),
            gateway_port=gateway_port,
            deadline_epoch=deadline_epoch,
        )

    receipt: dict[str, Any] = {
        "schema_version": 1,
        "proposal_id": tag,
        "mode": mode,
        "executor": executor,
        "model": model_cfg["name"],
        "run_roots": [str(r) for r in run_roots],
        "competition": comp_name or None,
        "earlier_runs_discovered": [str(r) for r in earlier_runs],
        "earlier_trajectories_index": earlier_index,
        "wave_pack_dir": str(wave_dir),
        "wave_findings": wave_res.get("findings") or [],
        "track_b_tree": None,
        "track_ac_pr": None,
        "started_utc": datetime.now(timezone.utc).isoformat(),
    }

    all_forbidden_ro: list[Path] = []
    for rr in [*run_roots, *earlier_runs]:
        for fb in _collect_forbidden_ro_roots(rr):
            if fb not in all_forbidden_ro:
                all_forbidden_ro.append(fb)

    try:
        # ------------------------------------------------------------------
        # Track B: Auto-Update Competition Trajectory Tree (`<slug>_TREE.md`)
        # ------------------------------------------------------------------
        if mode in ("tree-only", "full") and tree_path is not None:
            tree_path = Path(tree_path).resolve()
            tree_ws = out_dir / "tree_ws"
            tree_ws.mkdir(parents=True, exist_ok=True)
            # Always expand run containers into allowlisted safe evidence subpaths (never expose private truth)
            ro_tree: list[str] = [str(wave_dir)]
            for r in run_roots:
                ro_tree.extend(_expand_non_ancestor_ro_paths(r, tree_ws, forbidden_roots=all_forbidden_ro))
            for r in earlier_runs[-10:]:
                ro_tree.extend(_expand_non_ancestor_ro_paths(r, tree_ws, forbidden_roots=all_forbidden_ro))
            if earlier_index:
                ro_tree.extend(_expand_non_ancestor_ro_paths(Path(earlier_index["md_path"]).parent, tree_ws, forbidden_roots=all_forbidden_ro))
            if tree_path.is_file():
                ro_tree.extend(_expand_non_ancestor_ro_paths(tree_path.parent, tree_ws, forbidden_roots=all_forbidden_ro))
            ro_tree = list(dict.fromkeys(ro_tree))

            validation: dict[str, Any] = {"passed": False, "errors": ["not_run"]}
            tree_return: dict[str, Any] | None = None
            cand_tree_file = tree_ws / "COMPETITION_TREE.md"
            repair_errors: list[str] | None = None

            for attempt in (1, 2):
                ev_dir = out_dir / "evidence" / f"tree_compiler_attempt_{attempt}"
                out_json = tree_ws / f"TREE_RETURN_{attempt}.json"
                prompt = _build_tree_prompt(
                    wave_pack_dir=wave_dir,
                    run_roots=run_roots,
                    prior_tree_path=tree_path if tree_path.is_file() else None,
                    tree_max_bytes=tree_max_bytes,
                    earlier_index_md=Path(earlier_index["md_path"]) if earlier_index else None,
                    repair_feedback=repair_errors,
                )
                rc, ret = _run_turn(
                    owner=f"u-tree-{attempt}",
                    workspace=tree_ws,
                    evidence=ev_dir,
                    prompt=prompt,
                    schema=_tree_compiler_schema(),
                    output_path=out_json,
                    readonly_paths=ro_tree,
                    tools_str="Read,Edit,Bash",
                )
                tree_return = ret
                if ret and ret.get("tree_file"):
                    cand_p = Path(ret["tree_file"])
                    cand_tree_file = cand_p if cand_p.is_absolute() else (tree_ws / cand_p)
                if rc == 0 and cand_tree_file.is_file():
                    new_text = cand_tree_file.read_text(encoding="utf-8")
                    validation = validate_competition_tree(new_text, grounding, max_bytes=tree_max_bytes)
                    if validation["passed"]:
                        if dry_run_no_apply_tree:
                            receipt["track_b_tree"] = {
                                "applied": False,
                                "dry_run": True,
                                "candidate_tree": str(cand_tree_file),
                                "validation": validation,
                                "agent_return": tree_return,
                            }
                        else:
                            applied = apply_validated_tree(tree_path, new_text, out_dir, validation)
                            applied["agent_return"] = tree_return
                            receipt["track_b_tree"] = applied
                        break
                    repair_errors = list(validation["errors"])
                else:
                    repair_errors = [f"Attempt {attempt} failed (rc={rc}) or did not write COMPETITION_TREE.md"]
            else:
                receipt["track_b_tree"] = {
                    "applied": False,
                    "preserved_prior_tree": tree_path.is_file(),
                    "validation": validation,
                    "agent_return": tree_return,
                }

        # ------------------------------------------------------------------
        # Track A/C: Generic Code Bugfix + Global P/M -> Isolated PR Bundle
        # ------------------------------------------------------------------
        if mode in ("pr-only", "full"):
            wt_dir = out_dir / "pr_worktree"
            diag_json = wave_dir / "DIAGNOSIS.json"
            prep = u_sys.prepare_worktree(
                repo_root=repo_root,
                base_ref=base_ref,
                proposal_id=tag,
                worktree_dir=wt_dir,
                diagnosis_path=diag_json,
                scope=scope,
            )
            ro_gen: list[str] = [str(wave_dir)]
            for r in run_roots:
                ro_gen.extend(_expand_non_ancestor_ro_paths(r, wt_dir, forbidden_roots=all_forbidden_ro))
            if global_m_path and Path(global_m_path).is_file():
                ro_gen.extend(_expand_non_ancestor_ro_paths(Path(global_m_path).resolve().parent, wt_dir, forbidden_roots=all_forbidden_ro))
            ro_gen = list(dict.fromkeys(ro_gen))

            comp_terms = sorted(set(grounding.get("competitions", []) + grounding.get("target_columns", [])))
            gen_prompt = _build_generic_auditor_prompt(
                wave_pack_dir=wave_dir,
                run_roots=run_roots,
                worktree_dir=wt_dir,
                scope=scope,
                global_m_path=Path(global_m_path) if global_m_path else None,
                competition_terms=comp_terms,
            )
            gen_out = wt_dir / "U_GENERIC_RETURN.json"
            gen_ev = out_dir / "evidence" / "generic_auditor"
            rc_g, ret_g = _run_turn(
                owner="u-generic-auditor",
                workspace=wt_dir,
                evidence=gen_ev,
                prompt=gen_prompt,
                schema=_generic_auditor_schema(),
                output_path=gen_out,
                readonly_paths=ro_gen,
                tools_str="Read,Edit,Bash",
            )
            ret_g = ret_g or {
                "pr_needed": False,
                "scope": "none",
                "title": "",
                "summary": f"Generic auditor exited rc={rc_g} without structured output",
                "findings_addressed": [],
                "changed_files": [],
                "global_m_proposed": False,
                "global_p_changed": False,
                "test_commands_run": [],
                "rationale": "No structured PR proposal produced",
            }

            pr_review_dir = out_dir / "pr_review"
            proposed_m_src = wt_dir / "PROPOSED_GLOBAL_M_INDEX.md"
            has_proposed_m = proposed_m_src.is_file()
            dirty_repo_files = _git_dirty_entries(wt_dir)

            if (not ret_g.get("pr_needed")) and (not dirty_repo_files) and (not has_proposed_m):
                _remove_unused_worktree(repo_root, wt_dir, prep["branch"])
                no_pr = {
                    "pr_created": False,
                    "all_gates_passed": False,
                    "proposal_status": "no_pr_needed",
                    "proposal_id": tag,
                    "reason": ret_g.get("rationale") or ret_g.get("summary") or "No generic bug or cross-competition law warranted a PR",
                    "wave_findings": wave_res.get("findings") or [],
                    "agent_return": ret_g,
                    "generated_utc": datetime.now(timezone.utc).isoformat(),
                }
                no_pr_path = out_dir / "NO_PR_NEEDED.json"
                no_pr_path.write_text(json.dumps(no_pr, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
                receipt["track_ac_pr"] = {"pr_created": False, "no_pr_path": str(no_pr_path), **no_pr}
            else:
                proposed_m_text = proposed_m_src.read_text(encoding="utf-8") if has_proposed_m else None
                _clean_sandbox_scratch(wt_dir)
                dirty_after_clean = _git_dirty_entries(wt_dir)
                if (not dirty_after_clean) and (proposed_m_text is None):
                    # Guard against empty proposals (e.g. pr_needed=true with no tracked code diff and no Global M file).
                    _remove_unused_worktree(repo_root, wt_dir, prep["branch"])
                    empty_reason = (
                        "Auditor signaled pr_needed=true but produced neither tracked repository changes "
                        "nor a PROPOSED_GLOBAL_M_INDEX.md file."
                    )
                    no_mat = {
                        "pr_created": False,
                        "all_gates_passed": False,
                        "proposal_status": "no_material_proposal",
                        "proposal_id": tag,
                        "branch": prep["branch"],
                        "base_commit": prep["base_commit"],
                        "head_commit": None,
                        "worktree_dir": None,
                        "scope": str(ret_g.get("scope") or scope),
                        "patch_path": None,
                        "global_m_candidate_path": None,
                        "reason": empty_reason,
                        "wave_findings": wave_res.get("findings") or [],
                        "agent_return": ret_g,
                        "generated_utc": datetime.now(timezone.utc).isoformat(),
                    }
                    no_mat_path = out_dir / "NO_MATERIAL_PROPOSAL.json"
                    no_mat_path.write_text(json.dumps(no_mat, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
                    receipt["track_ac_pr"] = {"no_material_proposal_path": str(no_mat_path), **no_mat}
                else:
                    pr_review_dir.mkdir(parents=True, exist_ok=True)
                    global_m_cand: Path | None = None
                    global_m_diff: Path | None = None
                    global_m_check: dict[str, Any] | None = None
                    if proposed_m_text is not None:
                        global_m_cand = pr_review_dir / "PROPOSED_GLOBAL_M_INDEX.md"
                        global_m_cand.write_text(proposed_m_text, encoding="utf-8")
                        cand_m_text = proposed_m_text
                        # Global M allows parenthetical run tags like `(comp-slug R9)` in evidence_runs,
                        # so strictly forbid competition-specific target column names.
                        global_m_check = validate_global_pm_update(
                            cand_m_text,
                            kind="M",
                            max_bytes=DEFAULT_GLOBAL_M_MAX_BYTES,
                            forbidden_terms=grounding.get("target_columns") or [],
                        )
                        prior_m_text = Path(global_m_path).read_text(encoding="utf-8") if (global_m_path and Path(global_m_path).is_file()) else ""
                        global_m_diff = pr_review_dir / "global_m.patch"
                        global_m_diff.write_text(
                            "".join(difflib.unified_diff(
                                prior_m_text.splitlines(keepends=True),
                                cand_m_text.splitlines(keepends=True),
                                fromfile="a/memory/competition/INDEX.md",
                                tofile="b/memory/competition/INDEX.md",
                                n=2,
                            )),
                            encoding="utf-8",
                        )

                    global_p_check: dict[str, Any] | None = None
                    p_rel = "skills/rsi-agent-competition-u3/SKILL.md"
                    if p_rel in dirty_after_clean and (wt_dir / p_rel).is_file():
                        global_p_check = validate_global_pm_update(
                            (wt_dir / p_rel).read_text(encoding="utf-8"),
                            kind="P",
                            max_bytes=DEFAULT_GLOBAL_P_MAX_BYTES,
                            forbidden_terms=comp_terms,
                        )

                    head_commit: str | None = None
                    verify_report: dict[str, Any] | None = None
                    patch_path: Path | None = None
                    diff_stat = ""
                    effective_scope = scope
                    if ret_g.get("scope") in tcb_gate.VALID_SCOPES:
                        effective_scope = str(ret_g["scope"])

                    if dirty_after_clean:
                        subprocess.run(["git", "-C", str(wt_dir), "add", "-A"], check=True)
                        title = (ret_g.get("title") or f"u-pr({tag}): generic improvement").splitlines()[0][:120]
                        subprocess.run(
                            [
                                "git", "-C", str(wt_dir),
                                "-c", "user.name=rsi-u-agent",
                                "-c", "user.email=rsi-u-agent@local",
                                "commit", "-m", title,
                            ],
                            check=True,
                            capture_output=True,
                            text=True,
                        )
                        head_commit = subprocess.check_output(["git", "-C", str(wt_dir), "rev-parse", "HEAD"], text=True).strip()
                        diff_stat = subprocess.check_output(
                            ["git", "-C", str(wt_dir), "diff", "--stat", f"{prep['base_commit']}..{head_commit}"],
                            text=True,
                        )
                        patch_txt = subprocess.check_output(
                            ["git", "-C", str(wt_dir), "diff", f"{prep['base_commit']}..{head_commit}"],
                            text=True,
                        )
                        patch_path = pr_review_dir / "code.patch"
                        patch_path.write_text(patch_txt, encoding="utf-8")

                        # Delegate objective verification strictly to frozen L3 tcb_gate.py
                        verify_report = tcb_gate.verify_worktree(
                            worktree=wt_dir,
                            base_ref=prep["base_commit"],
                            venv_python=Path(venv_python),
                            out_dir=pr_review_dir / "tcb_verify",
                            scope=effective_scope,
                        )
                    else:
                        # Only Global M proposed; remove unused repo worktree cleanly
                        _remove_unused_worktree(repo_root, wt_dir, prep["branch"])

                    pr_md = _render_pr_review_md(
                        proposal_id=tag,
                        branch=prep["branch"],
                        base_commit=prep["base_commit"],
                        head_commit=head_commit,
                        worktree_dir=wt_dir,
                        scope=effective_scope,
                        auditor_return=ret_g,
                        verify_report=verify_report,
                        patch_path=patch_path,
                        diff_stat=diff_stat,
                        global_p_check=global_p_check,
                        global_m_check=global_m_check,
                        global_m_candidate_path=global_m_cand,
                        global_m_diff_path=global_m_diff,
                        global_m_live_path=Path(global_m_path) if global_m_path else None,
                        tcb_gate_script=Path(tcb_gate.__file__).resolve(),
                    )
                    pr_md_path = pr_review_dir / "PR_REVIEW.md"
                    pr_md_path.write_text(pr_md, encoding="utf-8")
                    has_material_artifact = bool(head_commit) or bool(global_m_cand and global_m_cand.is_file())
                    gates_ok = bool(
                        has_material_artifact
                        and (verify_report is None or verify_report.get("all_gates_passed"))
                        and (global_p_check is None or global_p_check.get("passed"))
                        and (global_m_check is None or global_m_check.get("passed"))
                    )
                    receipt["track_ac_pr"] = {
                        "pr_created": has_material_artifact,
                        "proposal_status": "verified_pr_ready" if gates_ok else "gates_failed",
                        "proposal_id": tag,
                        "branch": prep["branch"],
                        "base_commit": prep["base_commit"],
                        "head_commit": head_commit,
                        "worktree_dir": str(wt_dir) if head_commit else None,
                        "scope": effective_scope,
                        "pr_review_md": str(pr_md_path),
                        "patch_path": str(patch_path) if patch_path else None,
                        "all_gates_passed": gates_ok,
                        "verify_report_json": verify_report.get("report_json") if verify_report else None,
                        "global_p_check": global_p_check,
                        "global_m_check": global_m_check,
                        "global_m_candidate_path": str(global_m_cand) if global_m_cand else None,
                        "agent_return": ret_g,
                    }
    finally:
        if budget is not None:
            budget.close()

    receipt["completed_utc"] = datetime.now(timezone.utc).isoformat()
    (out_dir / "RUN_U_RECEIPT.json").write_text(
        json.dumps(receipt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return receipt


# ---------------------------------------------------------------------------
# Multi-Arm / Single-Arm Automatic Closeout Hook (`u_sys.py post-round-hook`)
# ---------------------------------------------------------------------------
def _is_run_terminal(run_root: Path) -> tuple[bool, str]:
    run_dir = _resolve_run_dir(run_root)
    res_p = run_dir / "RESULT.json"
    st = _safe_read_json(run_dir / "STATE.json") or {}
    status = str(st.get("status") or "")
    if res_p.is_file() and (not status or status in _TERMINAL_RUN_STATUSES):
        return True, status or "completed"
    return False, status or "unknown"


def post_round_hook(
    *,
    round_runs: list[Path],
    out_dir: Path,
    tree_path: Path | None = None,
    mode: str = "full",
    **run_u_kwargs: Any,
) -> dict[str, Any]:
    """Idempotent closeout coordinator (safe to invoke from systemd `ExecStopPost` on every arm).

    Waits until ALL runs in `round_runs` have written `RESULT.json` and reached a terminal state,
    then acquires an exclusive `flock` and executes `run_u_cycle` exactly once for the entire round.
    """
    round_runs = [Path(r).resolve() for r in round_runs]
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    statuses = {}
    pending = []
    for r in round_runs:
        term, st = _is_run_terminal(r)
        statuses[str(r)] = {"terminal": term, "status": st}
        if not term:
            pending.append(str(r))

    if pending:
        return {
            "status": "waiting_for_siblings",
            "pending_runs": pending,
            "run_statuses": statuses,
        }

    lock_path = out_dir / ".post_round.lock"
    receipt_path = out_dir / "RUN_U_RECEIPT.json"
    with lock_path.open("a", encoding="utf-8") as lock_f:
        fcntl.flock(lock_f, fcntl.LOCK_EX)
        if receipt_path.is_file():
            existing = _safe_read_json(receipt_path) or {}
            return {
                "status": "already_completed",
                "receipt_path": str(receipt_path),
                "proposal_id": existing.get("proposal_id"),
            }
        rec = run_u_cycle(
            run_roots=round_runs,
            out_dir=out_dir,
            tree_path=tree_path,
            mode=mode,
            **run_u_kwargs,
        )
        return {
            "status": "executed",
            "receipt_path": str(receipt_path),
            "receipt": rec,
        }
