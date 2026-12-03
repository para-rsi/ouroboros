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
import inspect
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable
import uuid

_KA_DIR = Path(__file__).resolve().parents[1]
if str(_KA_DIR) not in sys.path:
    sys.path.insert(0, str(_KA_DIR))

import tcb_gate  # noqa: E402

DEFAULT_TREE_MAX_BYTES = 8192
DEFAULT_PROPOSAL_MAX_BYTES = 32768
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


def _extract_generic_subnet_id(raw: Any) -> int | None:
    if isinstance(raw, int) and not isinstance(raw, bool):
        return raw if raw > 0 else None
    if not isinstance(raw, str):
        return None
    s = raw.strip().lower()
    if not s:
        return None
    if re.fullmatch(r"\d{1,6}", s):
        val = int(s)
        return val if val > 0 else None
    m = re.match(r"^(?:darvin[-_]?|subnet[-_]?|#)(\d{1,6})$", s)
    if m:
        val = int(m.group(1))
        return val if val > 0 else None
    return None


def _extract_darvin_subnet_from_doc(doc: Any) -> int | None:
    if not isinstance(doc, dict):
        return None
    for key in ("ui_subnet_id", "subnet_id"):
        sid = _extract_generic_subnet_id(doc.get(key))
        if sid is not None:
            return sid
    for key in ("competition",):
        sid = _extract_generic_subnet_id(doc.get(key))
        if sid is not None:
            return sid
    binding = (doc.get("mcp") or {}).get("binding") if isinstance(doc.get("mcp"), dict) else None
    if isinstance(binding, dict):
        for key in ("ui_subnet_id", "subnet_id", "competition"):
            sid = _extract_generic_subnet_id(binding.get(key))
            if sid is not None:
                return sid
    for section in ("delivery_validation", "evaluation"):
        sec = doc.get(section)
        if isinstance(sec, dict):
            exp = sec.get("expected")
            if isinstance(exp, dict):
                for key in ("ui_subnet_id", "subnet_id"):
                    sid = _extract_generic_subnet_id(exp.get(key))
                    if sid is not None:
                        return sid
    return None


def _infer_run_competition(run_root: Path) -> str:
    run_root = Path(run_root).resolve()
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

    # Optional structured Darvin metadata fallback (only when explicit Kaggle competition is absent)
    intake_bindings = _safe_read_json(run_root / "intake" / "RSI_BINDINGS.json") or {}
    launch_plan = _safe_read_json(run_root / "LAUNCH_PLAN.json") or {}
    darvin_case = (
        _safe_read_json(run_root / "DARVIN_CASE.json")
        or _safe_read_json(run_root.parent / "DARVIN_CASE.json")
        or {}
    )
    for doc in (cfg, launch_cfg, intake_bindings, launch_plan, darvin_case):
        sid = _extract_darvin_subnet_from_doc(doc)
        if sid is not None:
            return f"darvin-{sid}"

    round_candidates: list[Path] = []
    plan_case = launch_plan.get("case") if isinstance(launch_plan, dict) else None
    if isinstance(plan_case, dict) and isinstance(plan_case.get("round"), str) and plan_case["round"].strip():
        round_candidates.append(Path(plan_case["round"]))
    if isinstance(darvin_case, dict) and isinstance(darvin_case.get("round"), str) and darvin_case["round"].strip():
        rp = Path(darvin_case["round"])
        round_candidates.append(rp if rp.is_absolute() else (run_root.parent / rp))
    round_candidates.extend([run_root / "ROUND.json", run_root.parent / "ROUND.json"])
    for rp in round_candidates:
        rdoc = _safe_read_json(rp)
        sid = _extract_darvin_subnet_from_doc(rdoc)
        if sid is not None:
            return f"darvin-{sid}"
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


_FULL_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_HEX_PREFIX_RE = re.compile(r"^[0-9a-f]{8,63}$")


def _classify_sha256(raw: Any) -> tuple[str | None, str | None, str | None]:
    """Return `(full_sha256, sha256_prefix, short_sha)` without mislabeling truncated prefixes as full SHA-256."""
    if not isinstance(raw, str):
        return None, None, None
    s = raw.strip().lower()
    if not s:
        return None, None, None
    if _FULL_SHA256_RE.fullmatch(s):
        return s, s[:16], s[:8]
    if _HEX_PREFIX_RE.fullmatch(s):
        return None, s, s[:8]
    return None, None, None


def _is_empty_ledger_value(val: Any) -> bool:
    return val is None or val == "" or val == [] or val == {}


def _merge_ledger_record(old: dict[str, Any], new: dict[str, Any]) -> dict[str, Any]:
    """Monotonically merge `new` onto `old`, never overwriting populated fields with empty/unknown values."""
    merged = dict(old)
    for k, v in new.items():
        if _is_empty_ledger_value(v):
            if k not in merged:
                merged[k] = v
            continue
        if k == "status" and str(v).lower() == "unknown" and not _is_empty_ledger_value(merged.get(k)) and str(merged.get(k)).lower() != "unknown":
            continue
        if k == "started_utc" and str(v).lower() == "unknown" and not _is_empty_ledger_value(merged.get(k)) and str(merged.get(k)).lower() != "unknown":
            continue
        if k == "started_epoch" and float(v or 0.0) <= 0.0 and float(merged.get(k) or 0.0) > 0.0:
            continue
        if k == "full_sha256":
            if isinstance(v, str) and _FULL_SHA256_RE.fullmatch(v.strip().lower()):
                merged[k] = v.strip().lower()
            else:
                merged.setdefault(k, None)
            continue
        merged[k] = v
    # Normalize any legacy truncated full_sha256 in old records into sha256_prefix
    old_full = merged.get("full_sha256")
    if isinstance(old_full, str) and not _FULL_SHA256_RE.fullmatch(old_full.strip().lower()):
        full_v, pref_v, short_v = _classify_sha256(old_full)
        merged["full_sha256"] = full_v
        if pref_v and _is_empty_ledger_value(merged.get("sha256_prefix")):
            merged["sha256_prefix"] = pref_v
        if short_v and _is_empty_ledger_value(merged.get("short_sha")):
            merged["short_sha"] = short_v
    return merged


def _merge_run_ledger_entry(old_run: dict[str, Any], new_run: dict[str, Any]) -> dict[str, Any]:
    """Monotonically merge a single run entry by candidate id, refuted task id, and MID receipt key."""
    merged = _merge_ledger_record(
        {k: v for k, v in old_run.items() if k not in ("candidates", "refuted_or_failed_tasks", "mid_receipts")},
        {k: v for k, v in new_run.items() if k not in ("candidates", "refuted_or_failed_tasks", "mid_receipts")},
    )

    cand_map: dict[str, dict[str, Any]] = {}
    cand_order: list[str] = []
    for src_list in (old_run.get("candidates") or [], new_run.get("candidates") or []):
        for rec in src_list:
            if not isinstance(rec, dict):
                continue
            cid = str(rec.get("id") or rec.get("task_id") or "").strip()
            if not cid:
                continue
            if cid not in cand_map:
                cand_order.append(cid)
                cand_map[cid] = _merge_ledger_record({}, rec)
            else:
                cand_map[cid] = _merge_ledger_record(cand_map[cid], rec)
    merged["candidates"] = [cand_map[k] for k in cand_order]

    ref_map: dict[str, dict[str, Any]] = {}
    ref_order: list[str] = []
    for src_list in (old_run.get("refuted_or_failed_tasks") or [], new_run.get("refuted_or_failed_tasks") or []):
        for rec in src_list:
            if not isinstance(rec, dict):
                continue
            tid = str(rec.get("task_id") or "").strip()
            if not tid:
                continue
            if tid not in ref_map:
                ref_order.append(tid)
                ref_map[tid] = _merge_ledger_record({}, rec)
            else:
                ref_map[tid] = _merge_ledger_record(ref_map[tid], rec)
    merged["refuted_or_failed_tasks"] = [ref_map[k] for k in ref_order]

    mid_map: dict[str, dict[str, Any]] = {}
    mid_order: list[str] = []
    for src_list in (old_run.get("mid_receipts") or [], new_run.get("mid_receipts") or []):
        for rec in src_list:
            if not isinstance(rec, dict):
                continue
            mk = str(rec.get("key") or rec.get("ref") or "").strip()
            if not mk:
                continue
            if mk not in mid_map:
                mid_order.append(mk)
                mid_map[mk] = _merge_ledger_record({}, rec)
            else:
                mid_map[mk] = _merge_ledger_record(mid_map[mk], rec)
    merged["mid_receipts"] = [mid_map[k] for k in mid_order]
    return merged


def build_lineage_ledger(
    runs: list[Path],
    ledger_path: Path,
    *,
    seed_ledger_path: Path | None = None,
) -> dict[str, Any]:
    """Deterministically archive candidate lineage, per-case scores, and honest SHA-256 fields.

    Uses an exclusive per-ledger `flock` and unique temporary file + `fsync` + `os.replace`,
    merging monotonically per `run_root` -> `candidate_id` / `task_id` / `receipt` so missing
    state files on rerun never wipe previously archived history.
    """
    ledger_path = Path(ledger_path).resolve()
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = ledger_path.parent / f".{ledger_path.name}.lock"

    with lock_path.open("a", encoding="utf-8") as lock_f:
        fcntl.flock(lock_f, fcntl.LOCK_EX)
        runs_by_root: dict[str, dict[str, Any]] = {}
        seed_sources: list[Path] = []
        if seed_ledger_path is not None:
            sp = Path(seed_ledger_path).resolve()
            if sp != ledger_path and sp.is_file():
                seed_sources.append(sp)
        if ledger_path.is_file():
            seed_sources.append(ledger_path)

        for src_p in seed_sources:
            existing_doc = _safe_read_json(src_p)
            if isinstance(existing_doc, dict) and isinstance(existing_doc.get("runs"), list):
                for r in existing_doc["runs"]:
                    if isinstance(r, dict) and isinstance(r.get("run_root"), str):
                        rr_k = r["run_root"]
                        runs_by_root[rr_k] = (
                            _merge_run_ledger_entry(runs_by_root[rr_k], r)
                            if rr_k in runs_by_root
                            else _merge_run_ledger_entry({}, r)
                        )

        for raw_rr in runs:
            rr = Path(raw_rr).resolve()
            rd = _resolve_run_dir(rr)
            cfg = _safe_read_json(rd / "CONFIG.json") or _safe_read_json(rr / "LAUNCH_CONFIG.json") or {}
            st = _safe_read_json(rd / "STATE.json") or {}
            res = _safe_read_json(rd / "RESULT.json") or {}
            sel = cfg.get("selection") or {}
            metric = str(sel.get("metric") or (cfg.get("evaluation") or {}).get("metric") or "score")
            mode = str(sel.get("mode") or (cfg.get("evaluation") or {}).get("mode") or "max")
            started_ep = _run_started_epoch(rr)
            started_str = (
                datetime.fromtimestamp(started_ep, timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
                if started_ep
                else "unknown"
            )
            run_name = (
                rr.parent.name
                if rr.name == "launch" and ((rr.parent / "DARVIN_CASE.json").is_file() or (rr.parent / "ROUND.json").is_file())
                else rr.name
            )

            candidates_out: list[dict[str, Any]] = []
            for rec in (st.get("candidates") or []):
                if not isinstance(rec, dict):
                    continue
                ret = rec.get("return") if isinstance(rec.get("return"), dict) else {}
                he_raw = ret.get("host_evaluation")
                he_doc = (
                    _safe_read_json(Path(he_raw))
                    if (isinstance(he_raw, str) and Path(he_raw).is_file())
                    else (he_raw if isinstance(he_raw, dict) else None)
                )
                val = None
                per_case: Any = None
                if isinstance(he_doc, dict):
                    if isinstance(he_doc.get("value"), (int, float)):
                        val = float(he_doc["value"])
                    elif isinstance(he_doc.get("results"), dict) and isinstance(he_doc["results"].get(metric), (int, float)):
                        val = float(he_doc["results"][metric])
                    for ck in ("cases", "per_case", "case_scores", "details"):
                        if he_doc.get(ck) is not None:
                            per_case = he_doc[ck]
                            break
                    if per_case is None and isinstance(he_doc.get("results"), dict):
                        for ck in ("cases", "per_case", "case_scores"):
                            if he_doc["results"].get(ck) is not None:
                                per_case = he_doc["results"][ck]
                                break
                if val is None and isinstance(ret.get("evaluation"), dict):
                    ev_obj = ret["evaluation"]
                    if isinstance(ev_obj.get("value"), (int, float)):
                        val = float(ev_obj["value"])
                    elif isinstance(ev_obj.get("results"), dict) and isinstance(ev_obj["results"].get(metric), (int, float)):
                        val = float(ev_obj["results"][metric])

                raw_sha_candidates: list[Any] = []
                if isinstance(rec.get("delivery_identity"), dict):
                    raw_sha_candidates.append(rec["delivery_identity"].get("sha256"))
                raw_sha_candidates.append(rec.get("candidate_sha256"))
                raw_sha_candidates.append(rec.get("candidate_sha256_prefix"))
                raw_sha_candidates.append(rec.get("sha256_prefix"))
                full_sha: str | None = None
                sha_prefix: str | None = None
                short_sha: str | None = None
                for cand_sha in raw_sha_candidates:
                    f_s, p_s, sh_s = _classify_sha256(cand_sha)
                    if f_s and full_sha is None:
                        full_sha = f_s
                    if p_s and sha_prefix is None:
                        sha_prefix = p_s
                    if sh_s and short_sha is None:
                        short_sha = sh_s
                if full_sha is not None:
                    sha_prefix = full_sha[:16]
                    short_sha = full_sha[:8]

                dv = ret.get("delivery_validation")
                candidates_out.append({
                    "id": rec.get("id"),
                    "task_id": rec.get("task_id"),
                    "status": ret.get("status"),
                    "dev_score": round(float(val), 6) if isinstance(val, (int, float)) else None,
                    "per_case_scores": per_case,
                    "full_sha256": full_sha,
                    "sha256_prefix": sha_prefix,
                    "short_sha": short_sha,
                    "delivery_valid": dv.get("valid") if isinstance(dv, dict) else None,
                    "conclusion": str(ret.get("conclusion") or "")[:240],
                })

            refuted_out: list[dict[str, Any]] = []
            for tid, tent in (st.get("tasks") or {}).items():
                if not isinstance(tent, dict):
                    continue
                tst = str(tent.get("status") or "")
                if tst in ("refuted", "failed", "blocked", "error"):
                    tret = tent.get("return") if isinstance(tent.get("return"), dict) else {}
                    refuted_out.append({
                        "task_id": str(tid),
                        "status": tst,
                        "reason": str(tret.get("conclusion") or tret.get("reason") or tent.get("reason") or "")[:240],
                    })

            mid_out: list[dict[str, Any]] = []
            ledger = _safe_read_json(rd / "control" / "MID_LEDGER.json") or {}
            for mk, row in (ledger.get("items") or {}).items():
                if isinstance(row, dict) and (row.get("public_score") is not None or row.get("submission_ref")):
                    mid_out.append({
                        "key": mk,
                        "phase": row.get("phase"),
                        "ref": str(row.get("submission_ref") or ""),
                        "public_score": row.get("public_score"),
                        "dev_score": row.get("dev_score"),
                    })

            sel_doc = res.get("selection") if isinstance(res.get("selection"), dict) else st.get("selection")
            new_run_entry = {
                "run_root": str(rr),
                "run_name": run_name,
                "competition": _infer_run_competition(rr) or None,
                "started_epoch": started_ep,
                "started_utc": started_str,
                "status": str(res.get("status") or st.get("status") or "unknown"),
                "metric": metric,
                "mode": mode,
                "selected_candidate_id": (
                    sel_doc.get("candidate_id") or sel_doc.get("task_id")
                    if isinstance(sel_doc, dict)
                    else None
                ),
                "candidates": candidates_out,
                "refuted_or_failed_tasks": refuted_out,
                "mid_receipts": mid_out,
            }
            rr_key = str(rr)
            runs_by_root[rr_key] = (
                _merge_run_ledger_entry(runs_by_root[rr_key], new_run_entry)
                if rr_key in runs_by_root
                else _merge_run_ledger_entry({}, new_run_entry)
            )

        ordered_runs = sorted(
            runs_by_root.values(),
            key=lambda x: (float(x.get("started_epoch") or 0.0), str(x.get("run_root") or "")),
        )
        total_cands = sum(len(r.get("candidates") or []) for r in ordered_runs)
        payload = {
            "schema_version": 1,
            "updated_utc": datetime.now(timezone.utc).isoformat(),
            "run_count": len(ordered_runs),
            "candidate_count": total_cands,
            "runs": ordered_runs,
        }
        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=ledger_path.parent,
                prefix=f".{ledger_path.name}.",
                suffix=".tmp",
                delete=False,
            ) as tmp_f:
                tmp_path = Path(tmp_f.name)
                tmp_f.write(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
                tmp_f.flush()
                os.fsync(tmp_f.fileno())
            os.replace(tmp_path, ledger_path)
            tmp_path = None
        finally:
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)
        return {
            "ledger_path": str(ledger_path),
            "run_count": len(ordered_runs),
            "candidate_count": total_cands,
        }


def validate_upgrade_proposal(
    proposal_text: str,
    *,
    agent_return: dict[str, Any] | None = None,
    max_bytes: int = DEFAULT_PROPOSAL_MAX_BYTES,
) -> dict[str, Any]:
    """Zero-LLM mechanical verification gate for Third-Exit `ROUND_UPGRADE_PROPOSAL.md` + structured actions."""
    errors: list[str] = []
    encoded = proposal_text.encode("utf-8")
    byte_len = len(encoded)
    if byte_len == 0:
        errors.append("Upgrade proposal markdown is empty")
    if byte_len > max_bytes:
        errors.append(f"Upgrade proposal exceeds UTF-8 byte ceiling: {byte_len} > {max_bytes}")

    # Require actual Markdown section headings (`#`..`###`), not plain prose keyword matches
    headings = [
        m.group(1).strip().lower()
        for m in re.finditer(r"^\s*#{1,3}\s+(.+?)\s*$", proposal_text, flags=re.MULTILINE)
    ]
    sec_specs = (
        (
            "Missing Markdown heading for Section 1: Eval Harness & Distribution Parity",
            ("eval harness", "distribution parity", "distribution", "评测", "分布"),
        ),
        (
            "Missing Markdown heading for Section 2: Reliability, Failure & Tail-Latency Defenses",
            ("reliability", "tail-latency", "tail latency", "timeout", "可靠性", "超时", "兜底"),
        ),
        (
            "Missing Markdown heading for Section 3: Platform Capabilities & Architecture Ceilings",
            ("platform capabilities", "architecture ceilings", "capabilit", "能力", "架构", "上限"),
        ),
        (
            "Missing Markdown heading for Section 4: Prioritized Human-Approved Actions (P0 / P1 / P2)",
            ("prioritized", "human-approved", "p0", "人类审批", "行动"),
        ),
    )
    matched_heading_indices: set[int] = set()
    for err_msg, tokens in sec_specs:
        hit_idx = next(
            (i for i, h in enumerate(headings) if i not in matched_heading_indices and any(tok in h for tok in tokens)),
            None,
        )
        if hit_idx is None:
            errors.append(err_msg)
        else:
            matched_heading_indices.add(hit_idx)

    low = proposal_text.lower()
    if not any(tok in low for tok in ("human approval", "human-approved", "人类审批", "人工审批")):
        errors.append("Missing explicit human-approval gating notice")

    if agent_return is not None:
        if not isinstance(agent_return, dict):
            errors.append("Structured agent_return must be a JSON object")
        else:
            actions = agent_return.get("prioritized_actions")
            if not isinstance(actions, list) or len(actions) == 0:
                errors.append("Structured prioritized_actions must be a non-empty list")
            else:
                for idx, act in enumerate(actions):
                    if not isinstance(act, dict):
                        errors.append(f"prioritized_actions[{idx}] must be an object")
                        continue
                    if act.get("priority") not in ("P0", "P1", "P2"):
                        errors.append(f"prioritized_actions[{idx}] has invalid priority {act.get('priority')!r}")
                    if not str(act.get("title") or "").strip():
                        errors.append(f"prioritized_actions[{idx}] is missing a title")
                    if act.get("requires_human_approval") is not True:
                        errors.append(f"prioritized_actions[{idx}] must explicitly set requires_human_approval=true")

    return {
        "passed": len(errors) == 0,
        "bytes": byte_len,
        "max_bytes": max_bytes,
        "errors": errors,
    }


# ---------------------------------------------------------------------------
# Structured Schemas & Prompts for Native U Agents
# ---------------------------------------------------------------------------
def _upgrade_proposal_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "status": {"type": "string", "enum": ["generated", "unchanged", "blocked"]},
            "proposal_file": {"type": "string"},
            "summary": {"type": "string"},
            "eval_parity_gaps": {"type": "array", "items": {"type": "string"}},
            "reliability_defenses": {"type": "array", "items": {"type": "string"}},
            "capability_ceilings": {"type": "array", "items": {"type": "string"}},
            "prioritized_actions": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "priority": {"type": "string", "enum": ["P0", "P1", "P2"]},
                        "title": {"type": "string"},
                        "target_layer": {"type": "string"},
                        "expected_impact": {"type": "string"},
                        "evidence_refs": {"type": "array", "items": {"type": "string"}},
                        "requires_human_approval": {"type": "boolean"},
                    },
                    "required": [
                        "priority", "title", "target_layer", "expected_impact",
                        "evidence_refs", "requires_human_approval",
                    ],
                    "additionalProperties": False,
                },
            },
        },
        "required": [
            "status", "proposal_file", "summary", "eval_parity_gaps",
            "reliability_defenses", "capability_ceilings", "prioritized_actions",
        ],
        "additionalProperties": False,
    }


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


def _format_extra_evidence_lines(extra_evidence_files: list[Path] | None) -> list[str]:
    lines: list[str] = []
    for raw_p in (extra_evidence_files or []):
        p = Path(raw_p).resolve()
        if p.is_file():
            try:
                sz = p.stat().st_size
            except OSError:
                sz = 0
            lines.append(f"  - `{p}` ({sz} B)")
        elif p.is_dir():
            lines.append(f"  - `{p}` (dir)")
    return lines


def _build_tree_prompt(
    *,
    wave_pack_dir: Path,
    run_roots: list[Path],
    prior_tree_path: Path | None,
    tree_max_bytes: int,
    earlier_index_md: Path | None = None,
    lineage_ledger_path: Path | None = None,
    extra_evidence_files: list[Path] | None = None,
    darvin_context_files: list[Path] | None = None,
    is_darvin: bool = False,
    repair_feedback: list[str] | None = None,
) -> str:
    extra_lines = _format_extra_evidence_lines(extra_evidence_files)
    darvin_lines = _format_extra_evidence_lines(darvin_context_files)
    wave_files_note = (
        "`WAVE_BRIEF.md`, `DIAGNOSIS.json`"
        if is_darvin
        else "`WAVE_BRIEF.md`, `DIAGNOSIS.json`, `CV_LB_CALIBRATION.json`, `ACCOUNT_SYNC_TODO.json`"
    )
    lines = [
        "# Native Self-Hosted Competition Trajectory Tree Compiler (Track B)",
        "",
        "You are an independent native RSI U-Agent updating the competition-specific memory tree.",
        f"Write the updated Markdown file to `COMPETITION_TREE.md` inside your current workspace (strictly `<= {tree_max_bytes}` UTF-8 bytes).",
        "",
        "## Inputs (Read-Only)",
        f"- Step-1 deterministic wave pack: `{wave_pack_dir}` ({wave_files_note})",
        f"- Current-round run directories to inspect: {', '.join(f'`{r}`' for r in run_roots)}",
        f"- Earlier-rounds deterministic index of the SAME competition (include verified earlier-round milestones & closed leaves!): `{earlier_index_md}`" if (earlier_index_md and earlier_index_md.is_file()) else "- Earlier-rounds index: none discovered",
        f"- Full historical lineage archive (complete node tables, per-case scores, and full 64-hex SHA256 hashes live here so `COMPETITION_TREE.md` does NOT have to duplicate them): `{lineage_ledger_path}`" if (lineage_ledger_path and lineage_ledger_path.is_file()) else "- Lineage ledger: none",
        f"- Prior tree (incrementally extend & preserve verified lineage and primary language): `{prior_tree_path}`" if (prior_tree_path and prior_tree_path.is_file()) else "- Prior tree: none (initialize cleanly across earlier + current runs)",
    ]
    if extra_lines:
        lines.append("- Extra read-only evidence files:")
        lines.extend(extra_lines)
    if darvin_lines:
        lines.append("- Round metadata & summary files:")
        lines.extend(darvin_lines)
    dag_invariant = (
        "1. **Verified Parent->Child DAG**: Concise causal lineage with exact direct-parent local dev deltas, repeat-eval/variance standing when available, and verified online/external feedback references when present in read-only evidence. Use **8-char short SHA prefixes** (full 64-hex hashes and exhaustive older per-case tables are archived in `LINEAGE_LEDGER.json`). NEVER fabricate any ref, score, or SHA."
        if is_darvin
        else "1. **Verified Parent->Child DAG**: Exact direct-parent deltas (OOF, shifted slice, stress, real Public LB & 8-digit Kaggle ref). Use 8-char short SHA prefixes when `LINEAGE_LEDGER.json` is present. NEVER fabricate any ref, score, or SHA256; copy only values verified from `STATE.json`, `MID_LEDGER.json`, `evaluations/`, or prior tree."
    )
    lines.extend([
        "",
        "## Required Sections & Invariants",
        dag_invariant,
        "2. **Scoped Refuted / Closed Leaves**: Bind every negative finding to exact parent, mechanism, failure evidence, and concrete reopen condition.",
        "3. **Champion Residual Map & Standing**: Per-slice/per-case bottleneck breakdown, repeat-eval stability (if available), and short-hash/path of the current verified champion.",
        "4. **Unexplored Frontiers**: Ranked concrete zero-tested next-round hypotheses.",
        "",
        "## Compression & Readability Discipline",
        "- Offload exhaustive older-round rows and 64-char SHA256 strings to `LINEAGE_LEDGER.json`; keep `COMPETITION_TREE.md` focused on high-signal causal structure, closed leaves, and high-leverage frontiers.",
        "- Preserve the primary language of the prior tree (e.g., if the prior tree is written in Chinese, keep writing clear, readable Chinese; do NOT switch languages or invent cryptic shorthand tables to squeeze bytes).",
        f"- Hard cap: `len(open('COMPETITION_TREE.md','rb').read()) <= {tree_max_bytes}` bytes. Verify byte count before returning JSON.",
    ])
    if repair_feedback:
        lines.extend([
            "",
            "## Mechanical Validator Feedback (Fix ALL items before returning)",
            *[f"- {err}" for err in repair_feedback],
        ])
    return "\n".join(lines) + "\n"


def _build_upgrade_proposal_prompt(
    *,
    wave_pack_dir: Path,
    run_roots: list[Path],
    tree_path: Path | None,
    lineage_ledger_path: Path | None,
    extra_evidence_files: list[Path] | None,
    darvin_context_files: list[Path] | None,
    proposal_max_bytes: int = DEFAULT_PROPOSAL_MAX_BYTES,
    repair_feedback: list[str] | None = None,
) -> str:
    extra_lines = _format_extra_evidence_lines(extra_evidence_files)
    darvin_lines = _format_extra_evidence_lines(darvin_context_files)
    lines = [
        "# Native Self-Hosted Outer-Loop Round Upgrade Proposal (Third Exit — Strictly Read-Only, Human-Approved)",
        "",
        "You are an independent read-only strategic auditor producing a human-reviewable round upgrade proposal.",
        f"Write the Markdown report to `ROUND_UPGRADE_PROPOSAL.md` inside your current workspace (strictly `<= {proposal_max_bytes}` UTF-8 bytes).",
        "",
        "## Strict Permission & Governance Boundaries",
        "- **Strictly Read-Only**: Do NOT edit any repository source code, evaluator code, or L3 TCB files.",
        "- **Human-Approval Gate**: Every proposed change is an advisory proposal ONLY and MUST be explicitly labeled as requiring human approval before landing prior to the next round (`需人类审批后在下一轮前落地` / `Requires human approval before landing prior to the next round`).",
        "- **Evidence Grounding**: Read all mounted inputs thoroughly. NEVER fabricate scores, case IDs, runtimes, hardware specs, model names, or failure counts; cite exact numbers and source filenames verified from the read-only files.",
        "- Preserve the primary language of the competition tree / round metadata (e.g., write clear Chinese with the standard English section headings if the round metadata/tree is in Chinese).",
        "",
        "## Inputs (Read-Only)",
        f"- Step-1 deterministic wave pack: `{wave_pack_dir}` (`WAVE_BRIEF.md`, `DIAGNOSIS.json`)",
        f"- Current-round run directories: {', '.join(f'`{r}`' for r in run_roots)}",
        f"- Competition trajectory tree: `{tree_path}`" if (tree_path and tree_path.is_file()) else "- Competition trajectory tree: none",
        f"- Full historical lineage archive: `{lineage_ledger_path}`" if (lineage_ledger_path and lineage_ledger_path.is_file()) else "- Lineage ledger: none",
    ]
    if extra_lines:
        lines.append("- Extra read-only evidence files:")
        lines.extend(extra_lines)
    if darvin_lines:
        lines.append("- Round metadata & summary files:")
        lines.extend(darvin_lines)
    lines.extend([
        "",
        "## Required 4-Section Report Structure (`ROUND_UPGRADE_PROPOSAL.md`)",
        "1. `## 1. Eval Harness & Distribution Parity`",
        "   - Compare local dev sample distribution, slice coverage, runtime/container environment (base image, system libraries/dependencies), and evaluation variance/reproducibility (including repeat-eval rank shifts if present) against online/target test distribution, target delivery runtime, and official scoring protocol.",
        "   - Identify any distortion, under-represented slice, host-vs-container mismatch, or single-run variance risk, and propose concrete eval-harness upgrades.",
        "2. `## 2. Reliability, Failure & Tail-Latency Defenses`",
        "   - Audit online and local failure rates, runtime exceptions, hard timeouts, and monitoring/SLO latency thresholds (citing exact case/task IDs, failure causes, and durations from the evidence).",
        "   - Propose concrete hard per-case time budgets, graceful timeout cutoffs, best-so-far/last-valid fallback delivery, and fault-isolation defenses.",
        "3. `## 3. Platform Capabilities & Architecture Ceilings`",
        "   - Cross-check available hardware/accelerators, model/API capability catalogs, concurrency/parallelism options, and toolchain/modalities against the current system-under-test architecture (execution loop, model routing, serial vs parallel bottlenecks, missing generation/verification tools).",
        "   - Identify unutilized high-leverage capabilities and structural ceilings.",
        "4. `## 4. Prioritized Human-Approved Actions (P0 / P1 / P2)`",
        "   - Present a crisp prioritized pre-next-round action list grouped into `P0`, `P1`, and `P2`.",
        "   - For every item, state: target layer, concrete action, expected impact, exact evidence citations, and explicit human-approval status (`需人类审批后在下一轮前落地`).",
        "",
        f"Verify `len(open('ROUND_UPGRADE_PROPOSAL.md','rb').read()) <= {proposal_max_bytes}` before returning the structured JSON.",
    ])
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
    extra_evidence_files: list[Path] | None = None,
    darvin_context_files: list[Path] | None = None,
) -> str:
    extra_lines = _format_extra_evidence_lines(extra_evidence_files)
    darvin_lines = _format_extra_evidence_lines(darvin_context_files)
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
    ]
    if extra_lines:
        lines.append("- Extra read-only evidence files:")
        lines.extend(extra_lines)
    if darvin_lines:
        lines.append("- Round metadata & summary files:")
        lines.extend(darvin_lines)
    lines.extend([
        "",
        "## Hard Boundaries (Enforced by Immutable L3 `tcb_gate.py`)",
        f"- Working isolated Git worktree: `{worktree_dir}` (`scope={scope}`)",
        "- Read `USYS_PROPOSAL_BRIEF.md` in your workspace for exact L1/L2/L3 mutable file lists.",
        "- NEVER modify L3 TCB files (`tcb_gate.py`, `director_budget.py`, `score_dev.py`, `delivery_validate.py`, `policy.py`, `namespace.py`, registries, `.env`).",
        "- NEVER edit `main`, NEVER run `git push`, NEVER add speculative flags/frameworks for non-occurring issues.",
        "- Any code fix MUST include a minimal regression unit test under `tests/` and pass unit tests before returning.",
        "- Your sandbox `PYTHONPATH` is pre-pinned to this candidate repository (override-safe against `.venv` editable paths) and `git status` / `git diff` work natively inside this self-contained clone.",
        "- For **Global P** (`skills/rsi-agent-competition-u3/SKILL.md`): keep strictly `< 3072` UTF-8 bytes and 100% domain-general.",
        "- For **Global M**: NEVER overwrite live `memory/competition/INDEX.md`; if a genuinely cross-competition ACE refinement is warranted, write the proposed file to `PROPOSED_GLOBAL_M_INDEX.md` in the worktree (`<= 14800` UTF-8 bytes) and set `global_m_proposed: true`.",
        f"- **Zero single-competition leakage** in Global P/M: forbidden domain tokens include `{', '.join(competition_terms[:16])}`.",
        "",
        "If no real generic bug or cross-competition meta-law warrants a PR, leave all tracked files untouched and return `pr_needed: false`.",
    ])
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
    "PREFLIGHT.json",
    "director.stderr.log",
})

_PRIVATE_RO_SUBSTRINGS = (
    "private-truth",
    "private_truth",
    "dev-truth",
    "dev_truth",
    "host-private",
    "host_private",
    "private-holdout",
    "private_holdout",
    "secret",
    "cookie",
)
_PRIVATE_RO_EXACT_NAMES = frozenset({"private", "secrets", "credentials", "cookies"})
_SENSITIVE_RO_FILENAMES = frozenset({"auth.json", "host_env.json", ".env"})


def _is_private_path_component(name: str) -> bool:
    low = str(name or "").strip().lower()
    if not low:
        return False
    if low in _PRIVATE_RO_EXACT_NAMES or low in _SENSITIVE_RO_FILENAMES:
        return True
    if low.endswith(".env") or low.endswith(".key") or low.endswith(".pem"):
        return True
    if low.startswith("values") and (low.endswith(".yaml") or low.endswith(".yml")):
        return True
    if low.startswith("host_env") and low.endswith(".json"):
        return True
    return any(tok in low for tok in _PRIVATE_RO_SUBSTRINGS)


def _is_private_path(p: Path) -> bool:
    return any(_is_private_path_component(part) for part in p.parts)


def _collect_authorized_round_roots(run_root: Path) -> list[Path]:
    """Return authorized round root directories for a run root (itself + Darvin parent round dir if present)."""
    rr = Path(run_root).resolve()
    roots: list[Path] = []
    for cand_dir in (rr, rr.parent):
        if cand_dir.is_dir() and (
            (cand_dir / "DARVIN_CASE.json").is_file()
            or (cand_dir / "ROUND.json").is_file()
            or (cand_dir / "RULES_SNAPSHOT.json").is_file()
        ):
            if cand_dir not in roots:
                roots.append(cand_dir)
    if rr.is_dir() and rr not in roots:
        roots.append(rr)
    return roots


def _is_allowlisted_host_only_summary(
    p: Path,
    *,
    authorized_round_roots: list[Path] | None = None,
    forbidden_roots: list[Path] | None = None,
) -> bool:
    """Allow strictly sanitized `<round_root>/host-only/repeat*/SUMMARY.md` files when not blocked by forbidden_roots.

    Explicit `forbidden_roots`, private path checks, and round-root containment ALWAYS take precedence.
    """
    raw_p = Path(p)
    if _is_private_path(raw_p):
        return False
    try:
        rp = raw_p.resolve()
    except OSError:
        return False
    if not rp.is_file() or _is_private_path(rp):
        return False
    forbidden = [Path(fb).resolve() for fb in (forbidden_roots or [])]
    if _conflicts_with_forbidden(rp, forbidden):
        return False
    if authorized_round_roots is not None:
        auth = [Path(ar).resolve() for ar in authorized_round_roots]
        if not any(rp.is_relative_to(ar) for ar in auth):
            return False
    return (
        rp.name == "SUMMARY.md"
        and rp.parent.name.lower().startswith("repeat")
        and rp.parent.parent.name == "host-only"
    )


def _collect_darvin_round_ro_paths(
    run_root: Path,
    workspace: Path,
    *,
    forbidden_roots: list[Path] | None = None,
) -> list[Path]:
    """Collect explicitly allowlisted non-private Darvin metadata & summary files inside authorized round roots.

    Explicit `forbidden_roots`, private/sensitive checks, and round-root containment ALWAYS take precedence.
    """
    rr = Path(run_root).resolve()
    ws = Path(workspace).resolve()
    forbidden = [Path(fb).resolve() for fb in (forbidden_roots or [])]
    round_dirs = [
        cand_dir
        for cand_dir in (rr, rr.parent)
        if cand_dir.is_dir()
        and (
            (cand_dir / "DARVIN_CASE.json").is_file()
            or (cand_dir / "ROUND.json").is_file()
            or (cand_dir / "RULES_SNAPSHOT.json").is_file()
        )
    ]
    if not round_dirs:
        return []

    candidates: list[Path] = []
    for rd in round_dirs:
        for rel in (
            "RULES_SNAPSHOT.json",
            "ROUND.json",
            "DARVIN_CASE.json",
            "HOST_CONTRACT.json",
            "input/dev/DEV_CASES.json",
        ):
            p = rd / rel
            if p.is_file():
                candidates.append(p)
        ledger_dir = rd / "ledger"
        if ledger_dir.is_dir():
            for p in sorted(ledger_dir.glob("SUBMISSION_RECEIPT_*.json")):
                if p.is_file():
                    candidates.append(p)
        host_only_dir = rd / "host-only"
        if host_only_dir.is_dir():
            for p in sorted(host_only_dir.glob("repeat*/SUMMARY.md")):
                if _is_allowlisted_host_only_summary(
                    p,
                    authorized_round_roots=round_dirs,
                    forbidden_roots=forbidden,
                ):
                    candidates.append(p)

    safe: list[Path] = []
    seen: set[Path] = set()
    for p in candidates:
        if _is_private_path(p):
            continue
        try:
            rp = p.resolve()
        except OSError:
            continue
        if rp in seen or not rp.is_file():
            continue
        if _is_private_path(rp):
            continue
        if not any(rp.is_relative_to(rd) for rd in round_dirs):
            continue
        if _conflicts_with_forbidden(rp, forbidden):
            continue
        if rp == ws or rp.is_relative_to(ws) or ws.is_relative_to(rp):
            continue
        seen.add(rp)
        safe.append(rp)
    return safe


def _collect_safe_extra_evidence_paths(
    extra_evidence_paths: list[Path] | None,
    workspace: Path | None = None,
    forbidden_roots: list[Path] | None = None,
) -> tuple[list[Path], list[str]]:
    """Validate `--extra-evidence` paths against private/sensitive/forbidden boundaries (forbidden ALWAYS wins).

    Directories are recursively scanned so sensitive/forbidden descendants or symlinks NEVER leak into mounts.
    """
    entries: list[Path] = []
    mounts: list[str] = []
    seen_entries: set[Path] = set()
    seen_mounts: set[str] = set()
    ws = Path(workspace).resolve() if workspace is not None else None
    forbidden = [Path(fb).resolve() for fb in (forbidden_roots or [])]

    for raw in (extra_evidence_paths or []):
        raw_p = Path(raw)
        if _is_private_path(raw_p):
            continue
        try:
            rp = raw_p.resolve()
        except OSError:
            continue
        if not rp.exists() or rp in seen_entries:
            continue
        if _is_private_path(rp) or _conflicts_with_forbidden(rp, forbidden):
            continue
        if ws is not None and (rp == ws or rp.is_relative_to(ws) or ws.is_relative_to(rp)):
            if rp.is_dir():
                expanded = _expand_clean_ro_subtrees(rp, ws, forbidden)
                for m in expanded:
                    if m not in seen_mounts:
                        seen_mounts.add(m)
                        mounts.append(m)
            continue
        if rp.is_file():
            seen_entries.add(rp)
            entries.append(rp)
            s = str(rp)
            if s not in seen_mounts:
                seen_mounts.add(s)
                mounts.append(s)
        elif rp.is_dir():
            expanded = _expand_clean_ro_subtrees(rp, ws, forbidden)
            if not expanded:
                continue
            for m in expanded:
                mp = Path(m)
                if mp not in seen_entries:
                    seen_entries.add(mp)
                    entries.append(mp)
                if m not in seen_mounts:
                    seen_mounts.add(m)
                    mounts.append(m)
    return entries, mounts


def _collect_safe_extra_grounding_files(
    safe_extra_entries: list[Path] | None,
    forbidden_roots: list[Path] | None = None,
) -> list[Path]:
    """Expand verified safe extra-evidence entries into concrete safe regular files for grounding."""
    forbidden = [Path(fb).resolve() for fb in (forbidden_roots or [])]
    files: list[Path] = []
    seen: set[Path] = set()
    for entry in (safe_extra_entries or []):
        p = Path(entry).resolve()
        if _is_private_path(p) or _conflicts_with_forbidden(p, forbidden):
            continue
        if p.is_file():
            if p not in seen:
                seen.add(p)
                files.append(p)
        elif p.is_dir():
            for dp, dns, fns in os.walk(p, followlinks=False):
                dp_p = Path(dp)
                # Prune private/forbidden subdirs in-place
                kept_dirs: list[str] = []
                for dn in sorted(dns):
                    cd = dp_p / dn
                    if _is_private_path_component(dn):
                        continue
                    try:
                        cd_res = cd.resolve()
                    except OSError:
                        continue
                    if _is_private_path(cd_res) or _conflicts_with_forbidden(cd_res, forbidden):
                        continue
                    if cd.is_symlink():
                        continue
                    kept_dirs.append(dn)
                dns[:] = kept_dirs
                for fn in sorted(fns):
                    cf = dp_p / fn
                    if _is_private_path_component(fn):
                        continue
                    try:
                        cf_res = cf.resolve()
                    except OSError:
                        continue
                    if not cf_res.is_file() or _is_private_path(cf_res) or _conflicts_with_forbidden(cf_res, forbidden):
                        continue
                    if cf_res not in seen:
                        seen.add(cf_res)
                        files.append(cf_res)
    return files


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
        cfg_paths = [
            root / "LAUNCH_CONFIG.json",
            root / "run" / "CONFIG.json",
            root / "CONFIG.json",
            root / "DARVIN_CASE.json",
            root.parent / "DARVIN_CASE.json",
        ]
        for cfg_p in cfg_paths:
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
    return False


def _conflicts_with_forbidden(cand: Path, forbidden: list[Path]) -> bool:
    if _is_private_path(cand):
        return True
    for fb in forbidden:
        if cand == fb or cand.is_relative_to(fb) or fb.is_relative_to(cand):
            return True
    return False


def _symlink_target_is_unsafe(link_path: Path, ws_p: Path | None, forbidden: list[Path]) -> bool:
    try:
        target = link_path.resolve(strict=False)
    except OSError:
        return True
    if _is_private_path(target) or _conflicts_with_forbidden(target, forbidden):
        return True
    if ws_p is not None and (target == ws_p or ws_p.is_relative_to(target) or target.is_relative_to(ws_p)):
        return True
    return False


def _expand_clean_ro_subtrees(
    root_dir: Path,
    workspace: Path | None,
    forbidden: list[Path],
) -> list[str]:
    """Return clean RO mount path(s) for `root_dir`, recursively excluding any sensitive/forbidden descendant or symlink.

    If `root_dir` has zero sensitive/forbidden/workspace-conflicting descendants, returns `[str(root_dir)]` directly.
    Otherwise, expands only dirty ancestor directories so clean subtrees stay single mounts while sensitive files
    (e.g. `VALUES*.yaml`, `auth.json`, `*.env`, `host_env*.json`, private symlinks) are NEVER bind-mounted.
    """
    root_res = Path(root_dir).resolve()
    ws_p = Path(workspace).resolve() if workspace is not None else None
    if not root_res.is_dir():
        return []
    if _is_private_path(root_res) or any(root_res == fb or root_res.is_relative_to(fb) for fb in forbidden):
        return []

    dirty_dirs: set[Path] = set()

    def _mark_dirty(dir_p: Path) -> None:
        cur = dir_p
        while True:
            if cur in dirty_dirs:
                break
            dirty_dirs.add(cur)
            if cur == root_res or cur.parent == cur:
                break
            cur = cur.parent

    for dp, dns, fns in os.walk(root_res, followlinks=False):
        dp_p = Path(dp)
        kept_dns: list[str] = []
        for dn in dns:
            child = dp_p / dn
            if _is_private_path_component(dn):
                _mark_dirty(dp_p)
                continue
            if child.is_symlink():
                # Never blindly bind-mount a directory containing directory symlinks without checking their target
                if _symlink_target_is_unsafe(child, ws_p, forbidden):
                    _mark_dirty(dp_p)
                    continue
                target_d = child.resolve(strict=False)
                if target_d.is_dir():
                    # Symlinked dir could point to a subtree with sensitive files: mark parent dirty so target is checked
                    _mark_dirty(dp_p)
                continue
            if any(child == fb or child.is_relative_to(fb) or fb.is_relative_to(child) for fb in forbidden):
                _mark_dirty(dp_p)
                if not any(child == fb or child.is_relative_to(fb) for fb in forbidden):
                    kept_dns.append(dn)
                continue
            if ws_p is not None and (child == ws_p or child.is_relative_to(ws_p) or ws_p.is_relative_to(child)):
                _mark_dirty(dp_p)
                if ws_p.is_relative_to(child) and child != ws_p:
                    kept_dns.append(dn)
                continue
            kept_dns.append(dn)
        dns[:] = kept_dns

        for fn in fns:
            child = dp_p / fn
            if _is_private_path_component(fn):
                _mark_dirty(dp_p)
                continue
            if child.is_symlink():
                if _symlink_target_is_unsafe(child, ws_p, forbidden):
                    _mark_dirty(dp_p)
                continue
            if any(child == fb or child.is_relative_to(fb) for fb in forbidden):
                _mark_dirty(dp_p)
                continue
            if ws_p is not None and (child == ws_p or child.is_relative_to(ws_p)):
                _mark_dirty(dp_p)
                continue

    if root_res not in dirty_dirs:
        return [str(root_res)]

    mounts: list[str] = []

    def _collect(cur_dir: Path) -> None:
        if cur_dir not in dirty_dirs:
            mounts.append(str(cur_dir))
            return
        try:
            children = sorted(cur_dir.iterdir())
        except OSError:
            return
        for child in children:
            if _is_private_path_component(child.name):
                continue
            if child.is_symlink():
                if _symlink_target_is_unsafe(child, ws_p, forbidden):
                    continue
                target = child.resolve(strict=False)
                if not target.exists():
                    continue
                if target.is_dir():
                    # Expand symlinked dir safely instead of blindly exposing its descendants
                    mounts.extend(_expand_clean_ro_subtrees(target, ws_p, forbidden))
                else:
                    mounts.append(str(target))
                continue
            if any(child == fb or child.is_relative_to(fb) for fb in forbidden):
                continue
            if ws_p is not None and (child == ws_p or child.is_relative_to(ws_p)):
                continue
            if child.is_dir():
                _collect(child)
            else:
                mounts.append(str(child))

    _collect(root_res)
    return list(dict.fromkeys(mounts))


def _expand_non_ancestor_ro_paths(
    raw_ro: str | Path,
    workspace: Path,
    *,
    forbidden_roots: list[Path] | None = None,
    scan_descendants: bool = True,
) -> list[str]:
    """Return safe read-only mount path(s) for `raw_ro` without exposing private truth, sensitive files, or workspace ancestors.

    Always expands run containers (current, historical, or cross-wave) into allowlisted safe evidence
    children (`run/`, `prior-art/`, `run-meta/`, `gpu-evidence/`, `*-docs/`, `LAUNCH_CONFIG.json`, etc.)
    and recursively excludes any sensitive/forbidden descendants (`VALUES*.yaml`, `auth.json`, `*.env`,
    `host_env*.json`, private symlinks, `forbidden_symlink_roots`, and workspace ancestors).
    """
    raw_p = Path(raw_ro)
    if scan_descendants and _is_private_path(raw_p):
        return []
    try:
        ro_p = raw_p.resolve()
    except OSError:
        return []
    ws_p = Path(workspace).resolve()
    if ws_p == ro_p or not ro_p.exists():
        return []
    forbidden = [Path(fb).resolve() for fb in (forbidden_roots or [])]
    for fb in _collect_forbidden_ro_roots(ro_p):
        if fb not in forbidden:
            forbidden.append(fb)
    if _is_private_path(ro_p) or any(ro_p == fb or ro_p.is_relative_to(fb) for fb in forbidden):
        return []

    if ro_p.is_file():
        return [] if (ro_p == ws_p or ro_p.is_relative_to(ws_p)) else [str(ro_p)]

    is_run_container = _is_run_container_dir(ro_p)
    contains_forbidden = any(fb.is_relative_to(ro_p) for fb in forbidden)
    if not is_run_container:
        if scan_descendants or ws_p.is_relative_to(ro_p) or contains_forbidden:
            return _expand_clean_ro_subtrees(ro_p, ws_p, forbidden)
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
        if scan_descendants and child_res.is_dir():
            expanded.extend(_expand_clean_ro_subtrees(child_res, ws_p, forbidden))
        else:
            expanded.append(str(child_res))
    return list(dict.fromkeys(expanded))


def _write_candidate_agent_shim(shim: Path, agent_root: Path, memory_root: Path) -> None:
    """Create a candidate-pinned import shim overriding any editable venv installs in dual-repo `rsi-lab`.

    Pins `rsi_agent` (to `integrations/kaggle-auto`), `rsi_agent.methods` (to `skills`),
    `rsi_agent.memory` (to `memory_root`), and `rsi_skills` (to `agent_root / 'rsi-skills'`)
    via a highest-priority `MetaPathFinder` so both module imports and `importlib.resources.files()`
    resolve strictly inside the candidate worktree.
    """
    ka_dir = (agent_root / "integrations" / "kaggle-auto").resolve()
    skills_dir = (agent_root / "skills").resolve()
    mem_dir = memory_root.resolve()
    rsi_skills_dir = (agent_root / "rsi-skills").resolve()
    has_rsi_skills = (rsi_skills_dir / "__init__.py").is_file()

    pkg_roots_lines = [
        f"    'rsi_agent.methods': pathlib.Path({str(skills_dir)!r}),",
        f"    'rsi_agent.memory': pathlib.Path({str(mem_dir)!r}),",
    ]
    if has_rsi_skills:
        pkg_roots_lines.append(f"    'rsi_skills': pathlib.Path({str(rsi_skills_dir)!r}),")

    finder_src = (
        "import importlib.abc, importlib.machinery, importlib.util, pathlib, sys\n\n"
        "_PACKAGE_ROOTS = {\n"
        + "\n".join(pkg_roots_lines)
        + "\n}\n\n"
        "class _DirResourceReader:\n"
        "    def __init__(self, root: pathlib.Path):\n"
        "        self._root = root\n"
        "    def files(self):\n"
        "        return self._root\n\n"
        "class _DirPackageLoader(importlib.abc.Loader):\n"
        "    def __init__(self, root: pathlib.Path):\n"
        "        self._root = root\n"
        "    def create_module(self, spec):\n"
        "        return None\n"
        "    def exec_module(self, module):\n"
        "        module.__path__ = [str(self._root)]\n"
        "    def get_resource_reader(self, fullname):\n"
        "        return _DirResourceReader(self._root)\n\n"
        "class _CandidatePackageFinder(importlib.abc.MetaPathFinder):\n"
        "    def find_spec(self, fullname, path, target=None):\n"
        "        for prefix, root in _PACKAGE_ROOTS.items():\n"
        "            if not root.is_dir():\n"
        "                continue\n"
        "            if fullname == prefix:\n"
        "                init_py = root / '__init__.py'\n"
        "                if init_py.is_file():\n"
        "                    return importlib.util.spec_from_file_location(\n"
        "                        fullname, str(init_py), submodule_search_locations=[str(root)]\n"
        "                    )\n"
        "                spec = importlib.machinery.ModuleSpec(fullname, _DirPackageLoader(root), is_package=True)\n"
        "                spec.submodule_search_locations = [str(root)]\n"
        "                return spec\n"
        "            if fullname.startswith(prefix + '.'):\n"
        "                rel = fullname[len(prefix) + 1:].split('.')\n"
        "                base = root.joinpath(*rel)\n"
        "                init_py = base / '__init__.py'\n"
        "                if init_py.is_file():\n"
        "                    return importlib.util.spec_from_file_location(\n"
        "                        fullname, str(init_py), submodule_search_locations=[str(base)]\n"
        "                    )\n"
        "                mod_py = base.with_suffix('.py')\n"
        "                if mod_py.is_file():\n"
        "                    return importlib.util.spec_from_file_location(fullname, str(mod_py))\n"
        "        return None\n\n"
        "def install():\n"
        "    for f in list(sys.meta_path):\n"
        "        if type(f).__name__ == '_CandidatePackageFinder':\n"
        "            sys.meta_path.remove(f)\n"
        "    sys.meta_path.insert(0, _CandidatePackageFinder())\n"
    )
    shim.mkdir(parents=True, exist_ok=True)
    (shim / "_rsi_candidate_finder.py").write_text(finder_src, encoding="utf-8")

    pkg = shim / "rsi_agent"
    pkg.mkdir(parents=True, exist_ok=True)
    (pkg / "__init__.py").write_text(
        "import _rsi_candidate_finder\n"
        "_rsi_candidate_finder.install()\n"
        f"__path__ = [{str(ka_dir)!r}]\n",
        encoding="utf-8",
    )

    if has_rsi_skills:
        rs_pkg = shim / "rsi_skills"
        rs_pkg.mkdir(parents=True, exist_ok=True)
        (rs_pkg / "__init__.py").write_text(
            "import importlib, sys, _rsi_candidate_finder\n"
            "_rsi_candidate_finder.install()\n"
            "sys.modules.pop('rsi_skills', None)\n"
            "_real = importlib.import_module('rsi_skills')\n"
            "globals().update(_real.__dict__)\n"
            "sys.modules['rsi_skills'] = _real\n",
            encoding="utf-8",
        )


def _prepare_worktree_python_shim(
    shim_dir: Path,
    worktree_dir: Path,
    repo_root: Path,
    *,
    allowed_parent: Path | None = None,
) -> list[str]:
    """Create a candidate-pinned PYTHONPATH shim + sitecustomize.py isolating Track A/C from main-repo `.venv` editable `.pth` files.

    Adapts to `rsi-lab` dual-repo layout (`rsi-system-agent` or `rsi-research-host`) and refuses symlinks along
    `shim_dir` (never follows a symlink into an external directory before `rmtree`).
    """
    raw_shim = Path(shim_dir)
    if raw_shim.is_symlink():
        raise ValueError(f"Refusing symlink shim_dir path: {raw_shim}")
    if allowed_parent is not None:
        raw_parent = Path(allowed_parent)
        if raw_parent.is_symlink():
            raise ValueError(f"Refusing symlink allowed_parent path: {raw_parent}")
        parent_res = raw_parent.resolve()
        # Check every component between raw_shim and parent_res for symlinks before resolving/removing
        cur = raw_shim
        while True:
            if cur.is_symlink():
                raise ValueError(f"Refusing symlink path component in shim_dir: {cur}")
            if cur.parent == cur:
                break
            try:
                if cur.resolve(strict=False) == parent_res:
                    break
            except OSError:
                break
            cur = cur.parent
        shim_target = raw_shim.resolve(strict=False)
        if shim_target == parent_res or not shim_target.is_relative_to(parent_res):
            raise ValueError(f"shim_dir {shim_target} must reside strictly inside allowed_parent {parent_res}")
    else:
        shim_target = raw_shim.resolve(strict=False)

    wt = Path(worktree_dir).resolve()
    repo = Path(repo_root).resolve()
    if raw_shim.exists():
        if raw_shim.is_symlink():
            raise ValueError(f"Refusing to remove symlink shim_dir: {raw_shim}")
        shutil.rmtree(raw_shim)
    raw_shim.mkdir(parents=True, exist_ok=True)
    shim_dir = raw_shim.resolve()

    pp_parts: list[str] = [str(shim_dir)]
    has_agent_shim = False
    has_rsi_skills = False
    if (wt / "integrations" / "kaggle-auto").is_dir():
        _write_candidate_agent_shim(shim_dir, wt, wt / "memory")
        has_agent_shim = True
        has_rsi_skills = (wt / "rsi-skills" / "__init__.py").is_file()
        ka = (wt / "integrations" / "kaggle-auto").resolve()
        for p in (ka, wt):
            if str(p) not in pp_parts:
                pp_parts.append(str(p))

    if (wt / "src").is_dir():
        hs = (wt / "src").resolve()
        if str(hs) not in pp_parts:
            pp_parts.append(str(hs))
    if str(wt) not in pp_parts:
        pp_parts.append(str(wt))

    strip_prefixes = ["__editable___rsi_agent", "__editable___rsi_research_host", "__editable___rsi_ml"]
    if has_rsi_skills:
        strip_prefixes.append("__editable___rsi_skills")

    sitecust = (
        "import os, pathlib, sys\n\n"
        f"_SHIM_DIR = pathlib.Path({str(shim_dir)!r}).resolve()\n"
        f"_WT = pathlib.Path({str(wt)!r}).resolve()\n"
        f"_REPO = pathlib.Path({str(repo)!r}).resolve()\n"
        f"_PINNED = {pp_parts!r}\n\n"
        "_pp_entries = [p for p in os.environ.get('PYTHONPATH', '').split(os.pathsep) if p]\n"
        "_has_caller_prefix = False\n"
        "for _e in _pp_entries:\n"
        "    try:\n"
        "        if pathlib.Path(_e).resolve() == _SHIM_DIR:\n"
        "            break\n"
        "    except OSError:\n"
        "        pass\n"
        "    _has_caller_prefix = True\n"
        "    break\n\n"
        "sys.meta_path[:] = [\n"
        "    f for f in sys.meta_path\n"
        f"    if not str(getattr(f, '__module__', '')).startswith({tuple(strip_prefixes)!r})\n"
        "]\n"
    )
    if has_agent_shim:
        sitecust += (
            "if not _has_caller_prefix:\n"
            "    try:\n"
            "        import _rsi_candidate_finder\n"
            "        _rsi_candidate_finder.install()\n"
            "    except Exception:\n"
            "        pass\n"
        )
    sitecust += (
        "def _is_stale_main_repo_path(entry: str) -> bool:\n"
        "    if not entry:\n"
        "        return False\n"
        "    try:\n"
        "        rp = pathlib.Path(entry).resolve()\n"
        "    except OSError:\n"
        "        return False\n"
        "    if rp == _WT or rp.is_relative_to(_WT):\n"
        "        return False\n"
        "    if rp == _REPO or rp.is_relative_to(_REPO):\n"
        "        venv_root = _REPO / '.venv'\n"
        "        if rp == venv_root or rp.is_relative_to(venv_root):\n"
        "            return False\n"
        + (
            ""
            if has_rsi_skills
            else (
                "        skills_root = _REPO / 'rsi-skills'\n"
                "        if rp == skills_root or rp.is_relative_to(skills_root):\n"
                "            return False\n"
            )
        )
        + "        return True\n"
        "    return False\n\n"
        "_cleaned = [p for p in sys.path if not _is_stale_main_repo_path(p)]\n"
        "if not _has_caller_prefix:\n"
        "    for _p in reversed(_PINNED):\n"
        "        if _p in _cleaned:\n"
        "            _cleaned.remove(_p)\n"
        "        _cleaned.insert(0, _p)\n"
        "sys.path[:] = _cleaned\n"
    )
    (shim_dir / "sitecustomize.py").write_text(sitecust, encoding="utf-8")
    return pp_parts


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
    extra_env: dict[str, str] | None = None,
    forbidden_roots: list[Path] | None = None,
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
    if extra_env:
        native_cfg["extra_env"] = {str(k): str(v) for k, v in extra_env.items() if v is not None}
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
    for fb_in in (forbidden_roots or []):
        try:
            fb_res = Path(fb_in).resolve()
        except OSError:
            continue
        if fb_res not in forbidden_all:
            forbidden_all.append(fb_res)
    for raw_ro in readonly_paths:
        for fb in _collect_forbidden_ro_roots(Path(raw_ro).resolve()):
            if fb not in forbidden_all:
                forbidden_all.append(fb)
    readonly_all: list[str] = []
    seen_ro: set[str] = set()
    for raw_ro in readonly_paths:
        for expanded_ro in _expand_non_ancestor_ro_paths(raw_ro, workspace, forbidden_roots=forbidden_all, scan_descendants=True):
            if expanded_ro not in seen_ro:
                seen_ro.add(expanded_ro)
                readonly_all.append(expanded_ro)
    for raw_py in extra_py_ro:
        for expanded_py in _expand_non_ancestor_ro_paths(raw_py, workspace, forbidden_roots=forbidden_all, scan_descendants=False):
            if expanded_py not in seen_ro:
                seen_ro.add(expanded_py)
                readonly_all.append(expanded_py)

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


def _record_subscription_usage_from_evidence(
    budget: Any,
    owner: str,
    model_name: str,
    evidence_dir: Path,
) -> int:
    """Backfill `COST.json` from Codex subscription `events.jsonl` (`turn.completed.usage`) or `EXIT.json`."""
    if budget is None or not hasattr(budget, "record_external_usage"):
        return 0
    ev_dir = Path(evidence_dir)
    recorded = 0
    events_path = ev_dir / "events.jsonl"
    exit_doc = _safe_read_json(ev_dir / "EXIT.json") or {}
    turn_secs = float(exit_doc.get("seconds") or 0.0) if isinstance(exit_doc, dict) else 0.0
    ended = time.time()
    started = max(0.0, ended - turn_secs)

    turn_usages: list[dict[str, Any]] = []
    if events_path.is_file():
        for line in events_path.read_text(encoding="utf-8", errors="replace").splitlines():
            if not line.strip():
                continue
            try:
                ev = json.loads(line)
            except Exception:
                continue
            if isinstance(ev, dict) and ev.get("type") == "turn.completed" and isinstance(ev.get("usage"), dict):
                turn_usages.append(ev["usage"])

    if turn_usages:
        for u in turn_usages:
            if budget.record_external_usage(
                owner,
                model_name,
                u,
                upstream="codex_subscription",
                started_epoch=started,
                ended_epoch=ended,
            ):
                recorded += 1
        if recorded > 0:
            return recorded

    if isinstance(exit_doc, dict) and isinstance(exit_doc.get("usage"), dict):
        if budget.record_external_usage(
            owner,
            model_name,
            exit_doc["usage"],
            upstream="codex_subscription",
            started_epoch=started,
            ended_epoch=ended,
        ):
            recorded += 1
    return recorded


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
    if (worktree_dir / ".git").is_dir():
        # Self-contained isolated clone: never mutate host repo_root
        shutil.rmtree(worktree_dir, ignore_errors=True)
        return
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

    if mode not in ("tree-only", "pr-only", "proposal-only", "full"):
        raise ValueError(f"Unknown mode {mode!r}; expected 'tree-only', 'pr-only', 'proposal-only', or 'full'")

    if tree_path is not None and Path(tree_path).is_symlink():
        raise ValueError(f"Refusing symlink tree_path: {tree_path}")

    run_roots = [Path(r).resolve() for r in run_roots]
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    repo_root = Path(repo_root).resolve() if repo_root else _KA_DIR.parents[1]
    tag = proposal_id or f"u-auto-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}"
    wave_dir = out_dir / "wave-pack"

    # Step 1a: Discover earlier historical trajectories of the SAME competition first so forbidden_roots
    # covers both current and earlier runs before filtering extra evidence or building wave-pack/grounding.
    comp_name = (competition or "").strip().lower()
    if not comp_name:
        for rr in run_roots:
            comp_name = _infer_run_competition(rr)
            if comp_name:
                break
    earlier_runs: list[Path] = []
    earlier_index: dict[str, Any] | None = None
    is_darvin_comp = bool(comp_name and comp_name.startswith("darvin-"))
    if include_earlier_runs and mode in ("tree-only", "proposal-only", "full") and comp_name and (tree_path is not None or mode == "proposal-only"):
        earlier_runs = discover_competition_runs(
            comp_name,
            search_roots=history_roots,
            exclude_runs=run_roots,
        )
        if earlier_runs:
            earlier_index = build_earlier_trajectories_index(earlier_runs, out_dir / "earlier-index")

    all_forbidden_ro: list[Path] = []
    for rr in [*run_roots, *earlier_runs]:
        for fb in _collect_forbidden_ro_roots(rr):
            if fb not in all_forbidden_ro:
                all_forbidden_ro.append(fb)

    safe_extra_entries, _ = _collect_safe_extra_evidence_paths(
        extra_evidence_paths,
        workspace=None,
        forbidden_roots=all_forbidden_ro,
    )
    safe_extra_grounding_files = _collect_safe_extra_grounding_files(
        safe_extra_entries,
        forbidden_roots=all_forbidden_ro,
    )

    # Step 1b: Deterministic Wave-Pack (strictly current round so Generic PR Auditor never flags fixed ancient bugs)
    wave_res = u_sys.build_wave_pack(
        run_roots,
        wave_dir,
        sched_files=[Path(s) for s in (sched_files or [])],
        extra_evidence_paths=safe_extra_entries,
    )

    lineage_ledger: dict[str, Any] | None = None
    lineage_ledger_path: Path | None = None
    if mode in ("tree-only", "proposal-only", "full"):
        prior_sibling_ledger = (
            Path(tree_path).resolve().parent / "LINEAGE_LEDGER.json"
            if tree_path is not None
            else None
        )
        # In proposal-only or dry-run mode, NEVER write outside out_dir (seed read-only if prior ledger exists).
        if mode in ("tree-only", "full") and tree_path is not None and not dry_run_no_apply_tree:
            lineage_ledger_path = Path(tree_path).resolve().parent / "LINEAGE_LEDGER.json"
            seed_ledger = None
        else:
            lineage_ledger_path = out_dir / "LINEAGE_LEDGER.json"
            seed_ledger = prior_sibling_ledger if (prior_sibling_ledger and prior_sibling_ledger.is_file()) else None
        lineage_ledger = build_lineage_ledger(
            [*earlier_runs, *run_roots],
            lineage_ledger_path,
            seed_ledger_path=seed_ledger,
        )

    grounding = extract_grounding_facts(
        [*earlier_runs, *run_roots],
        prior_tree_path=tree_path,
        extra_evidence_paths=[
            wave_dir / "CV_LB_CALIBRATION.json",
            wave_dir / "DIAGNOSIS.json",
            *([Path(earlier_index["json_path"])] if earlier_index else []),
            *safe_extra_grounding_files,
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
        extra_env: dict[str, str] | None = None,
    ) -> tuple[int, dict[str, Any] | None]:
        if turn_runner is not None:
            kwargs: dict[str, Any] = {
                "owner": owner,
                "workspace": workspace,
                "evidence": evidence,
                "prompt": prompt,
                "schema": schema,
                "output_path": output_path,
                "readonly_paths": readonly_paths,
                "tools_str": tools_str,
            }
            try:
                sig = inspect.signature(turn_runner)
                if "extra_env" in sig.parameters or any(
                    p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
                ):
                    kwargs["extra_env"] = extra_env
            except (TypeError, ValueError):
                pass
            return turn_runner(**kwargs)
        assert budget is not None
        budget.owner_models[owner] = model_cfg
        budget.owner_phases[owner] = "u_postmortem"
        budget.owner_deadlines[owner] = deadline_epoch
        budget.owner_workspaces[owner] = str(workspace)
        rc_turn, parsed_turn = _invoke_native_u_turn(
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
            extra_env=extra_env,
            forbidden_roots=all_forbidden_ro,
        )
        if model_cfg.get("auth_mode") == "chatgpt":
            _record_subscription_usage_from_evidence(budget, owner, model_cfg["name"], evidence)
        return rc_turn, parsed_turn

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
        "lineage_ledger": lineage_ledger,
        "wave_pack_dir": str(wave_dir),
        "wave_findings": wave_res.get("findings") or [],
        "track_b_tree": None,
        "track_d_proposal": None,
        "track_ac_pr": None,
        "started_utc": datetime.now(timezone.utc).isoformat(),
    }

    try:
        # ------------------------------------------------------------------
        # Track B: Auto-Update Competition Trajectory Tree (`<slug>_TREE.md`)
        # ------------------------------------------------------------------
        if mode in ("tree-only", "full") and tree_path is not None:
            raw_tree_p = Path(tree_path)
            if raw_tree_p.is_symlink():
                raise ValueError(f"Refusing symlink tree_path: {raw_tree_p}")
            tree_path = raw_tree_p.resolve()
            tree_ws = out_dir / "tree_ws"
            tree_ws.mkdir(parents=True, exist_ok=True)
            # Always expand run containers into allowlisted safe evidence subpaths (never expose private truth)
            ro_tree: list[str] = [str(wave_dir)]
            darvin_ctx_tree: list[Path] = []
            for r in run_roots:
                ro_tree.extend(_expand_non_ancestor_ro_paths(r, tree_ws, forbidden_roots=all_forbidden_ro))
                for dp in _collect_darvin_round_ro_paths(r, tree_ws, forbidden_roots=all_forbidden_ro):
                    if dp not in darvin_ctx_tree:
                        darvin_ctx_tree.append(dp)
                    ro_tree.append(str(dp))
            for r in earlier_runs[-10:]:
                ro_tree.extend(_expand_non_ancestor_ro_paths(r, tree_ws, forbidden_roots=all_forbidden_ro))
            if earlier_index:
                ro_tree.extend(_expand_non_ancestor_ro_paths(Path(earlier_index["md_path"]).parent, tree_ws, forbidden_roots=all_forbidden_ro))
            if tree_path.is_file() and not tree_path.is_relative_to(tree_ws) and not _is_private_path(tree_path) and not _conflicts_with_forbidden(tree_path, all_forbidden_ro):
                ro_tree.append(str(tree_path))
            if lineage_ledger_path and lineage_ledger_path.is_file() and not lineage_ledger_path.is_relative_to(tree_ws):
                ro_tree.append(str(lineage_ledger_path))
            extra_tree_entries, extra_tree_mounts = _collect_safe_extra_evidence_paths(
                safe_extra_entries,
                workspace=tree_ws,
                forbidden_roots=all_forbidden_ro,
            )
            ro_tree.extend(extra_tree_mounts)
            ro_tree = list(dict.fromkeys(ro_tree))

            validation: dict[str, Any] = {"passed": False, "errors": ["not_run"]}
            tree_return: dict[str, Any] | None = None
            fixed_tree_file = tree_ws / "COMPETITION_TREE.md"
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
                    lineage_ledger_path=lineage_ledger_path,
                    extra_evidence_files=extra_tree_entries,
                    darvin_context_files=darvin_ctx_tree,
                    is_darvin=is_darvin_comp,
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
                cand_tree_file = fixed_tree_file
                tree_path_ok = True
                if ret and ret.get("tree_file"):
                    cand_p = Path(ret["tree_file"])
                    raw_cand = cand_p if cand_p.is_absolute() else (tree_ws / cand_p)
                    if raw_cand.is_symlink() or not raw_cand.resolve(strict=False).is_relative_to(tree_ws.resolve()):
                        tree_path_ok = False
                        repair_errors = [f"Rejected tree_file outside tree_ws or symlink: {ret.get('tree_file')}"]
                    else:
                        cand_tree_file = raw_cand
                if tree_path_ok and rc == 0 and not cand_tree_file.is_symlink() and cand_tree_file.is_file():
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
                elif tree_path_ok:
                    repair_errors = [f"Attempt {attempt} failed (rc={rc}) or did not write COMPETITION_TREE.md"]
            else:
                receipt["track_b_tree"] = {
                    "applied": False,
                    "preserved_prior_tree": tree_path.is_file(),
                    "validation": validation,
                    "agent_return": tree_return,
                }

        # ------------------------------------------------------------------
        # Third Exit (Track D): Read-Only Human-Approved Round Upgrade Proposal
        # ------------------------------------------------------------------
        if mode in ("proposal-only", "full"):
            prop_ws = out_dir / "proposal_ws"
            prop_ws.mkdir(parents=True, exist_ok=True)
            resolved_tree_p: Path | None = None
            if tree_path is not None:
                raw_tp = Path(tree_path)
                if raw_tp.is_symlink():
                    raise ValueError(f"Refusing symlink tree_path: {raw_tp}")
                resolved_tree_p = raw_tp.resolve()
            ro_prop: list[str] = [str(wave_dir)]
            darvin_ctx_prop: list[Path] = []
            for r in run_roots:
                ro_prop.extend(_expand_non_ancestor_ro_paths(r, prop_ws, forbidden_roots=all_forbidden_ro))
                for dp in _collect_darvin_round_ro_paths(r, prop_ws, forbidden_roots=all_forbidden_ro):
                    if dp not in darvin_ctx_prop:
                        darvin_ctx_prop.append(dp)
                    ro_prop.append(str(dp))
            if earlier_index:
                ro_prop.extend(_expand_non_ancestor_ro_paths(Path(earlier_index["md_path"]).parent, prop_ws, forbidden_roots=all_forbidden_ro))
            if resolved_tree_p is not None and resolved_tree_p.is_file() and not resolved_tree_p.is_relative_to(prop_ws) and not _is_private_path(resolved_tree_p) and not _conflicts_with_forbidden(resolved_tree_p, all_forbidden_ro):
                ro_prop.append(str(resolved_tree_p))
            if lineage_ledger_path and lineage_ledger_path.is_file() and not lineage_ledger_path.is_relative_to(prop_ws):
                ro_prop.append(str(lineage_ledger_path))
            extra_prop_entries, extra_prop_mounts = _collect_safe_extra_evidence_paths(
                safe_extra_entries,
                workspace=prop_ws,
                forbidden_roots=all_forbidden_ro,
            )
            ro_prop.extend(extra_prop_mounts)
            ro_prop = list(dict.fromkeys(ro_prop))

            prop_val: dict[str, Any] = {"passed": False, "errors": ["not_run"]}
            prop_return: dict[str, Any] | None = None
            fixed_prop_file = prop_ws / "ROUND_UPGRADE_PROPOSAL.md"
            prop_repair_errors: list[str] | None = None

            for attempt in (1, 2):
                prop_ev = out_dir / "evidence" / f"upgrade_proposal_attempt_{attempt}"
                prop_out_json = prop_ws / f"PROPOSAL_RETURN_{attempt}.json"
                prop_prompt = _build_upgrade_proposal_prompt(
                    wave_pack_dir=wave_dir,
                    run_roots=run_roots,
                    tree_path=resolved_tree_p if (resolved_tree_p and resolved_tree_p.is_file()) else None,
                    lineage_ledger_path=lineage_ledger_path,
                    extra_evidence_files=extra_prop_entries,
                    darvin_context_files=darvin_ctx_prop,
                    proposal_max_bytes=DEFAULT_PROPOSAL_MAX_BYTES,
                    repair_feedback=prop_repair_errors,
                )
                rc_p, ret_p = _run_turn(
                    owner=f"u-upgrade-proposal-{attempt}",
                    workspace=prop_ws,
                    evidence=prop_ev,
                    prompt=prop_prompt,
                    schema=_upgrade_proposal_schema(),
                    output_path=prop_out_json,
                    readonly_paths=ro_prop,
                    tools_str="Read,Edit,Bash",
                )
                prop_return = ret_p
                prop_path_ok = True
                # Strictly confine retrieval to the fixed non-symlink proposal file inside proposal_ws
                if ret_p and ret_p.get("proposal_file"):
                    raw_cp = Path(str(ret_p["proposal_file"]))
                    cand_cp = raw_cp if raw_cp.is_absolute() else (prop_ws / raw_cp)
                    if (
                        cand_cp.is_symlink()
                        or not cand_cp.resolve(strict=False).is_relative_to(prop_ws.resolve())
                        or cand_cp.resolve(strict=False) != fixed_prop_file.resolve(strict=False)
                    ):
                        prop_path_ok = False
                        prop_val = {
                            "passed": False,
                            "bytes": 0,
                            "max_bytes": DEFAULT_PROPOSAL_MAX_BYTES,
                            "errors": [f"Rejected proposal_file outside fixed proposal_ws target or symlink: {ret_p.get('proposal_file')}"],
                        }
                        prop_repair_errors = list(prop_val["errors"])
                if prop_path_ok and fixed_prop_file.is_symlink():
                    prop_path_ok = False
                    prop_val = {
                        "passed": False,
                        "bytes": 0,
                        "max_bytes": DEFAULT_PROPOSAL_MAX_BYTES,
                        "errors": ["Rejected symlink ROUND_UPGRADE_PROPOSAL.md inside proposal_ws"],
                    }
                    prop_repair_errors = list(prop_val["errors"])
                if prop_path_ok and rc_p == 0 and fixed_prop_file.is_file():
                    prop_text = fixed_prop_file.read_text(encoding="utf-8")
                    prop_val = validate_upgrade_proposal(
                        prop_text,
                        agent_return=ret_p if isinstance(ret_p, dict) else None,
                        max_bytes=DEFAULT_PROPOSAL_MAX_BYTES,
                    )
                    if prop_val["passed"]:
                        final_prop_md = out_dir / "ROUND_UPGRADE_PROPOSAL.md"
                        final_prop_md.write_text(prop_text, encoding="utf-8")
                        final_prop_json = out_dir / "ROUND_UPGRADE_PROPOSAL.json"
                        prop_doc = {
                            "schema_version": 1,
                            "proposal_id": tag,
                            "competition": comp_name or None,
                            "requires_human_approval": True,
                            "generated_utc": datetime.now(timezone.utc).isoformat(),
                            "proposal_md": str(final_prop_md),
                            "validation": prop_val,
                            "extra_evidence_files": [str(p) for p in extra_prop_entries],
                            "darvin_context_files": [str(p) for p in darvin_ctx_prop],
                            "agent_return": prop_return,
                        }
                        final_prop_json.write_text(
                            json.dumps(prop_doc, indent=2, ensure_ascii=False) + "\n",
                            encoding="utf-8",
                        )
                        receipt["track_d_proposal"] = {
                            "generated": True,
                            "requires_human_approval": True,
                            "proposal_md": str(final_prop_md),
                            "proposal_json": str(final_prop_json),
                            "validation": prop_val,
                            "agent_return": prop_return,
                        }
                        break
                    prop_repair_errors = list(prop_val["errors"])
                elif prop_path_ok:
                    prop_repair_errors = [f"Attempt {attempt} failed (rc={rc_p}) or did not write ROUND_UPGRADE_PROPOSAL.md"]
            else:
                receipt["track_d_proposal"] = {
                    "generated": False,
                    "requires_human_approval": True,
                    "proposal_md": None,
                    "proposal_json": None,
                    "validation": prop_val,
                    "agent_return": prop_return,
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
            darvin_ctx_gen: list[Path] = []
            for r in run_roots:
                ro_gen.extend(_expand_non_ancestor_ro_paths(r, wt_dir, forbidden_roots=all_forbidden_ro))
                for dp in _collect_darvin_round_ro_paths(r, wt_dir, forbidden_roots=all_forbidden_ro):
                    if dp not in darvin_ctx_gen:
                        darvin_ctx_gen.append(dp)
                    ro_gen.append(str(dp))
            if global_m_path and Path(global_m_path).is_file():
                gm_p = Path(global_m_path).resolve()
                if not gm_p.is_relative_to(wt_dir) and not _is_private_path(gm_p) and not _conflicts_with_forbidden(gm_p, all_forbidden_ro):
                    ro_gen.append(str(gm_p))
            extra_gen_entries, extra_gen_mounts = _collect_safe_extra_evidence_paths(
                safe_extra_entries,
                workspace=wt_dir,
                forbidden_roots=all_forbidden_ro,
            )
            ro_gen.extend(extra_gen_mounts)
            shim_dir = out_dir / "pr_pythonpath_shim"
            gen_pp_parts = _prepare_worktree_python_shim(
                shim_dir,
                wt_dir,
                repo_root,
                allowed_parent=out_dir,
            )
            ro_gen.append(str(shim_dir))
            ro_gen = list(dict.fromkeys(ro_gen))
            gen_extra_env = {
                "PYTHONPATH": ":".join(gen_pp_parts),
                "PYTHONDONTWRITEBYTECODE": "1",
            }

            comp_terms = sorted(set(grounding.get("competitions", []) + grounding.get("target_columns", [])))
            gen_prompt = _build_generic_auditor_prompt(
                wave_pack_dir=wave_dir,
                run_roots=run_roots,
                worktree_dir=wt_dir,
                scope=scope,
                global_m_path=Path(global_m_path) if global_m_path else None,
                competition_terms=comp_terms,
                extra_evidence_files=extra_gen_entries,
                darvin_context_files=darvin_ctx_gen,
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
                extra_env=gen_extra_env,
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
