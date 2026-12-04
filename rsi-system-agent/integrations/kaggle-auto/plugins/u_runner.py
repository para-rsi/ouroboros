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
import stat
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
_ALWAYS_SCRATCH_NAMES = frozenset({
    "USYS_PROPOSAL_BRIEF.md",
    "U_GENERIC_RETURN.json",
    "PROPOSED_GLOBAL_M_INDEX.md",
    "artifacts",
    ".agent-home",
    "__pycache__",
})
_HOST_CONTROL_RUNTIME_FILES = frozenset({
    "control/agent-settings.json",
    "control/RESOURCE_ACTIVE_MOUNTS.json",
    "control/RESOURCE_MOUNTS.json",
    "control/RESOURCE_CONTEXT.md",
    "control/MCP_SEARCH.json",
})
_HOST_CONTROL_RUNTIME_PREFIXES = (
    "control/codex-schema-",
)
_EXCLUDED_EVIDENCE_DIR_NAMES = frozenset({".git"})
_GROUNDING_TEXT_EXTENSIONS = frozenset({
    ".md", ".txt", ".json", ".jsonl", ".csv", ".tsv",
    ".yaml", ".yml", ".log", ".patch", ".diff", ".py", ".toml", ".cfg", ".ini",
})
_GROUNDING_MAX_FILE_BYTES = 2 * 1024 * 1024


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


def _resolve_provider_env_file() -> Path:
    explicit = os.environ.get("RSI_KAGGLE_PROVIDER_ENV", "").strip()
    if explicit:
        p = Path(explicit).expanduser()
        if p.is_file():
            return p
    secrets_dir = Path(os.environ.get("RSI_SECRETS_DIR", "").strip() or str(Path.home() / ".config/rsi-secrets")).expanduser()
    primary = secrets_dir / "rsi-lab-kaggle-provider.env"
    if primary.is_file():
        return primary
    return Path("/mnt/disk1/zengzhitao/rsi-lab/dsh-home/kaggle-provider.env")


def _resolve_gateway_api_keys(executor: str) -> tuple[str, str]:
    primary = os.environ.get("KAGGLE_AUTO_API_KEY", "").strip()
    fallback = os.environ.get("KAGGLE_AUTO_FALLBACK_API_KEY", "").strip()
    provider_env = _resolve_provider_env_file()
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
    forbidden_roots: list[Path] | None = None,
) -> dict[str, Any]:
    """Deterministically index all earlier runs of the same competition for Track B Tree Compiler."""
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    base_forbidden = [Path(fb).resolve() for fb in (forbidden_roots or [])]
    records: list[dict[str, Any]] = []

    for rr in earlier_runs:
        rr = Path(rr).resolve()
        rd = _resolve_run_dir(rr)
        run_forbidden = list(dict.fromkeys([*base_forbidden, *_collect_forbidden_ro_roots(rr)]))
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
            if isinstance(he_raw, str):
                auth_he = _is_authorized_host_eval_receipt(he_raw, rr, rd, run_forbidden)
                he_raw = _safe_read_json(auth_he) if auth_he is not None else None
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
def _is_safe_grounding_text_file(path: Path) -> bool:
    """Allow only bounded non-symlink regular text evidence files for deterministic grounding."""
    p = Path(path)
    if p.is_symlink() or not p.is_file():
        return False
    if p.suffix.lower() not in _GROUNDING_TEXT_EXTENSIONS:
        return False
    try:
        st = p.lstat()
        if not stat.S_ISREG(st.st_mode) or st.st_size > _GROUNDING_MAX_FILE_BYTES:
            return False
        with p.open("rb") as fh:
            head = fh.read(1024)
        if b"\x00" in head:
            return False
    except OSError:
        return False
    return True


def _read_bounded_grounding_text(path: Path) -> str:
    try:
        with Path(path).open("rb") as fh:
            raw = fh.read(_GROUNDING_MAX_FILE_BYTES)
        return raw.decode("utf-8", errors="replace")
    except OSError:
        return ""


def extract_grounding_facts(
    run_roots: list[Path],
    prior_tree_path: Path | None = None,
    extra_evidence_paths: list[Path] | None = None,
    *,
    forbidden_roots: list[Path] | None = None,
) -> dict[str, Any]:
    """Collect real verified submission refs, SHA256 prefixes, candidate IDs, and competition terms."""
    known_refs: set[str] = set()
    known_shas: set[str] = set()
    known_short_shas: set[str] = set()
    known_candidates: set[str] = set()
    competitions: set[str] = set()
    target_columns: set[str] = set()
    forbidden = [Path(fb).resolve() for fb in (forbidden_roots or [])]

    def _scan_text_for_refs_and_shas(text: str) -> None:
        for m in re.findall(r"\b(?:ref[=:\s#]*)?(\d{8})\b", text, flags=re.IGNORECASE):
            known_refs.add(m)
        for m in re.findall(r"\b([0-9a-f]{16,64})\b", text.lower()):
            known_shas.add(m[:16])
            known_short_shas.add(m[:8])
        for m in re.findall(r"(?:sha256[:\s=]*|sha[:\s=]*|`)([0-9a-f]{8})(?:`|\b)", text.lower()):
            if re.search(r"[a-f]", m) and re.search(r"[0-9]", m):
                known_short_shas.add(m)

    if prior_tree_path is not None:
        raw_pt = Path(prior_tree_path)
        if not raw_pt.is_symlink() and not _is_excluded_evidence_path(raw_pt):
            try:
                pt_res = raw_pt.resolve()
            except OSError:
                pt_res = None
            if (
                pt_res is not None
                and pt_res.is_file()
                and not _is_excluded_evidence_path(pt_res)
                and not _is_inside_forbidden(pt_res, forbidden)
            ):
                _scan_text_for_refs_and_shas(_read_bounded_grounding_text(pt_res))

    for extra in (extra_evidence_paths or []):
        ep = Path(extra)
        if ep.is_symlink() or _is_excluded_evidence_path(ep):
            continue
        try:
            ep_res = ep.resolve()
        except OSError:
            continue
        if _is_excluded_evidence_path(ep_res) or _is_inside_forbidden(ep_res, forbidden):
            continue
        if _is_safe_grounding_text_file(ep_res):
            _scan_text_for_refs_and_shas(_read_bounded_grounding_text(ep_res))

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
            for sha_key in ("candidate_sha256", "candidate_sha256_prefix"):
                sha = rec.get(sha_key)
                if isinstance(sha, str) and len(sha) >= 8:
                    s_low = sha.strip().lower()
                    if len(s_low) >= 16:
                        known_shas.add(s_low[:16])
                    known_short_shas.add(s_low[:8])
            if isinstance(rec.get("delivery_identity"), dict):
                dsha = rec["delivery_identity"].get("sha256")
                if isinstance(dsha, str) and len(dsha) >= 16:
                    d_low = dsha.strip().lower()
                    known_shas.add(d_low[:16])
                    known_short_shas.add(d_low[:8])
        for tid in (state.get("tasks") or {}).keys():
            known_candidates.add(str(tid))

        for ledger_rel in ("control/MID_LEDGER.json", "live/MID_FEEDBACK.json"):
            lp = run_dir / ledger_rel
            if lp.is_file():
                _scan_text_for_refs_and_shas(_read_bounded_grounding_text(lp))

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
        "known_short_shas": sorted(known_short_shas),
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

    # Grounded 16-hex and 8-hex SHA256 check (consistent with TREE prompt's 8-char short SHA convention)
    known_shas = set(grounding.get("known_shas") or [])
    known_short_shas = set(grounding.get("known_short_shas") or []) | {s[:8] for s in known_shas if len(s) >= 8}
    if known_shas or known_short_shas:
        cited_shas16 = set()
        for m in re.findall(r"(?:sha256[:\s=]*|sha[:\s=]*|`)([0-9a-f]{16})(?:`|\b)", low):
            if re.search(r"[a-f]", m):
                cited_shas16.add(m)
        ungrounded_shas = sorted(cited_shas16 - known_shas)
        cited_shas8 = set()
        for m in re.findall(r"(?:sha256[:\s=]*|sha[:\s=]*|`)([0-9a-f]{8})(?:`|\b)", low):
            if re.search(r"[a-f]", m) and re.search(r"[0-9]", m):
                cited_shas8.add(m)
        ungrounded_short = sorted(cited_shas8 - known_short_shas)
        all_ungrounded_shas = ungrounded_shas + [s for s in ungrounded_short if s not in ungrounded_shas]
        if all_ungrounded_shas:
            warnings.append(f"SHA256 prefixes not in automatic receipt index (check if newly hashed): {all_ungrounded_shas[:6]}")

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


def _extract_atomic_sha_triple(rec: dict[str, Any]) -> tuple[str | None, str | None, str | None]:
    """Extract a coherent `(full_sha256, sha256_prefix, short_sha)` triple from a ledger record."""
    full_sha: str | None = None
    sha_prefix: str | None = None
    short_sha: str | None = None
    for key in ("full_sha256", "sha256_prefix", "short_sha"):
        f_v, p_v, s_v = _classify_sha256(rec.get(key))
        if f_v and full_sha is None:
            full_sha = f_v
        if p_v and sha_prefix is None:
            sha_prefix = p_v
        if s_v and short_sha is None:
            short_sha = s_v
    if full_sha is not None:
        return full_sha, full_sha[:16], full_sha[:8]
    if sha_prefix is not None:
        return None, sha_prefix, sha_prefix[:8]
    if short_sha is not None:
        return None, short_sha, short_sha[:8]
    return None, None, None


def _merge_ledger_record(old: dict[str, Any], new: dict[str, Any]) -> dict[str, Any]:
    """Monotonically merge `new` onto `old`, keeping SHA fields atomic and preserving known values."""
    _SHA_KEYS = ("full_sha256", "sha256_prefix", "short_sha")
    merged = dict(old)
    has_sha_keys = any(k in old or k in new for k in _SHA_KEYS)
    for k, v in new.items():
        if k in _SHA_KEYS:
            continue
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
        merged[k] = v

    if has_sha_keys:
        old_full, old_pref, old_short = _extract_atomic_sha_triple(old)
        new_full, new_pref, new_short = _extract_atomic_sha_triple(new)
        if new_full is not None:
            fin_full, fin_pref, fin_short = new_full, new_full[:16], new_full[:8]
        elif new_pref is not None:
            if old_full is not None and old_full.startswith(new_pref):
                fin_full, fin_pref, fin_short = old_full, old_full[:16], old_full[:8]
            else:
                # Replace atomically so full_sha256 / sha256_prefix / short_sha never contradict each other.
                fin_full, fin_pref, fin_short = None, new_pref, new_pref[:8]
        elif old_full is not None:
            fin_full, fin_pref, fin_short = old_full, old_full[:16], old_full[:8]
        elif old_pref is not None:
            fin_full, fin_pref, fin_short = None, old_pref, old_pref[:8]
        elif new_short is not None:
            fin_full, fin_pref, fin_short = None, new_short, new_short[:8]
        elif old_short is not None:
            fin_full, fin_pref, fin_short = None, old_short, old_short[:8]
        else:
            fin_full, fin_pref, fin_short = None, None, None
        merged["full_sha256"] = fin_full
        merged["sha256_prefix"] = fin_pref
        merged["short_sha"] = fin_short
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


def _has_symlink_component_between(path: Path, root: Path) -> bool:
    """Return True if `path` or any component between `path` and `root` is a symlink."""
    try:
        root_res = Path(root).resolve()
    except OSError:
        return True
    cur = Path(path)
    while True:
        if cur.is_symlink():
            return True
        if cur.parent == cur:
            break
        try:
            if cur.resolve(strict=False) == root_res:
                break
        except OSError:
            return True
        cur = cur.parent
    return False


def _is_authorized_host_eval_receipt(
    he_raw: str,
    run_root: Path,
    run_dir: Path,
    forbidden: list[Path],
) -> Path | None:
    """Allow reading `host_evaluation` JSON only when it is a regular non-symlink file inside `run_dir` and not forbidden/private."""
    if not isinstance(he_raw, str) or not he_raw.strip():
        return None
    raw_he = Path(he_raw.strip())
    if raw_he.is_symlink() or _is_excluded_evidence_path(raw_he):
        return None
    try:
        he_res = raw_he.resolve()
        rd_res = Path(run_dir).resolve()
        rr_res = Path(run_root).resolve()
    except OSError:
        return None
    if not he_res.is_file():
        return None
    if _is_excluded_evidence_path(he_res) or _is_inside_forbidden(he_res, forbidden):
        return None
    # Strictly confine host_evaluation receipts inside the authorized run_dir (e.g. run/evaluations/...),
    # never allowing arbitrary paths from parent/host-only/forbidden directories to enter LINEAGE_LEDGER.
    if not (he_res.is_relative_to(rd_res) and he_res.is_relative_to(rr_res)):
        return None
    if _has_symlink_component_between(raw_he, rd_res):
        return None
    return he_res


def build_lineage_ledger(
    runs: list[Path],
    ledger_path: Path,
    *,
    seed_ledger_path: Path | None = None,
    forbidden_roots: list[Path] | None = None,
) -> dict[str, Any]:
    """Deterministically archive candidate lineage, per-case scores, and honest SHA-256 fields.

    Uses an exclusive per-ledger `flock` and unique temporary file + `fsync` + `os.replace`,
    merging monotonically per `run_root` -> `candidate_id` / `task_id` / `receipt` so missing
    state files on rerun never wipe previously archived history.
    """
    raw_ledger = Path(ledger_path)
    if raw_ledger.is_symlink():
        raise ValueError(f"Refusing symlink ledger_path: {raw_ledger}")
    if seed_ledger_path is not None:
        raw_seed = Path(seed_ledger_path)
        if raw_seed.is_symlink():
            raise ValueError(f"Refusing symlink seed_ledger_path: {raw_seed}")
    base_forbidden = [Path(fb).resolve() for fb in (forbidden_roots or [])]
    ledger_path = raw_ledger.resolve()
    if _is_excluded_evidence_path(ledger_path) or _is_inside_forbidden(ledger_path, base_forbidden):
        raise ValueError(f"Refusing forbidden/private ledger_path: {ledger_path}")
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = ledger_path.parent / f".{ledger_path.name}.lock"
    if lock_path.is_symlink():
        raise ValueError(f"Refusing symlink ledger lock_path: {lock_path}")

    with lock_path.open("a", encoding="utf-8") as lock_f:
        fcntl.flock(lock_f, fcntl.LOCK_EX)
        runs_by_root: dict[str, dict[str, Any]] = {}
        seed_sources: list[Path] = []
        if seed_ledger_path is not None:
            sp = Path(seed_ledger_path).resolve()
            if _is_excluded_evidence_path(sp) or _is_inside_forbidden(sp, base_forbidden):
                raise ValueError(f"Refusing forbidden/private seed_ledger_path: {sp}")
            if sp != ledger_path and sp.exists():
                seed_sources.append(sp)
        if ledger_path.exists():
            seed_sources.append(ledger_path)

        for src_p in seed_sources:
            try:
                existing_doc = json.loads(src_p.read_text(encoding="utf-8"))
            except Exception as exc:
                raise ValueError(f"Refusing to overwrite corrupt or unreadable lineage ledger: {src_p} ({exc})") from exc
            if not isinstance(existing_doc, dict) or not isinstance(existing_doc.get("runs"), list):
                raise ValueError(f"Refusing to overwrite invalid lineage ledger structure: {src_p}")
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
            run_forbidden = list(dict.fromkeys([*base_forbidden, *_collect_forbidden_ro_roots(rr)]))
            cfg = _safe_read_json(rd / "CONFIG.json") or _safe_read_json(rr / "LAUNCH_CONFIG.json") or {}
            st = _safe_read_json(rd / "STATE.json") or {}
            res = _safe_read_json(rd / "RESULT.json") or {}
            sel = cfg.get("selection") or {}
            raw_metric = (
                sel.get("metric")
                or (cfg.get("evaluation") or {}).get("metric")
                or ((cfg.get("task") or {}).get("metrics") or {}).get("primary")
            )
            raw_mode = (
                sel.get("mode")
                or (cfg.get("evaluation") or {}).get("mode")
                or ((cfg.get("task") or {}).get("metrics") or {}).get("direction")
            )
            # Leave metric/mode as None when CONFIG.json is missing so monotonic merge preserves historical truth.
            metric = str(raw_metric).strip() if isinstance(raw_metric, str) and raw_metric.strip() else None
            mode = str(raw_mode).strip() if isinstance(raw_mode, str) and raw_mode.strip() else None
            lookup_metric = metric or "score"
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
                if isinstance(he_raw, str):
                    auth_he = _is_authorized_host_eval_receipt(he_raw, rr, rd, run_forbidden)
                    he_doc = _safe_read_json(auth_he) if auth_he is not None else None
                else:
                    he_doc = he_raw if isinstance(he_raw, dict) else None
                val = None
                per_case: Any = None
                if isinstance(he_doc, dict):
                    if isinstance(he_doc.get("value"), (int, float)):
                        val = float(he_doc["value"])
                    elif isinstance(he_doc.get("results"), dict) and isinstance(he_doc["results"].get(lookup_metric), (int, float)):
                        val = float(he_doc["results"][lookup_metric])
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
                    elif isinstance(ev_obj.get("results"), dict) and isinstance(ev_obj["results"].get(lookup_metric), (int, float)):
                        val = float(ev_obj["results"][lookup_metric])

                deliv_sha_raw = rec["delivery_identity"].get("sha256") if isinstance(rec.get("delivery_identity"), dict) else None
                dev_sha_raw = rec.get("candidate_sha256") or rec.get("candidate_sha256_prefix") or rec.get("sha256_prefix")
                deliv_full, deliv_pref, _ = _classify_sha256(deliv_sha_raw)
                dev_full, dev_pref, _ = _classify_sha256(dev_sha_raw)
                raw_sha_candidates: list[Any] = [
                    deliv_sha_raw,
                    rec.get("candidate_sha256"),
                    rec.get("candidate_sha256_prefix"),
                    rec.get("sha256_prefix"),
                ]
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
                elif sha_prefix is not None:
                    short_sha = sha_prefix[:8]

                dv = ret.get("delivery_validation")
                candidates_out.append({
                    "id": rec.get("id"),
                    "task_id": rec.get("task_id"),
                    "code_parent_candidate_id": rec.get("code_parent_candidate_id"),
                    "status": ret.get("status"),
                    "dev_score": round(float(val), 6) if isinstance(val, (int, float)) else None,
                    "per_case_scores": per_case,
                    "full_sha256": full_sha,
                    "sha256_prefix": sha_prefix,
                    "short_sha": short_sha,
                    "delivery_sha256": deliv_full or deliv_pref,
                    "dev_candidate_sha256": dev_full or dev_pref,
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

    # Parse actual Markdown section headings (`#`..`###`) and their body slices so empty heading-only stubs fail.
    heading_matches = list(re.finditer(r"^\s*#{1,3}\s+(.+?)\s*$", proposal_text, flags=re.MULTILINE))
    sections: list[tuple[str, str]] = []
    for idx, hm in enumerate(heading_matches):
        h_text = hm.group(1).strip().lower()
        body_start = hm.end()
        body_end = heading_matches[idx + 1].start() if idx + 1 < len(heading_matches) else len(proposal_text)
        body = proposal_text[body_start:body_end].strip()
        sections.append((h_text, body))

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
            (i for i, (h, _b) in enumerate(sections) if i not in matched_heading_indices and any(tok in h for tok in tokens)),
            None,
        )
        if hit_idx is None:
            errors.append(err_msg)
        else:
            matched_heading_indices.add(hit_idx)
            h_matched, body_matched = sections[hit_idx]
            cleaned_body = re.sub(r"^[\s\-*_`>|]+$", "", body_matched, flags=re.MULTILINE).strip()
            if not cleaned_body or not re.search(r"[A-Za-z0-9\u4e00-\u9fff]", cleaned_body):
                errors.append(f"Section heading '{h_matched}' has empty body content")

    # Require explicit human-approval notice in non-heading body prose (not satisfied by heading title alone).
    body_only_text = re.sub(r"^\s*#{1,6}\s+.*$", "", proposal_text, flags=re.MULTILINE).lower()
    if not any(tok in body_only_text for tok in ("human approval", "human-approved", "requires human approval", "人类审批", "人工审批")):
        errors.append("Missing explicit human-approval gating notice in proposal body")

    if agent_return is None:
        errors.append("Missing structured agent_return object (cannot publish proposal without status='generated')")
    elif not isinstance(agent_return, dict):
        errors.append("Structured agent_return must be a JSON object")
    else:
        if agent_return.get("status") != "generated":
            errors.append(f"Structured agent_return status must be 'generated', got {agent_return.get('status')!r}")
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
        "- Your sandbox `PYTHONPATH` is pre-pinned to this candidate repository (override-safe against `.venv` editable paths) and `git status` / `git diff` work read-only inside this self-contained clone.",
        "- Candidate `.git` metadata is mounted **read-only** inside the sandbox: edit working-tree files directly and DO NOT run `git commit` or `git add` inside the sandbox; the host runner validates and creates the commit on the isolated `usys/` branch after you return.",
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


def _is_excluded_evidence_path(p: Path) -> bool:
    """Return True if path contains any private/sensitive component or `.git` metadata."""
    return _is_private_path(p) or any(part in _EXCLUDED_EVIDENCE_DIR_NAMES for part in p.parts)


def _is_inside_forbidden(cand: Path, forbidden: list[Path]) -> bool:
    if _is_excluded_evidence_path(cand):
        return True
    for fb in forbidden:
        if cand == fb or cand.is_relative_to(fb):
            return True
    return False


def _contains_forbidden(cand: Path, forbidden: list[Path]) -> bool:
    for fb in forbidden:
        if fb != cand and fb.is_relative_to(cand):
            return True
    return False


def _collect_all_forbidden_ro_roots(
    run_roots: list[Path] | tuple[Path, ...] = (),
    earlier_runs: list[Path] | tuple[Path, ...] = (),
    extra_evidence_paths: list[Path] | tuple[Path, ...] | None = None,
) -> list[Path]:
    """Collect the complete union of forbidden roots across runs, earlier runs, AND explicit extra-evidence paths."""
    out: list[Path] = []
    seen: set[Path] = set()

    def _absorb(scan_dir: Path) -> None:
        for fb in _collect_forbidden_ro_roots(scan_dir):
            if fb not in seen:
                seen.add(fb)
                out.append(fb)

    for rr in [*run_roots, *earlier_runs]:
        try:
            _absorb(Path(rr).resolve())
        except OSError:
            continue
    for raw_extra in (extra_evidence_paths or []):
        try:
            ep = Path(raw_extra).resolve()
        except OSError:
            continue
        if ep.is_dir():
            _absorb(ep)
        elif ep.is_file():
            _absorb(ep.parent)
    return out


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
    if _is_excluded_evidence_path(raw_p):
        return False
    try:
        rp = raw_p.resolve()
    except OSError:
        return False
    if not rp.is_file() or _is_excluded_evidence_path(rp):
        return False
    forbidden = [Path(fb).resolve() for fb in (forbidden_roots or [])]
    if _is_inside_forbidden(rp, forbidden):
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

    Distinguishes paths *inside* a forbidden root (rejected) from directories *containing* a forbidden subtree
    (expanded via `_expand_clean_ro_subtrees` so clean sibling files remain readable). Excludes `.git` everywhere.
    """
    entries: list[Path] = []
    mounts: list[str] = []
    seen_entries: set[Path] = set()
    seen_mounts: set[str] = set()
    ws = Path(workspace).resolve() if workspace is not None else None
    forbidden = [Path(fb).resolve() for fb in (forbidden_roots or [])]

    for raw in (extra_evidence_paths or []):
        raw_p = Path(raw)
        if _is_excluded_evidence_path(raw_p):
            continue
        try:
            rp = raw_p.resolve()
        except OSError:
            continue
        if not rp.exists() or rp in seen_entries:
            continue
        if _is_excluded_evidence_path(rp) or _is_inside_forbidden(rp, forbidden):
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
    """Expand verified safe extra-evidence entries into bounded, non-symlink regular text files for grounding."""
    forbidden = [Path(fb).resolve() for fb in (forbidden_roots or [])]
    files: list[Path] = []
    seen: set[Path] = set()
    for entry in (safe_extra_entries or []):
        raw_entry = Path(entry)
        if _is_excluded_evidence_path(raw_entry):
            continue
        try:
            p = raw_entry.resolve()
        except OSError:
            continue
        if _is_excluded_evidence_path(p) or _is_inside_forbidden(p, forbidden):
            continue
        if p.is_file():
            if not raw_entry.is_symlink() and _is_safe_grounding_text_file(p) and p not in seen:
                seen.add(p)
                files.append(p)
        elif p.is_dir():
            for dp, dns, fns in os.walk(p, followlinks=False):
                dp_p = Path(dp)
                # Prune private/.git/inside-forbidden/symlink subdirs in-place (keep dirs that merely *contain* forbidden)
                kept_dirs: list[str] = []
                for dn in sorted(dns):
                    cd = dp_p / dn
                    if _is_private_path_component(dn) or dn in _EXCLUDED_EVIDENCE_DIR_NAMES:
                        continue
                    if cd.is_symlink():
                        continue
                    try:
                        cd_res = cd.resolve()
                    except OSError:
                        continue
                    if _is_excluded_evidence_path(cd_res) or _is_inside_forbidden(cd_res, forbidden):
                        continue
                    kept_dirs.append(dn)
                dns[:] = kept_dirs
                for fn in sorted(fns):
                    cf = dp_p / fn
                    if _is_private_path_component(fn) or fn in _EXCLUDED_EVIDENCE_DIR_NAMES:
                        continue
                    if cf.is_symlink():
                        # Validate both original and resolved path; reject any symlink pointing outside mounted dir `p`
                        try:
                            cf_target = cf.resolve()
                        except OSError:
                            continue
                        if (
                            not cf_target.is_relative_to(p)
                            or _is_excluded_evidence_path(cf_target)
                            or _is_inside_forbidden(cf_target, forbidden)
                        ):
                            continue
                        if _is_safe_grounding_text_file(cf_target) and cf_target not in seen:
                            seen.add(cf_target)
                            files.append(cf_target)
                        continue
                    try:
                        cf_res = cf.resolve()
                    except OSError:
                        continue
                    if (
                        _is_excluded_evidence_path(cf_res)
                        or _is_inside_forbidden(cf_res, forbidden)
                        or not _is_safe_grounding_text_file(cf_res)
                    ):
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
    return _is_inside_forbidden(cand, forbidden) or _contains_forbidden(cand, forbidden)


def _symlink_target_is_unsafe(
    link_path: Path,
    ws_p: Path | None,
    forbidden: list[Path],
    *,
    confined_root: Path | None = None,
) -> bool:
    if _is_excluded_evidence_path(link_path) or _is_inside_forbidden(link_path, forbidden):
        return True
    try:
        target = link_path.resolve(strict=False)
    except OSError:
        return True
    if not target.exists():
        return True
    if _is_excluded_evidence_path(target) or _is_inside_forbidden(target, forbidden):
        return True
    if confined_root is not None and not target.is_relative_to(confined_root):
        return True
    if ws_p is not None and (target == ws_p or ws_p.is_relative_to(target) or target.is_relative_to(ws_p)):
        return True
    return False


def _expand_clean_ro_subtrees(
    root_dir: Path,
    workspace: Path | None,
    forbidden: list[Path],
    *,
    _visited_inodes: set[tuple[int, int]] | None = None,
) -> list[str]:
    """Return clean RO mount path(s) for `root_dir`, recursively excluding any sensitive/forbidden/`.git` descendant or unsafe symlink.

    If `root_dir` has zero sensitive/forbidden/`.git`/workspace-conflicting descendants, returns `[str(root_dir)]` directly.
    Otherwise, expands only dirty ancestor directories so clean subtrees stay single mounts while sensitive files,
    `.git` directories, and external/unsafe symlinks are NEVER bind-mounted. Tracks `(st_dev, st_ino)` to prevent symlink cycles.
    """
    root_res = Path(root_dir).resolve()
    ws_p = Path(workspace).resolve() if workspace is not None else None
    if not root_res.is_dir():
        return []
    if _is_excluded_evidence_path(root_res) or _is_inside_forbidden(root_res, forbidden):
        return []
    try:
        root_st = root_res.stat()
        root_inode = (root_st.st_dev, root_st.st_ino)
    except OSError:
        return []
    visited = set(_visited_inodes) if _visited_inodes is not None else set()
    if root_inode in visited:
        return []
    visited.add(root_inode)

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
            if _is_private_path_component(dn) or dn in _EXCLUDED_EVIDENCE_DIR_NAMES:
                _mark_dirty(dp_p)
                continue
            if child.is_symlink():
                # Never blindly bind-mount a directory containing directory symlinks without checking containment/safety
                if _symlink_target_is_unsafe(child, ws_p, forbidden, confined_root=root_res):
                    _mark_dirty(dp_p)
                    continue
                target_d = child.resolve(strict=False)
                if target_d.is_dir():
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
            if _is_private_path_component(fn) or fn in _EXCLUDED_EVIDENCE_DIR_NAMES:
                _mark_dirty(dp_p)
                continue
            if child.is_symlink():
                if _symlink_target_is_unsafe(child, ws_p, forbidden, confined_root=root_res):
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
            if _is_private_path_component(child.name) or child.name in _EXCLUDED_EVIDENCE_DIR_NAMES:
                continue
            if child.is_symlink():
                if _symlink_target_is_unsafe(child, ws_p, forbidden, confined_root=root_res):
                    continue
                target = child.resolve(strict=False)
                if not target.exists():
                    continue
                if target.is_dir():
                    try:
                        t_st = target.stat()
                        if (t_st.st_dev, t_st.st_ino) in visited:
                            continue
                    except OSError:
                        continue
                    # Expand symlinked dir safely with visited-inode cycle guard
                    mounts.extend(_expand_clean_ro_subtrees(target, ws_p, forbidden, _visited_inodes=visited))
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
    """Return safe read-only mount path(s) for `raw_ro` without exposing private truth, `.git`, sensitive files, or workspace ancestors."""
    raw_p = Path(raw_ro)
    if scan_descendants and _is_excluded_evidence_path(raw_p):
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
    if (scan_descendants and _is_excluded_evidence_path(ro_p)) or (not scan_descendants and _is_private_path(ro_p)):
        return []
    if any(ro_p == fb or ro_p.is_relative_to(fb) for fb in forbidden):
        return []

    if ro_p.is_file():
        return [] if (ro_p == ws_p or ro_p.is_relative_to(ws_p)) else [str(ro_p)]

    is_run_container = _is_run_container_dir(ro_p)
    contains_forbidden = _contains_forbidden(ro_p, forbidden)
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
        if _is_private_path_component(cname) or cname in _EXCLUDED_EVIDENCE_DIR_NAMES:
            continue
        if not (cname in _RUN_ROOT_RO_EVIDENCE_NAMES or cname.endswith("-docs")):
            continue
        try:
            child_res = child.resolve()
        except OSError:
            continue
        if ws_p == child_res or ws_p.is_relative_to(child_res):
            continue
        if _is_inside_forbidden(child_res, forbidden):
            continue
        if (scan_descendants or _contains_forbidden(child_res, forbidden)) and child_res.is_dir():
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


def _select_repo_python(
    worktree_dir: Path,
    repo_root: Path,
    *,
    venv_python: Path = DEFAULT_AGENT_PYTHON,
    host_python: Path = DEFAULT_HOST_PYTHON,
) -> Path:
    """Select the Python interpreter matching the candidate repository's own venv (Host vs Agent)."""
    role = tcb_gate._detect_repo_role(worktree_dir, default="agent")
    if role == "host":
        # If caller explicitly overrode venv_python away from DEFAULT_AGENT_PYTHON, respect it when it exists.
        if Path(venv_python) != DEFAULT_AGENT_PYTHON and Path(venv_python).is_file():
            return Path(venv_python)
        for cand in (
            Path(repo_root) / ".venv" / "bin" / "python",
            Path(host_python),
            DEFAULT_HOST_PYTHON,
            Path(venv_python),
            Path(sys.executable),
        ):
            if cand.is_file():
                return cand
        return Path(sys.executable)
    for cand in (
        Path(venv_python),
        Path(repo_root) / ".venv" / "bin" / "python",
        DEFAULT_AGENT_PYTHON,
        Path(sys.executable),
    ):
        if cand.is_file():
            return cand
    return Path(sys.executable)


def _validate_readonly_tree_boundary(
    out_dir: Path,
    tree_path: Path | None,
    *,
    mode: str,
    dry_run_no_apply_tree: bool,
) -> None:
    """Fail-closed before creating any directory/lock/file when read-only tree mode targets `tree_path.parent`."""
    raw_out = Path(out_dir)
    if raw_out.is_symlink():
        raise ValueError(f"Refusing symlink out_dir: {raw_out}")
    if tree_path is None:
        return
    raw_tree = Path(tree_path)
    if raw_tree.is_symlink():
        raise ValueError(f"Refusing symlink tree_path: {raw_tree}")
    if mode != "proposal-only" and not dry_run_no_apply_tree:
        return
    out_res = raw_out.resolve(strict=False)
    tree_res = raw_tree.resolve(strict=False)
    tree_parent_res = tree_res.parent
    if out_res == tree_parent_res or out_res.is_relative_to(tree_parent_res):
        raise ValueError(
            f"Refusing to write to tree_path.parent ({tree_parent_res}) in read-only mode "
            f"(mode={mode}, dry_run_no_apply_tree={dry_run_no_apply_tree}, out_dir={out_res})"
        )
    # Also refuse pre-existing symlinks at standard output artifact locations inside out_dir
    if out_res.is_dir():
        for rel_name in (
            "LINEAGE_LEDGER.json",
            "ROUND_UPGRADE_PROPOSAL.md",
            "ROUND_UPGRADE_PROPOSAL.json",
            "RUN_U_RECEIPT.json",
            "wave-pack",
            ".post_round.lock",
        ):
            cand = out_res / rel_name
            if cand.is_symlink():
                raise ValueError(f"Refusing pre-existing symlink output target in out_dir: {cand}")


def _prepare_attempt_workspace(out_dir: Path, prefix: str, attempt: int) -> Path:
    """Create a brand-new, non-symlink, strictly controlled workspace directory inside `out_dir` for one native attempt."""
    raw_out = Path(out_dir)
    if raw_out.is_symlink() or not raw_out.is_dir():
        raise ValueError(f"Refusing invalid or symlink out_dir: {raw_out}")
    out_res = raw_out.resolve()
    ws_dir = out_res / f"{prefix}_attempt_{attempt}_{uuid.uuid4().hex[:8]}"
    ws_dir.mkdir(parents=False, exist_ok=False)
    return _verify_controlled_workspace_root(ws_dir, out_res)


def _verify_controlled_workspace_root(ws_dir: Path, out_dir: Path) -> Path:
    """Verify `ws_dir` is a non-symlink directory strictly inside `out_dir` (no symlink components)."""
    out_res = Path(out_dir).resolve()
    raw_ws = Path(ws_dir)
    if raw_ws.is_symlink() or not raw_ws.is_dir():
        raise ValueError(f"Refusing invalid or symlink attempt workspace: {raw_ws}")
    if _has_symlink_component_between(raw_ws, out_res):
        raise ValueError(f"Refusing symlink path component in attempt workspace: {raw_ws}")
    ws_res = raw_ws.resolve()
    if ws_res == out_res or not ws_res.is_relative_to(out_res):
        raise ValueError(f"Attempt workspace {ws_res} escaped out_dir {out_res}")
    return ws_res


def _safe_read_regular_file_in_root(root_dir: Path, rel_path: str | Path) -> tuple[bool, Path, str | None, str | None]:
    """Safely read a regular non-symlink UTF-8 file strictly inside `root_dir` using O_NOFOLLOW.

    Returns `(ok, resolved_path, text, error_reason)`.
    """
    root_res = Path(root_dir).resolve()
    raw_p = Path(rel_path)
    cand = raw_p if raw_p.is_absolute() else (root_res / raw_p)
    if cand.is_symlink() or _has_symlink_component_between(cand, root_res):
        return False, cand, None, f"Rejected symlink file or path component inside workspace: {rel_path}"
    try:
        cand_res = cand.resolve(strict=False)
    except OSError as exc:
        return False, cand, None, f"Failed to resolve workspace file {rel_path}: {exc}"
    if not cand_res.is_relative_to(root_res) or cand_res == root_res:
        return False, cand_res, None, f"Rejected file outside workspace root: {rel_path}"
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(str(cand_res), flags)
    except FileNotFoundError:
        return False, cand_res, None, f"File does not exist: {rel_path}"
    except OSError as exc:
        return False, cand_res, None, f"Refused non-regular or symlink file {rel_path}: {exc}"
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            return False, cand_res, None, f"Rejected non-regular file: {rel_path}"
        with os.fdopen(fd, "rb") as fh:
            fd = -1
            raw_bytes = fh.read()
        try:
            text = raw_bytes.decode("utf-8")
        except UnicodeDecodeError as exc:
            return False, cand_res, None, f"File is not valid UTF-8 ({rel_path}): {exc}"
        return True, cand_res, text, None
    finally:
        if fd >= 0:
            os.close(fd)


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
    native_python: Path | None = None,
    strict_readonly_mounts: bool = True,
    allow_writable_control: bool = False,
    readonly_git_metadata: bool = False,
) -> tuple[int, dict[str, Any] | None]:
    import director_native  # noqa: E402

    raw_ws = Path(workspace)
    if raw_ws.is_symlink():
        raise ValueError(f"Refusing symlink workspace for native U turn: {raw_ws}")
    workspace = raw_ws.resolve()
    evidence = Path(evidence).resolve()
    workspace.mkdir(parents=True, exist_ok=True)
    evidence.mkdir(parents=True, exist_ok=True)

    py_path = (
        Path(native_python)
        if (native_python is not None and Path(native_python).is_file())
        else (DEFAULT_AGENT_PYTHON if DEFAULT_AGENT_PYTHON.is_file() else Path(sys.executable))
    )
    native_cfg: dict[str, Any] = {
        "executor": executor,
        "host_source": str(host_source),
        "host_python": str(host_python),
        "python": str(py_path),
        "python_bin": str(py_path.parent),
        "threads": 4,
        "memory_gib": 16,
        "cpu_slot": 0,
        "public_hosts": [],
        "readonly_paths": [],
        "strict_readonly_mounts": bool(strict_readonly_mounts),
        "allow_writable_control": bool(allow_writable_control),
        "readonly_git_metadata": bool(readonly_git_metadata),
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


def _subscription_invocation_key(evidence_dir: Path, invocation_id: str | None = None) -> str:
    ev_dir = Path(evidence_dir).resolve()
    if invocation_id and str(invocation_id).strip():
        return f"inv:{str(invocation_id).strip()}"
    req_doc = _safe_read_json(ev_dir / "HOST_REQUEST.json")
    if isinstance(req_doc, dict) and isinstance(req_doc.get("session"), str) and req_doc["session"].strip():
        return f"session:{req_doc['session'].strip()}"
    res_doc = _safe_read_json(ev_dir / "RESULT.json")
    if isinstance(res_doc, dict) and isinstance(res_doc.get("session_id"), str) and res_doc["session_id"].strip():
        return f"session:{res_doc['session_id'].strip()}"
    return f"dir:{ev_dir}"


def _record_subscription_usage_from_evidence(
    budget: Any,
    owner: str,
    model_name: str,
    evidence_dir: Path,
    *,
    invocation_id: str | None = None,
) -> int:
    """Backfill `COST.json` from Codex subscription `events.jsonl` (`turn.completed.usage`) or `EXIT.json`.

    Deduplicates per unique native invocation across restarts/reruns so interrupted runs never double-count.
    """
    if budget is None or not hasattr(budget, "record_external_usage"):
        return 0
    ev_dir = Path(evidence_dir).resolve()
    inv_key = _subscription_invocation_key(ev_dir, invocation_id=invocation_id)
    dedup_path = Path(getattr(budget, "root", ev_dir.parent)) / ".cost_backfill_keys.json"
    recorded_keys: set[str] = set()
    if dedup_path.is_file():
        prev_doc = _safe_read_json(dedup_path)
        if isinstance(prev_doc, dict) and isinstance(prev_doc.get("keys"), list):
            recorded_keys = {str(k) for k in prev_doc["keys"] if isinstance(k, str)}
    if inv_key in recorded_keys:
        return 0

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

    if recorded == 0 and isinstance(exit_doc, dict) and isinstance(exit_doc.get("usage"), dict):
        if budget.record_external_usage(
            owner,
            model_name,
            exit_doc["usage"],
            upstream="codex_subscription",
            started_epoch=started,
            ended_epoch=ended,
        ):
            recorded += 1

    if recorded > 0:
        recorded_keys.add(inv_key)
        try:
            dedup_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = dedup_path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps({"keys": sorted(recorded_keys)}, indent=2) + "\n", encoding="utf-8")
            os.replace(tmp, dedup_path)
        except OSError:
            pass
    return recorded


def _tracked_control_files(worktree_dir: Path) -> set[str]:
    """Return tracked git paths under `control/` in `worktree_dir` (non-empty for Host repo, empty for Agent repo)."""
    out = subprocess.check_output(
        tcb_gate._candidate_git_cmd(worktree_dir, "ls-files", "--", "control"),
        text=True,
        env=tcb_gate._candidate_git_env(),
    )
    return {ln.strip().replace("\\", "/") for ln in out.splitlines() if ln.strip()}


def _is_sandbox_scratch_rel(rel: str, *, tracked_control: set[str]) -> bool:
    rel_norm = rel.strip().replace("\\", "/").lstrip("./").rstrip("/")
    if not rel_norm:
        return True
    top = rel_norm.split("/", 1)[0]
    if top in _ALWAYS_SCRATCH_NAMES or rel_norm in _ALWAYS_SCRATCH_NAMES:
        return True
    if top == "control":
        if not tracked_control:
            # Agent repo has zero tracked files under control/: whole directory is Host runtime scratch.
            return True
        if rel_norm in tracked_control:
            return False
        if rel_norm in _HOST_CONTROL_RUNTIME_FILES:
            return True
        if any(rel_norm.startswith(pref) for pref in _HOST_CONTROL_RUNTIME_PREFIXES):
            return True
        return False
    return False


def _clean_sandbox_scratch(worktree_dir: Path) -> None:
    """Remove Host sandbox artifacts from an isolated Git worktree while preserving tracked Host `control/` sources."""
    tracked_control = _tracked_control_files(worktree_dir)
    for name in _ALWAYS_SCRATCH_NAMES:
        p = worktree_dir / name
        if p.is_symlink():
            try:
                p.unlink()
            except OSError:
                pass
        elif p.is_dir():
            shutil.rmtree(p, ignore_errors=True)
        elif p.exists():
            try:
                p.unlink()
            except OSError:
                pass

    ctrl_dir = worktree_dir / "control"
    if not tracked_control:
        if ctrl_dir.is_symlink():
            try:
                ctrl_dir.unlink()
            except OSError:
                pass
        elif ctrl_dir.is_dir():
            shutil.rmtree(ctrl_dir, ignore_errors=True)
    elif ctrl_dir.is_dir() and not ctrl_dir.is_symlink():
        # Host repo: NEVER delete control/ or any tracked file inside it; remove only untracked runtime metadata files.
        for child in list(ctrl_dir.iterdir()):
            rel_norm = f"control/{child.name}"
            if rel_norm in tracked_control:
                continue
            if rel_norm in _HOST_CONTROL_RUNTIME_FILES or any(
                rel_norm.startswith(pref) for pref in _HOST_CONTROL_RUNTIME_PREFIXES
            ):
                if child.is_symlink() or child.is_file():
                    try:
                        child.unlink()
                    except OSError:
                        pass


def _git_dirty_entries(worktree_dir: Path) -> list[str]:
    tracked_control = _tracked_control_files(worktree_dir)
    out = subprocess.check_output(
        tcb_gate._candidate_git_cmd(worktree_dir, "status", "--porcelain", "--untracked-files=all"),
        text=True,
        env=tcb_gate._candidate_git_env(),
    )
    res: list[str] = []
    for ln in out.splitlines():
        if not ln.strip():
            continue
        rel = ln[3:].strip()
        if " -> " in rel:
            rel = rel.split(" -> ", 1)[1].strip()
        if _is_sandbox_scratch_rel(rel, tracked_control=tracked_control):
            continue
        res.append(rel)
    return res


def _remove_unused_worktree(
    repo_root: Path,
    worktree_dir: Path,
    branch: str,
    *,
    isolated_clone: bool | None = None,
) -> None:
    wt = Path(worktree_dir)
    if wt.is_symlink():
        try:
            wt.unlink()
        except OSError:
            pass
        return
    if isolated_clone is True or (isolated_clone is None and (wt / ".git").is_dir()):
        # Self-contained isolated clone: ONLY remove its own directory; NEVER mutate host repo_root or delete branches.
        if wt.exists():
            shutil.rmtree(wt, ignore_errors=True)
        return
    subprocess.run(["git", "-C", str(repo_root), "worktree", "remove", "--force", str(wt)], capture_output=True, check=False)
    subprocess.run(["git", "-C", str(repo_root), "branch", "-D", branch], capture_output=True, check=False)
    if wt.exists():
        shutil.rmtree(wt, ignore_errors=True)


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

    _validate_readonly_tree_boundary(
        out_dir,
        tree_path,
        mode=mode,
        dry_run_no_apply_tree=bool(dry_run_no_apply_tree),
    )

    run_roots = [Path(r).resolve() for r in run_roots]
    out_dir = Path(out_dir).resolve()
    repo_root = Path(repo_root).resolve() if repo_root else _KA_DIR.parents[1]
    tag = proposal_id or f"u-auto-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}"
    wave_dir = out_dir / "wave-pack"

    # Step 1a: Discover earlier historical trajectories of the SAME competition first, then collect the
    # complete union of forbidden roots (runs + earlier runs + explicit --extra-evidence) BEFORE reading
    # prior tree / seeding ledger / building wave-pack / grounding / mounts.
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

    all_forbidden_ro = _collect_all_forbidden_ro_roots(
        run_roots,
        earlier_runs,
        extra_evidence_paths=extra_evidence_paths,
    )

    # Fail-closed on forbidden or private tree_path BEFORE creating outputs, reading prior tree, or seeding ledger.
    resolved_tree_path: Path | None = None
    if tree_path is not None:
        raw_tree_p = Path(tree_path)
        if raw_tree_p.is_symlink():
            raise ValueError(f"Refusing symlink tree_path: {raw_tree_p}")
        resolved_tree_path = raw_tree_p.resolve()
        if (
            _is_excluded_evidence_path(raw_tree_p)
            or _is_excluded_evidence_path(resolved_tree_path)
            or _is_inside_forbidden(resolved_tree_path, all_forbidden_ro)
        ):
            raise ValueError(f"Refusing forbidden or private tree_path: {tree_path}")

    out_dir.mkdir(parents=True, exist_ok=True)
    if earlier_runs:
        earlier_index = build_earlier_trajectories_index(
            earlier_runs,
            out_dir / "earlier-index",
            forbidden_roots=all_forbidden_ro,
        )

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
            resolved_tree_path.parent / "LINEAGE_LEDGER.json"
            if resolved_tree_path is not None
            else None
        )
        # In proposal-only or dry-run mode, NEVER write outside out_dir (seed read-only if prior ledger exists).
        if mode in ("tree-only", "full") and resolved_tree_path is not None and not dry_run_no_apply_tree:
            lineage_ledger_path = resolved_tree_path.parent / "LINEAGE_LEDGER.json"
            seed_ledger = None
        else:
            lineage_ledger_path = out_dir / "LINEAGE_LEDGER.json"
            if prior_sibling_ledger is not None and prior_sibling_ledger.is_symlink():
                raise ValueError(f"Refusing symlink prior sibling ledger: {prior_sibling_ledger}")
            seed_ledger = prior_sibling_ledger if (prior_sibling_ledger and prior_sibling_ledger.is_file()) else None
        lineage_ledger = build_lineage_ledger(
            [*earlier_runs, *run_roots],
            lineage_ledger_path,
            seed_ledger_path=seed_ledger,
            forbidden_roots=all_forbidden_ro,
        )

    grounding = extract_grounding_facts(
        [*earlier_runs, *run_roots],
        prior_tree_path=resolved_tree_path,
        extra_evidence_paths=[
            wave_dir / "CV_LB_CALIBRATION.json",
            wave_dir / "DIAGNOSIS.json",
            *([Path(earlier_index["json_path"])] if earlier_index else []),
            *([lineage_ledger_path] if (lineage_ledger_path and lineage_ledger_path.is_file()) else []),
            *safe_extra_grounding_files,
        ],
        forbidden_roots=all_forbidden_ro,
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
        native_python: Path | None = None,
        allow_writable_control: bool = False,
        readonly_git_metadata: bool = False,
        turn_deadline: float | None = None,
        invocation_id: str | None = None,
    ) -> tuple[int, dict[str, Any] | None]:
        eff_deadline = deadline_epoch if turn_deadline is None else min(deadline_epoch, turn_deadline)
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
            optional_extras = {
                "extra_env": extra_env,
                "native_python": native_python,
                "allow_writable_control": allow_writable_control,
                "readonly_git_metadata": readonly_git_metadata,
                "turn_deadline": eff_deadline,
            }
            try:
                sig = inspect.signature(turn_runner)
                has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
                for k_opt, v_opt in optional_extras.items():
                    if k_opt in sig.parameters or has_varkw:
                        if k_opt == "extra_env" or k_opt in sig.parameters:
                            kwargs[k_opt] = v_opt
            except (TypeError, ValueError):
                pass
            return turn_runner(**kwargs)
        assert budget is not None
        budget.owner_models[owner] = model_cfg
        budget.owner_phases[owner] = "u_postmortem"
        budget.owner_deadlines[owner] = eff_deadline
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
            deadline_epoch=eff_deadline,
            extra_env=extra_env,
            forbidden_roots=all_forbidden_ro,
            native_python=native_python,
            strict_readonly_mounts=True,
            allow_writable_control=allow_writable_control,
            readonly_git_metadata=readonly_git_metadata,
        )
        if model_cfg.get("auth_mode") == "chatgpt":
            _record_subscription_usage_from_evidence(
                budget,
                owner,
                model_cfg["name"],
                evidence,
                invocation_id=invocation_id,
            )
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
        if mode in ("tree-only", "full") and resolved_tree_path is not None:
            validation: dict[str, Any] = {"passed": False, "errors": ["not_run"]}
            tree_return: dict[str, Any] | None = None
            repair_errors: list[str] | None = None

            for attempt in (1, 2):
                inv_id = uuid.uuid4().hex[:8]
                attempt_ws = _prepare_attempt_workspace(out_dir, "tree_ws", attempt)
                ro_tree: list[str] = [str(wave_dir)]
                darvin_ctx_tree: list[Path] = []
                for r in run_roots:
                    ro_tree.extend(_expand_non_ancestor_ro_paths(r, attempt_ws, forbidden_roots=all_forbidden_ro))
                    for dp in _collect_darvin_round_ro_paths(r, attempt_ws, forbidden_roots=all_forbidden_ro):
                        if dp not in darvin_ctx_tree:
                            darvin_ctx_tree.append(dp)
                        ro_tree.append(str(dp))
                for r in earlier_runs[-10:]:
                    ro_tree.extend(_expand_non_ancestor_ro_paths(r, attempt_ws, forbidden_roots=all_forbidden_ro))
                if earlier_index:
                    ro_tree.extend(_expand_non_ancestor_ro_paths(Path(earlier_index["md_path"]).parent, attempt_ws, forbidden_roots=all_forbidden_ro))
                if (
                    resolved_tree_path.is_file()
                    and not resolved_tree_path.is_relative_to(attempt_ws)
                    and not _is_excluded_evidence_path(resolved_tree_path)
                    and not _is_inside_forbidden(resolved_tree_path, all_forbidden_ro)
                ):
                    ro_tree.append(str(resolved_tree_path))
                if lineage_ledger_path and lineage_ledger_path.is_file() and not lineage_ledger_path.is_relative_to(attempt_ws):
                    ro_tree.append(str(lineage_ledger_path))
                extra_tree_entries, extra_tree_mounts = _collect_safe_extra_evidence_paths(
                    safe_extra_entries,
                    workspace=attempt_ws,
                    forbidden_roots=all_forbidden_ro,
                )
                ro_tree.extend(extra_tree_mounts)
                ro_tree = list(dict.fromkeys(ro_tree))

                ev_dir = out_dir / "evidence" / f"tree_compiler_attempt_{attempt}_{inv_id}"
                out_json = attempt_ws / f"TREE_RETURN_{attempt}.json"
                prompt = _build_tree_prompt(
                    wave_pack_dir=wave_dir,
                    run_roots=run_roots,
                    prior_tree_path=resolved_tree_path if resolved_tree_path.is_file() else None,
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
                    workspace=attempt_ws,
                    evidence=ev_dir,
                    prompt=prompt,
                    schema=_tree_compiler_schema(),
                    output_path=out_json,
                    readonly_paths=ro_tree,
                    tools_str="Read,Edit,Bash",
                    invocation_id=f"u-tree-{attempt}-{inv_id}",
                )
                tree_return = ret
                verified_ws = _verify_controlled_workspace_root(attempt_ws, out_dir)
                rel_tree_target = str(ret.get("tree_file")) if (isinstance(ret, dict) and ret.get("tree_file")) else "COMPETITION_TREE.md"
                if rc == 0:
                    ok_read, cand_tree_file, new_text, read_err = _safe_read_regular_file_in_root(verified_ws, rel_tree_target)
                    if not ok_read or new_text is None:
                        repair_errors = [read_err or f"Attempt {attempt} did not write COMPETITION_TREE.md"]
                        continue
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
                            applied = apply_validated_tree(resolved_tree_path, new_text, out_dir, validation)
                            applied["agent_return"] = tree_return
                            receipt["track_b_tree"] = applied
                        break
                    repair_errors = list(validation["errors"])
                else:
                    repair_errors = [f"Attempt {attempt} failed (rc={rc}) or did not write COMPETITION_TREE.md"]
            else:
                receipt["track_b_tree"] = {
                    "applied": False,
                    "preserved_prior_tree": resolved_tree_path.is_file(),
                    "validation": validation,
                    "agent_return": tree_return,
                }

        # ------------------------------------------------------------------
        # Track A/C: Generic Code Bugfix + Global P/M -> Isolated PR Bundle
        # (Runs BEFORE Track D in `full` mode so Track D never starves legacy A/C exit budget.)
        # ------------------------------------------------------------------
        if mode in ("pr-only", "full"):
            wt_dir = out_dir / "pr_worktree"
            diag_json = wave_dir / "DIAGNOSIS.json"
            cand_python_hint = _select_repo_python(
                repo_root,
                repo_root,
                venv_python=Path(venv_python),
                host_python=Path(host_python),
            )
            prep = u_sys.prepare_worktree(
                repo_root=repo_root,
                base_ref=base_ref,
                proposal_id=tag,
                worktree_dir=wt_dir,
                diagnosis_path=diag_json,
                scope=scope,
                venv_python=cand_python_hint,
            )
            is_isolated_clone = bool(prep.get("isolated_clone", True))
            cand_python = _select_repo_python(
                wt_dir,
                repo_root,
                venv_python=Path(venv_python),
                host_python=Path(host_python),
            )
            is_host_candidate = (
                tcb_gate._detect_repo_role(wt_dir, default="host" if scope == "host_ops_l2" else "agent") == "host"
                or bool(_tracked_control_files(wt_dir))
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
                if not gm_p.is_relative_to(wt_dir) and not _is_excluded_evidence_path(gm_p) and not _is_inside_forbidden(gm_p, all_forbidden_ro):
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
            gen_inv_id = uuid.uuid4().hex[:8]
            gen_out = wt_dir / "U_GENERIC_RETURN.json"
            gen_ev = out_dir / "evidence" / f"generic_auditor_{gen_inv_id}"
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
                native_python=cand_python,
                allow_writable_control=is_host_candidate,
                readonly_git_metadata=True,
                invocation_id=f"u-generic-auditor-{gen_inv_id}",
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
            proposed_m_rejected_err: str | None = None
            proposed_m_text: str | None = None
            if proposed_m_src.is_symlink():
                proposed_m_rejected_err = "Rejected symlink PROPOSED_GLOBAL_M_INDEX.md inside candidate worktree"
            elif proposed_m_src.exists():
                ok_m, _m_res, m_txt, m_err = _safe_read_regular_file_in_root(wt_dir, "PROPOSED_GLOBAL_M_INDEX.md")
                if ok_m and m_txt is not None:
                    proposed_m_text = m_txt
                else:
                    proposed_m_rejected_err = m_err or "Rejected non-regular PROPOSED_GLOBAL_M_INDEX.md"
            has_proposed_m = proposed_m_text is not None or proposed_m_rejected_err is not None
            dirty_repo_files = _git_dirty_entries(wt_dir)

            if (not ret_g.get("pr_needed")) and (not dirty_repo_files) and (not has_proposed_m):
                _remove_unused_worktree(repo_root, wt_dir, prep["branch"], isolated_clone=is_isolated_clone)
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
                _clean_sandbox_scratch(wt_dir)
                dirty_after_clean = _git_dirty_entries(wt_dir)
                if (not dirty_after_clean) and (proposed_m_text is None) and (proposed_m_rejected_err is None):
                    # Guard against empty proposals (e.g. pr_needed=true with no tracked code diff and no Global M file).
                    _remove_unused_worktree(repo_root, wt_dir, prep["branch"], isolated_clone=is_isolated_clone)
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
                    if proposed_m_rejected_err is not None:
                        global_m_check = {
                            "passed": False,
                            "kind": "M",
                            "bytes": 0,
                            "max_bytes": DEFAULT_GLOBAL_M_MAX_BYTES,
                            "leaks": [],
                            "errors": [proposed_m_rejected_err],
                        }
                    elif proposed_m_text is not None:
                        global_m_cand = pr_review_dir / "PROPOSED_GLOBAL_M_INDEX.md"
                        global_m_cand.write_text(proposed_m_text, encoding="utf-8")
                        cand_m_text = proposed_m_text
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
                    if p_rel in dirty_after_clean and (wt_dir / p_rel).is_file() and not (wt_dir / p_rel).is_symlink():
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
                        git_env = tcb_gate._candidate_git_env()
                        subprocess.run(tcb_gate._candidate_git_cmd(wt_dir, "add", "-A"), check=True, env=git_env)
                        title = (ret_g.get("title") or f"u-pr({tag}): generic improvement").splitlines()[0][:120]
                        subprocess.run(
                            tcb_gate._candidate_git_cmd(
                                wt_dir,
                                "-c", "user.name=rsi-u-agent",
                                "-c", "user.email=rsi-u-agent@local",
                                "commit", "-m", title,
                            ),
                            check=True,
                            capture_output=True,
                            text=True,
                            env=git_env,
                        )
                        head_commit = subprocess.check_output(
                            tcb_gate._candidate_git_cmd(wt_dir, "rev-parse", "HEAD"), text=True, env=git_env
                        ).strip()
                        diff_stat = subprocess.check_output(
                            tcb_gate._candidate_git_cmd(wt_dir, "diff", "--stat", f"{prep['base_commit']}..{head_commit}"),
                            text=True,
                            env=git_env,
                        )
                        patch_txt = subprocess.check_output(
                            tcb_gate._candidate_git_cmd(wt_dir, "diff", f"{prep['base_commit']}..{head_commit}"),
                            text=True,
                            env=git_env,
                        )
                        patch_path = pr_review_dir / "code.patch"
                        patch_path.write_text(patch_txt, encoding="utf-8")

                        # Delegate objective verification strictly to frozen L3 tcb_gate.py
                        verify_kwargs: dict[str, Any] = {
                            "worktree": wt_dir,
                            "base_ref": prep["base_commit"],
                            "venv_python": cand_python,
                            "out_dir": pr_review_dir / "tcb_verify",
                            "scope": effective_scope,
                        }
                        try:
                            v_sig = inspect.signature(tcb_gate.verify_worktree)
                            if "candidate_pythonpath" in v_sig.parameters:
                                verify_kwargs["candidate_pythonpath"] = gen_pp_parts
                        except (TypeError, ValueError):
                            pass
                        verify_report = tcb_gate.verify_worktree(**verify_kwargs)
                    else:
                        # Only Global M proposed (or rejected symlink); remove unused repo worktree cleanly
                        _remove_unused_worktree(repo_root, wt_dir, prep["branch"], isolated_clone=is_isolated_clone)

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

        # ------------------------------------------------------------------
        # Third Exit (Track D): Read-Only Human-Approved Round Upgrade Proposal
        # Runs AFTER Track A/C in `full` mode using remaining budget, with isolated failure handling
        # so Track D exceptions NEVER skip Track A/C or prevent RUN_U_RECEIPT.json from writing.
        # ------------------------------------------------------------------
        if mode in ("proposal-only", "full"):
            prop_val: dict[str, Any] = {"passed": False, "errors": ["not_run"]}
            prop_return: dict[str, Any] | None = None
            try:
                remaining_for_d = deadline_epoch - time.time()
                if mode == "full" and turn_runner is None and remaining_for_d < 15.0:
                    receipt["track_d_proposal"] = {
                        "generated": False,
                        "skipped": True,
                        "reason": "budget_exhausted_after_track_ac",
                        "requires_human_approval": True,
                        "proposal_md": None,
                        "proposal_json": None,
                        "validation": {"passed": False, "errors": ["Skipped Track D: remaining deadline budget exhausted after Track A/C"]},
                        "agent_return": None,
                    }
                else:
                    prop_repair_errors: list[str] | None = None
                    for attempt in (1, 2):
                        inv_id = uuid.uuid4().hex[:8]
                        attempt_ws = _prepare_attempt_workspace(out_dir, "proposal_ws", attempt)
                        ro_prop: list[str] = [str(wave_dir)]
                        darvin_ctx_prop: list[Path] = []
                        for r in run_roots:
                            ro_prop.extend(_expand_non_ancestor_ro_paths(r, attempt_ws, forbidden_roots=all_forbidden_ro))
                            for dp in _collect_darvin_round_ro_paths(r, attempt_ws, forbidden_roots=all_forbidden_ro):
                                if dp not in darvin_ctx_prop:
                                    darvin_ctx_prop.append(dp)
                                ro_prop.append(str(dp))
                        if earlier_index:
                            ro_prop.extend(_expand_non_ancestor_ro_paths(Path(earlier_index["md_path"]).parent, attempt_ws, forbidden_roots=all_forbidden_ro))
                        if (
                            resolved_tree_path is not None
                            and resolved_tree_path.is_file()
                            and not resolved_tree_path.is_relative_to(attempt_ws)
                            and not _is_excluded_evidence_path(resolved_tree_path)
                            and not _is_inside_forbidden(resolved_tree_path, all_forbidden_ro)
                        ):
                            ro_prop.append(str(resolved_tree_path))
                        if lineage_ledger_path and lineage_ledger_path.is_file() and not lineage_ledger_path.is_relative_to(attempt_ws):
                            ro_prop.append(str(lineage_ledger_path))
                        extra_prop_entries, extra_prop_mounts = _collect_safe_extra_evidence_paths(
                            safe_extra_entries,
                            workspace=attempt_ws,
                            forbidden_roots=all_forbidden_ro,
                        )
                        ro_prop.extend(extra_prop_mounts)
                        ro_prop = list(dict.fromkeys(ro_prop))

                        prop_ev = out_dir / "evidence" / f"upgrade_proposal_attempt_{attempt}_{inv_id}"
                        prop_out_json = attempt_ws / f"PROPOSAL_RETURN_{attempt}.json"
                        prop_prompt = _build_upgrade_proposal_prompt(
                            wave_pack_dir=wave_dir,
                            run_roots=run_roots,
                            tree_path=resolved_tree_path if (resolved_tree_path and resolved_tree_path.is_file()) else None,
                            lineage_ledger_path=lineage_ledger_path,
                            extra_evidence_files=extra_prop_entries,
                            darvin_context_files=darvin_ctx_prop,
                            proposal_max_bytes=DEFAULT_PROPOSAL_MAX_BYTES,
                            repair_feedback=prop_repair_errors,
                        )
                        rc_p, ret_p = _run_turn(
                            owner=f"u-upgrade-proposal-{attempt}",
                            workspace=attempt_ws,
                            evidence=prop_ev,
                            prompt=prop_prompt,
                            schema=_upgrade_proposal_schema(),
                            output_path=prop_out_json,
                            readonly_paths=ro_prop,
                            tools_str="Read,Edit,Bash",
                            invocation_id=f"u-upgrade-proposal-{attempt}-{inv_id}",
                        )
                        prop_return = ret_p
                        verified_ws = _verify_controlled_workspace_root(attempt_ws, out_dir)
                        fixed_prop_file = verified_ws / "ROUND_UPGRADE_PROPOSAL.md"
                        prop_path_ok = True
                        if isinstance(ret_p, dict) and ret_p.get("proposal_file"):
                            raw_cp = Path(str(ret_p["proposal_file"]))
                            cand_cp = raw_cp if raw_cp.is_absolute() else (verified_ws / raw_cp)
                            if (
                                cand_cp.is_symlink()
                                or _has_symlink_component_between(cand_cp, verified_ws)
                                or not cand_cp.resolve(strict=False).is_relative_to(verified_ws)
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
                        if prop_path_ok and rc_p == 0:
                            if not isinstance(ret_p, dict):
                                prop_val = {
                                    "passed": False,
                                    "bytes": 0,
                                    "max_bytes": DEFAULT_PROPOSAL_MAX_BYTES,
                                    "errors": ["Missing structured agent_return object (status='generated' required)"],
                                }
                                prop_repair_errors = list(prop_val["errors"])
                                continue
                            if ret_p.get("status") != "generated":
                                prop_val = {
                                    "passed": False,
                                    "bytes": 0,
                                    "max_bytes": DEFAULT_PROPOSAL_MAX_BYTES,
                                    "errors": [f"Proposal not published because agent_return status={ret_p.get('status')!r} (expected 'generated')"],
                                }
                                prop_repair_errors = list(prop_val["errors"])
                                continue
                            ok_prop_read, _p_res, prop_text, prop_read_err = _safe_read_regular_file_in_root(
                                verified_ws, "ROUND_UPGRADE_PROPOSAL.md"
                            )
                            if not ok_prop_read or prop_text is None:
                                prop_val = {
                                    "passed": False,
                                    "bytes": 0,
                                    "max_bytes": DEFAULT_PROPOSAL_MAX_BYTES,
                                    "errors": [prop_read_err or "Did not write regular UTF-8 ROUND_UPGRADE_PROPOSAL.md"],
                                }
                                prop_repair_errors = list(prop_val["errors"])
                                continue
                            prop_val = validate_upgrade_proposal(
                                prop_text,
                                agent_return=ret_p,
                                max_bytes=DEFAULT_PROPOSAL_MAX_BYTES,
                            )
                            if prop_val["passed"]:
                                final_prop_md = out_dir / "ROUND_UPGRADE_PROPOSAL.md"
                                final_prop_json = out_dir / "ROUND_UPGRADE_PROPOSAL.json"
                                if final_prop_md.is_symlink() or final_prop_json.is_symlink():
                                    raise ValueError("Refusing symlink Track D output target in out_dir")
                                final_prop_md.write_text(prop_text, encoding="utf-8")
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
                            prop_val = {
                                "passed": False,
                                "bytes": 0,
                                "max_bytes": DEFAULT_PROPOSAL_MAX_BYTES,
                                "errors": [f"Attempt {attempt} failed (rc={rc_p}) or did not write ROUND_UPGRADE_PROPOSAL.md"],
                            }
                            prop_repair_errors = list(prop_val["errors"])
                    else:
                        receipt["track_d_proposal"] = {
                            "generated": False,
                            "requires_human_approval": True,
                            "proposal_md": None,
                            "proposal_json": None,
                            "validation": prop_val,
                            "agent_return": prop_return,
                        }
            except Exception as exc_d:
                receipt["track_d_proposal"] = {
                    "generated": False,
                    "requires_human_approval": True,
                    "proposal_md": None,
                    "proposal_json": None,
                    "error": f"{type(exc_d).__name__}: {exc_d}",
                    "validation": prop_val,
                    "agent_return": prop_return,
                }
    finally:
        if budget is not None:
            budget.close()

    receipt["completed_utc"] = datetime.now(timezone.utc).isoformat()
    receipt_out = out_dir / "RUN_U_RECEIPT.json"
    if receipt_out.is_symlink():
        raise ValueError(f"Refusing symlink RUN_U_RECEIPT.json: {receipt_out}")
    receipt_out.write_text(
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
    _validate_readonly_tree_boundary(
        out_dir,
        tree_path,
        mode=mode,
        dry_run_no_apply_tree=bool(run_u_kwargs.get("dry_run_no_apply_tree", False)),
    )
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
