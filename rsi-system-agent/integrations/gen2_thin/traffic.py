"""Bind the sealed Traffic scorer on GPU16 and share the public development view."""

from pathlib import Path
import os
import re
import shutil
import subprocess
import tempfile

from gen2_harness.resources import ResourceLimits
from integrations.gen2_ops._host import locked, read_object, write_object
from scripts.gen2_traffic_judge import TrafficJudge, case_inputs

from .boundary import DISK4, LOCAL, local_private, private_directory
from .progress import sanitize_line

CASE = DISK4 / "rsi-replay-eval-20261205/traffic-flow"
DEFAULT_DEV_BRIEF = CASE / "gen2-runs/20261205T1604Z-gpu52-g2-pi-sol-stream/briefs/DEV_BRIEF.md"
JUDGE_CASE = LOCAL / "gen2-traffic-frozen"
RULER = ("S_state", "2030-11-public-dev", 0)
_PRIVATE_PATH_RE = re.compile(r"(/mnt/zt/local/[^\s'\",;]+|/home/[^\s'\",;]+/\.local/state/[^\s'\",;]+)")

# Factual inventory of the sealed GPU16 Traffic judge Python environment (/usr/bin/python3.10 + /traffic-runtime)
JUDGE_RUNTIME_FACTS = (
    "Python 3.10.12, CPU-only (CUDA_VISIBLE_DEVICES='', no GPU, no network, OMP_NUM_THREADS=4 for state / 1 for queue); "
    "preinstalled ML/scientific packages in /traffic-runtime: numpy==2.2.6, pandas==2.3.3, pyarrow==25.0.1, "
    "scipy==1.15.3, scikit-learn==1.7.2, lightgbm==4.7.0, joblib==1.6.0, cloudpickle==3.1.2. "
    "NOT installed in the isolated judge: torch, xgboost, catboost, onnxruntime."
)


def stage_dev_brief(case: Path, dest_dir: Path, *, source_brief: Path | None = None) -> Path | None:
    """Stage read-only legal-public-history DEV_BRIEF.md into dest_dir (zero hidden-truth leakage)."""
    dest = Path(dest_dir) / "DEV_BRIEF.md"
    if dest.is_file():
        dest.chmod(0o444)
        return dest
    candidates = [p for p in (source_brief, Path(case) / "DEV_BRIEF.md", DEFAULT_DEV_BRIEF) if p is not None]
    for src in candidates:
        src_path = Path(src)
        if src_path.is_file() and not src_path.is_symlink():
            shutil.copy2(src_path, dest)
            dest.chmod(0o444)
            return dest
    return None


def task_briefing(case: Path) -> str:
    """Build factual, zero-steering Traffic Flow task briefing with read-only contract text."""
    contract_text = (Path(case) / "CANDIDATE_CONTRACT.md").read_text(encoding="utf-8").strip()
    header = (
        "## Task Briefing (IEEE TrafficFlowBench — Replay Mode)\n"
        "- **Task Contract (read-only)**: `/inputs/CANDIDATE_CONTRACT.md` "
        "(mirrored at `/inputs/gen2/CANDIDATE_CONTRACT.md` and reproduced in full below).\n"
        "- **Primary Metric (Ruler)**: `S_state` (**maximize**, range `[0, 1]`).\n"
        "- **What `rsi eval` Evaluates**:\n"
        "  1. **Score stage**: runs `/work/candidate/replay.py state` in an isolated offline judge namespace on the "
        "fixed public dev split (`2030-11-public-dev`) and returns `dev_score` (`S_state`) plus `telemetry` "
        "(`eval_wall_sec`, `sample_count`, `ms_per_sample`, `peak_vram_mb`, and aggregate non-leaky `error_slices`: "
        "`by_regime`, `by_corridor`, and `worst_slices` with `S_state`, `S_speed`, `S_flow`, `speed_rmse_kmh`, "
        "`flow_rmse_vph_per_lane`, `n`).\n"
        "  2. **Delivery probe stage**: runs the fast dev delivery & Task-2 queue prefix-invariance probe "
        "(`probe_ok`, `delivery_probe_ok`, `queue_prefix_invariant`, `blackout_rows_checked`, "
        "`queue_cells_checked`, `official_rows`). Full 5-fold official holdout delivery is **deferred until after "
        "the session seals** (`official_5fold_delivery: \"deferred_to_post_run_seal\"`).\n"
        "- **Workspace & Hardware / Judge Runtime Boundary (Factual)**:\n"
        "  - Writable candidate bundle: `/work/candidate/` (entry point `/work/candidate/replay.py`).\n"
        "  - Fixed public development data (read-only): `/development` (`key.parquet` and `corridors/<panel>/...`).\n"
        "  - Fast local scratch & temp: `/scratch` (`/tmp` and `/var/tmp` are backed by `/scratch`).\n"
        "  - **Dev Box (training / EDA / weight export)**: attached GPU (check `nvidia-smi` / `rsi gpu`) + "
        "`/scratch/venv` pre-linked to `ml-py311-full` (Python 3.11: PyTorch/CUDA, LightGBM, XGBoost, CatBoost, "
        "scikit-learn, SciPy, pandas, pyarrow, ONNX, etc.).\n"
        f"  - **Isolated Judge (`replay.py` execution)**: {JUDGE_RUNTIME_FACTS} "
        "Any model trained with GPU libraries in the dev box (e.g., PyTorch/XGBoost/CatBoost) must export lightweight "
        "weights/inference code runnable with NumPy/SciPy, scikit-learn, or LightGBM inside `/work/candidate/replay.py`.\n"
    )
    return f"{header}\n{contract_text}\n"


def _sanitize_failure_reason(text: str) -> str:
    masked = _PRIVATE_PATH_RE.sub("[host-private]", str(text or ""))
    return sanitize_line(masked, max_len=240) or "delivery_probe_failed"


def format_probe_delivery(receipt: dict, *, failure_reason: str | None = None) -> dict:
    """Format honest factual Traffic dev delivery probe telemetry (never misleading delivery_ready=false)."""
    raw_reason = _sanitize_failure_reason(failure_reason) if failure_reason else None
    probe_ok = bool(receipt.get("probe_ok")) and bool(receipt.get("queue_prefix_invariant")) and not raw_reason
    if not probe_ok and not raw_reason:
        reasons = []
        if receipt.get("queue_prefix_invariant") is False:
            reasons.append("queue_prefix_invariant=false")
        if receipt.get("probe_ok") is False:
            reasons.append("probe_ok=false")
        if not int(receipt.get("blackout_rows_checked") or 0):
            reasons.append("blackout_rows_checked=0")
        raw_reason = "; ".join(reasons) or "delivery_probe_failed"
    out = {
        "probe_ok": probe_ok,
        "delivery_probe_ok": probe_ok,
        "queue_prefix_invariant": bool(receipt.get("queue_prefix_invariant")),
        "blackout_rows_checked": int(receipt.get("blackout_rows_checked") or 0),
        "blackout_slots_checked": int(receipt.get("blackout_slots_checked") or 0),
        "queue_cells_checked": int(receipt.get("queue_cells_checked") or 0),
        "official_rows": int(receipt.get("official_rows") or 0),
        "official_5fold_delivery": "deferred_to_post_run_seal" if probe_ok else "blocked_by_probe_failure",
        "delivery_note": (
            "Dev delivery & Task-2 prefix-invariance probe PASSED; full 5-fold official delivery runs after session seals."
            if probe_ok
            else f"Dev delivery probe FAILED: {raw_reason}"
        ),
    }
    if raw_reason:
        out["failure_reason"] = raw_reason
    return out


def prepare_case(source, destination):
    source, destination = Path(source).resolve(strict=True), local_private(destination)
    if not source.is_relative_to(DISK4) or not destination.is_relative_to(LOCAL):
        raise ValueError("Traffic import links public data on the GPU16 NVMe")
    source_alias = Path("/mnt/disk4/zengzhitao") / source.relative_to(DISK4)
    local_alias = Path("/mnt/disk4/zengzhitao-local")
    if not source.samefile(source_alias) or not LOCAL.samefile(local_alias):
        raise ValueError("Traffic public hardlink paths do not share the local NVMe")
    with locked(destination.with_suffix(".lock")):
        if destination.exists():
            case_inputs(destination)
            read_object(destination / "development/GEN2_JUDGE.json", "Traffic development receipt")
            return destination
        with tempfile.TemporaryDirectory(prefix="gen2-traffic-import-", dir=LOCAL) as directory:
            staged = Path(directory) / "case"
            staged.mkdir(mode=0o700)
            # Public inputs are linked from the frozen snapshot. Grader and hidden data get private inodes.
            def link_public(src, dst):
                src = source_alias / Path(src).relative_to(source)
                dst = local_alias / Path(dst).relative_to(LOCAL)
                os.link(src, dst)
                return dst

            shutil.copytree(source / "inputs", staged / "inputs", copy_function=link_public)
            for name in ("CANDIDATE_CONTRACT.md", "T0_START_RECEIPT.json"):
                shutil.copy2(source / name, staged / name)
            shutil.copytree(source / "t0_baseline", staged / "t0_baseline")
            copies = {}

            def copy_private(src, dst):
                info = os.stat(src)
                key = (info.st_dev, info.st_ino)
                if key in copies:
                    os.link(copies[key], dst)
                else:
                    shutil.copy2(src, dst)
                    if info.st_nlink > 1:
                        copies[key] = dst
                return dst

            shutil.copytree(source / "grader", staged / "grader", copy_function=copy_private,
                            ignore=lambda directory, entries: {"__pycache__", "runs", "work"} & set(entries))
            run_source = source / "grader/private/runs/T0"
            for src in run_source.rglob("receipt.json"):
                dest = staged / "grader/private/runs/T0" / src.relative_to(run_source)
                dest.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
                shutil.copy2(src, dest)

            lock, _, _, _ = case_inputs(staged)
            # Prepare the exact existing scorer split once. Its truth directory never enters a box.
            judge = TrafficJudge(lock)
            dev = Path(directory) / "development"
            judge.development(dev)
            dev.replace(staged / "development")
            write_object(staged / "PREPARED.json", {"validation_lock": lock.version, "public_source": str(source)})
            staged.replace(destination)
    return destination


def contract(case):
    private_directory(case)
    lock, opening, receipt, _ = case_inputs(case)
    development = read_object(case / "development/GEN2_JUDGE.json", "Traffic development receipt")
    if not development["rows"]:
        raise ValueError("the frozen Traffic development view is missing its keys")
    return lock, opening, receipt


def judge_job(config, row, artifact, stage, scratch):
    case = Path(config["case"])
    lock, opening, receipt = contract(case)
    resources = config["resources"]
    judge = TrafficJudge(lock, resources=ResourceLimits(**resources),
                         python=Path(config.get("judge_python", "/usr/bin/python3.10")))
    if stage == "score":
        if row["identity"]["entry"] != "replay.py" or not artifact.is_dir():
            raise ValueError("Traffic judge requires a replay.py bundle")
        with tempfile.TemporaryDirectory(prefix="traffic-development-", dir=scratch) as folder:
            scored = judge._worker("development", Path(folder), artifact, case / "development")
        if not 0 <= scored["score"] <= 1 or not scored["rows"]:
            raise ValueError("invalid Traffic development receipt")
        out = {"dev_score": scored["score"], "proxy_score": None, "sample_count": int(scored["rows"])}
        if isinstance(scored.get("error_slices"), dict):
            out["error_slices"] = scored["error_slices"]
        return out
    try:
        receipt = judge.run(artifact, row["identity"], "probe", scratch)
    except (ValueError, RuntimeError, OSError, subprocess.SubprocessError) as exc:
        reason = str(exc) or type(exc).__name__
        return format_probe_delivery({}, failure_reason=reason)
    return format_probe_delivery(receipt)
