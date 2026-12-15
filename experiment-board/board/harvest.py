"""Authorized one-click Harvest submission manager for primary Kaggle account (`zhitaoz`).

Safety invariants:
- Never accepts arbitrary file paths from HTTP clients: only candidates present in the server's
  live `harvest_queue` (`confirmed` or `pending_verify`) can be submitted.
- Stages extracted CSV/Parquet files and unpacked Type C bundles strictly under `.cache/harvest-staging/`
  (never mutates experiment `run/` directories, and guards against ZipSlip).
- Content-hash deduplication prevents double submissions of the same candidate artifact.
- Delegates actual Kaggle API calls (both direct file and Type C dataset->kernel->submit->score)
  to `board/harvest_worker.py` under the existing host Kaggle SDK Python venv.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import threading
import time
import uuid
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple
from board.config import BoardConfig, _resolve_host_src_path
from board.io_utils import atomic_write_json_secure, read_regular_json_dict
from board.late_writeback import MainAccountPromotionError, _bundle_fp_and_diff, _resolve_owner, sync_late_public_scores, validate_main_account_promotion

TERMINAL_JOB_PHASES = frozenset({"scored", "failed", "rejected_quota"})
ACTIVE_JOB_PHASES = frozenset(
    {
        "queued",
        "dataset_push",
        "dataset_wait",
        "kernel_push",
        "kernel_wait",
        "submit_pending",
        "score_wait",
    }
)
_KNOWN_SUB_EXTS = (".csv", ".parquet", ".json", ".tsv", ".txt", ".gz", ".zip")
_INNER_SUB_NAMES = ("submission.csv", "submission.parquet", "submission.json", "submission.tsv")
_TRANSIENT_WORKER_ERR_TOKENS = (
    "sslerror",
    "ssleof",
    "unexpected_eof_while_reading",
    "proxyerror",
    "connectionerror",
    "remotedisconnected",
    "readtimeout",
    "connecttimeout",
    "timeout",
    "chunkedencodingerror",
    "temporary failure in name resolution",
    "502",
    "503",
    "504",
    "connection reset by peer",
)


def _is_transient_worker_error(err: Any) -> bool:
    low = str(err or "").lower()
    return any(tok in low for tok in _TRANSIENT_WORKER_ERR_TOKENS)


_atomic_write_json = atomic_write_json_secure

_MONOTONIC_ATTEMPT_KEYS = ("dataset_push_attempted", "dataset_created", "kernel_push_attempted", "submit_attempted", "quota_consumed")
_SAFE_BRIDGE_ID_RE = re.compile(r"[^A-Za-z0-9._-]+")


def bridge_item_id_for_job(job_id: str) -> str:
    cleaned = _SAFE_BRIDGE_ID_RE.sub("-", str(job_id or "").strip()).strip(".-")
    return cleaned[:96] or "hv-item"


def read_bridge_item(outbox_dir: Any, bridge_item_id: Any) -> Optional[Dict[str, Any]]:
    raw_dir, raw_id = str(outbox_dir or "").strip(), str(bridge_item_id or "").strip()
    if not raw_dir or not raw_id:
        return None
    item_path = Path(raw_dir) / "items" / f"{bridge_item_id_for_job(raw_id)}.json"
    doc = read_regular_json_dict(item_path)
    return doc if isinstance(doc, dict) and doc.get("id") else None


def _iso_utc_from_epoch(value: Any) -> Optional[str]:
    if isinstance(value, str) and value.strip():
        return value.strip()
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        try:
            return datetime.fromtimestamp(float(value), timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        except (OSError, OverflowError, ValueError):
            return None
    return None


def project_bridge_item(
    row: Dict[str, Any],
    *,
    is_kernels_only: bool = False,
    initial_phase: str = "submit_pending",
) -> Dict[str, Any]:
    """Project an authoritative KaggleBridge outbox item into Harvest job view fields."""
    bphase = str(row.get("phase") or "queued")
    dataset_attempted = bool(row.get("create_dataset_attempted") or int(row.get("create_dataset_attempts") or 0) > 0)
    dataset_confirmed = bool(row.get("dataset_confirmed"))
    kernel_attempted = bool(row.get("push_kernel_attempted") or int(row.get("push_kernel_attempts") or 0) > 0)
    kernel_version = row.get("kernel_version")
    submit_attempted = bool(row.get("submit_attempted"))
    ref = str(row["ref"]) if row.get("ref") not in (None, "") else None
    pre_create_failed = bool(row.get("failed_pre_create"))
    released = bool(row.get("upload_binding_released"))

    if bphase == "queued":
        phase = initial_phase if initial_phase in ACTIVE_JOB_PHASES else ("kernel_push" if is_kernels_only else "submit_pending")
    elif bphase == "dataset_wait":
        phase = "dataset_wait" if dataset_confirmed else "dataset_push"
    elif bphase == "kernel_wait":
        phase = "kernel_wait" if kernel_version else "kernel_push"
    elif bphase == "submit":
        phase = "submit_pending"
    elif bphase == "score_wait":
        phase = "score_wait"
    elif bphase == "scored":
        phase = "scored"
    elif bphase == "failed":
        phase = "rejected_quota" if row.get("failure") == "rejected_quota" else "failed"
    elif bphase == "stalled_timeout":
        phase = "submit_pending" if (submit_attempted and not ref) else "failed"
    else:
        phase = bphase

    quota_consumed = bool(ref)
    quota_uncertain = submit_attempted and not ref and not pre_create_failed and not released
    unknown_outcome = (
        row.get("blocked_reason") == "legacy_stage_manual_review_required"
        or quota_uncertain
        or (phase == "dataset_push" and dataset_attempted and not dataset_confirmed)
        or (phase == "kernel_push" and kernel_attempted and not kernel_version)
    )
    failure = str(row.get("failure") or "").strip()
    failure_detail = str(row.get("failure_detail") or "").strip()
    error = (
        f"{failure}: {failure_detail}" if (failure and failure_detail and failure not in failure_detail)
        else (failure_detail or failure or None)
    ) if phase in ("failed", "rejected_quota") else None
    transient = (
        row.get("last_poll_error_detail")
        or row.get("last_poll_error")
        or row.get("last_push_error")
        or row.get("last_create_dataset_error")
        or row.get("blocked_reason")
    )
    sub_status = row.get("submission_status")
    if not sub_status:
        sub_status = "complete" if phase == "scored" else ("PENDING" if phase == "score_wait" else None)

    return {
        "phase": phase,
        "dataset": row.get("dataset_ref"),
        "dataset_id": row.get("dataset_id"),
        "dataset_created": dataset_confirmed,
        "dataset_push_attempted": dataset_attempted,
        "kernel": row.get("kernel_ref"),
        "kernel_dir": row.get("kernel_dir"),
        "kernel_version": kernel_version,
        "kernel_id": row.get("kernel_id"),
        "kernel_push_attempted": kernel_attempted,
        "submission_ref": ref,
        "submit_message": row.get("message"),
        "submit_attempted": submit_attempted,
        "pre_create_failed": pre_create_failed,
        "public_score": row.get("public_score"),
        "scored_at": _iso_utc_from_epoch(row.get("scored_at")),
        "submission_status": sub_status,
        "quota_consumed": quota_consumed,
        "quota_uncertain": quota_uncertain,
        "unknown_outcome": unknown_outcome,
        "error": error,
        "last_transient_error": str(transient)[:240] if (transient and phase in ACTIVE_JOB_PHASES) else None,
    }


def _has_legacy_unknown_attempt(job: Dict[str, Any], prev_phase: str) -> bool:
    return (
        (prev_phase == "submit_pending" and bool(job.get("submit_attempted")) and not job.get("submission_ref") and not job.get("pre_create_failed"))
        or (prev_phase == "kernel_push" and bool(job.get("kernel_push_attempted")) and not job.get("kernel_version"))
        or (prev_phase == "dataset_push" and bool(job.get("dataset_push_attempted")) and not job.get("dataset_created"))
        or (prev_phase in ("dataset_push", "kernel_push", "submit_pending") and bool(job.get("unknown_outcome")))
    )


def _safe_extract_zip(zip_path: Path, dest_dir: Path, members: Optional[List[str]] = None) -> None:
    dest_resolved = dest_dir.resolve()
    dest_resolved.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        targets = members if members is not None else zf.namelist()
        for member in targets:
            info = zf.getinfo(member)
            if info.is_dir():
                continue
            # Reject absolute paths or parent traversals inside zip entries
            norm = Path(member)
            if norm.is_absolute() or ".." in norm.parts:
                raise ValueError(f"Unsafe zip member path: {member}")
            out_path = (dest_resolved / norm).resolve()
            out_path.relative_to(dest_resolved)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src, out_path.open("wb") as dst:
                shutil.copyfileobj(src, dst)


def _safe_basename(name: str) -> str:
    """Return a traversal-safe filename component or empty string."""
    norm = str(name or "").replace("\\", "/").strip()
    base = Path(norm).name
    if base in ("", ".", ".."):
        return ""
    return base


def _detect_explicit_run_submission_filename(artifact_path: Path) -> Optional[str]:
    """Inspect parent run CONFIG.json (if present) for explicit `mid_submissions.submission_filename`."""
    try:
        for parent in artifact_path.resolve().parents:
            cfg_path = parent / "CONFIG.json"
            if cfg_path.is_file():
                data = json.loads(cfg_path.read_text(encoding="utf-8"))
                ms = data.get("mid_submissions") if isinstance(data, dict) else None
                if isinstance(ms, dict):
                    fn = _safe_basename(str(ms.get("submission_filename") or ""))
                    if fn:
                        return fn
                break
    except (OSError, ValueError, TypeError):
        pass
    return None


def stage_harvest_artifact(
    artifact_path: Path,
    *,
    is_kernels_only: bool,
    staging_dir: Path,
    preferred_sub_name: Optional[str] = None,
) -> Dict[str, Any]:
    """Prepare a clean, isolated submission file or Type C bundle directory from `artifact_path`.

    Returns dict with keys:
      - `mode`: `"direct_file"` or `"type_c_kernel"`
      - `submission_csv`: path string (for direct_file)
      - `bundle_dir`: path string (for type_c_kernel)
      - `submission_filename`: output filename expected on Kaggle
      - `initial_phase`: `"submit_pending"`, `"dataset_push"`, or `"kernel_push"`
    """
    src = artifact_path.resolve()
    if not src.exists():
        raise FileNotFoundError(f"Artifact does not exist: {src}")

    explicit_sub_name = _safe_basename(preferred_sub_name or "") or _detect_explicit_run_submission_filename(src)
    sub_name = explicit_sub_name or "submission.csv"
    staging_dir.mkdir(parents=True, exist_ok=True)

    if is_kernels_only:
        bundle_dir = staging_dir / "bundle"
        if bundle_dir.exists():
            shutil.rmtree(bundle_dir)
        if src.is_dir():
            shutil.copytree(src, bundle_dir)
        elif src.suffix.lower() == ".zip":
            _safe_extract_zip(src, bundle_dir)
            # Unwrap single top-level directory if kernel-metadata.json sits inside it
            if not (bundle_dir / "kernel-metadata.json").is_file() and not (bundle_dir / "notebook" / "kernel-metadata.json").is_file():
                children = [p for p in bundle_dir.iterdir() if p.name != "__MACOSX"]
                if len(children) == 1 and children[0].is_dir():
                    inner = children[0]
                    if (inner / "kernel-metadata.json").is_file() or (inner / "notebook" / "kernel-metadata.json").is_file():
                        bundle_dir = inner
        else:
            raise ValueError(f"Type C harvest artifact must be a bundle directory or .zip, got: {src.name}")

        k_dir = bundle_dir if (bundle_dir / "kernel-metadata.json").is_file() else (bundle_dir / "notebook")
        meta_path = k_dir / "kernel-metadata.json"
        if not meta_path.is_file():
            raise ValueError("Type C bundle lacks kernel-metadata.json")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        code_name = str(meta.get("code_file") or "").strip()
        if not code_name or not (k_dir / code_name).is_file():
            raise ValueError(f"Type C bundle code_file missing: {code_name or '(empty)'}")

        # Determine if custom payload files exist beyond kernel-metadata.json and code_file
        skip = {meta_path.resolve(), (k_dir / code_name).resolve()}
        has_payload = any(p.is_file() and p.resolve() not in skip for p in bundle_dir.rglob("*"))
        return {
            "mode": "type_c_kernel",
            "bundle_dir": str(bundle_dir),
            "submission_csv": "",
            "submission_filename": sub_name,
            "initial_phase": "dataset_push" if has_payload else "kernel_push",
        }

    # Direct file competition (Type A / B)
    if src.is_dir():
        for cand_name in (sub_name, *_INNER_SUB_NAMES):
            cand = src / cand_name
            if cand.is_file() and cand.stat().st_size > 0:
                return {
                    "mode": "direct_file",
                    "submission_csv": str(cand),
                    "bundle_dir": "",
                    "submission_filename": cand.name,
                    "initial_phase": "submit_pending",
                }
        raise ValueError(f"No submission file found inside directory: {src.name}")

    if src.suffix.lower() == ".zip":
        # Distinguish wrapper delivery.zip (contains dev_oof + submission.csv/parquet)
        # from native zip competitions (e.g. gemma-4-developer-agent submission.zip).
        with zipfile.ZipFile(src, "r") as zf:
            names = [n for n in zf.namelist() if not n.endswith("/")]
        picked_member: Optional[str] = None
        wanted_names = [sub_name.lower(), *[x.lower() for x in _INNER_SUB_NAMES]]
        for want in wanted_names:
            for member in names:
                if Path(member).name.lower() == want:
                    picked_member = member
                    break
            if picked_member:
                break
        if picked_member:
            extract_root = staging_dir / "extracted"
            if extract_root.exists():
                shutil.rmtree(extract_root)
            _safe_extract_zip(src, extract_root, members=[picked_member])
            extracted_file = (extract_root / picked_member).resolve()
            if not extracted_file.is_file() or extracted_file.stat().st_size == 0:
                raise ValueError(f"Extracted submission file is empty: {picked_member}")
            return {
                "mode": "direct_file",
                "submission_csv": str(extracted_file),
                "bundle_dir": "",
                "submission_filename": extracted_file.name,
                "initial_phase": "submit_pending",
            }
        # Native zip submission (e.g. google-verifiable-quantum-circuit-compilation / gemma-4-developer-agent).
        # Ensure Kaggle receives the exact expected basename (e.g. submission.zip) without mutating run/.
        target_zip_name: Optional[str] = None
        if sub_name.lower().endswith(".zip"):
            target_zip_name = sub_name
        elif src.name.lower() == "delivery-submission.zip":
            target_zip_name = "submission.zip"

        if target_zip_name and target_zip_name != src.name:
            staged_path = (staging_dir / target_zip_name).resolve()
            staged_path.relative_to(staging_dir.resolve())
            shutil.copy2(src, staged_path)
            return {
                "mode": "direct_file",
                "submission_csv": str(staged_path),
                "bundle_dir": "",
                "submission_filename": staged_path.name,
                "initial_phase": "submit_pending",
            }

        return {
            "mode": "direct_file",
            "submission_csv": str(src),
            "bundle_dir": "",
            "submission_filename": src.name,
            "initial_phase": "submit_pending",
        }

    if src.stat().st_size <= 0:
        raise ValueError(f"Submission file is empty: {src.name}")
    target_direct_name: Optional[str] = None
    if explicit_sub_name and Path(explicit_sub_name).suffix.lower() == src.suffix.lower():
        target_direct_name = explicit_sub_name
    elif src.name.lower().startswith("delivery-submission.") and src.suffix:
        target_direct_name = f"submission{src.suffix.lower()}"
    if target_direct_name and target_direct_name != src.name:
        staged_path = (staging_dir / target_direct_name).resolve()
        staged_path.relative_to(staging_dir.resolve())
        shutil.copy2(src, staged_path)
        return {
            "mode": "direct_file",
            "submission_csv": str(staged_path),
            "bundle_dir": "",
            "submission_filename": staged_path.name,
            "initial_phase": "submit_pending",
        }
    return {
        "mode": "direct_file",
        "submission_csv": str(src),
        "bundle_dir": "",
        "submission_filename": src.name,
        "initial_phase": "submit_pending",
    }


def _default_worker_runner(
    *,
    kaggle_python: str,
    worker_script: Path,
    payload: Dict[str, Any],
    proxy_url: Optional[str],
    timeout_seconds: float = 300.0,
) -> Dict[str, Any]:
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    if proxy_url:
        for k in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
            env[k] = proxy_url
    env.setdefault("NO_PROXY", "localhost,127.0.0.1,::1,172.28.4.16")
    env.setdefault("no_proxy", env["NO_PROXY"])
    proc = subprocess.run(
        [kaggle_python, str(worker_script)],
        input=json.dumps(payload, ensure_ascii=False),
        capture_output=True,
        text=True,
        env=env,
        timeout=timeout_seconds,
    )
    out = (proc.stdout or "").strip()
    if out:
        try:
            return json.loads(out)
        except json.JSONDecodeError:
            pass
    err_tail = (proc.stderr or out or f"exit={proc.returncode}")[-400:].strip()
    return {"ok": False, "error": f"Worker error (rc={proc.returncode}): {err_tail}"}


class HarvestSubmitManager:
    """Manages allowlisted, idempotent, asynchronous Kaggle submissions from `harvest_queue`."""

    def __init__(
        self,
        *,
        jobs_path: Optional[Path],
        staging_root: Path,
        kaggle_python: str = "/mnt/disk1/zengzhitao/rsi-lab/rsi-system-agent/.venv/bin/python",
        host_src_path: str = "",
        kaggle_owner: str = "zhitaoz",
        proxy_url: Optional[str] = None,
        poll_interval_seconds: float = 20.0,
        worker_runner: Optional[Callable[..., Dict[str, Any]]] = None,
        on_job_scored: Optional[Callable[[str], None]] = None,
        clock: Callable[[], float] = time.time,
        start_background: bool = True,
        account_state_dir: Optional[Path] = None,
    ) -> None:
        self._jobs_path = jobs_path
        self._staging_root = staging_root
        self._outbox_dir = staging_root / "kaggle-outbox"
        if account_state_dir is not None:
            self._account_state_dir = Path(account_state_dir)
        else:
            default_gen2 = BoardConfig.from_env().gen2_state_dir or (Path.home() / ".local/state/gen2-host")
            self._account_state_dir = Path(default_gen2) / "_kaggle-accounts"
        self._kaggle_python = kaggle_python
        self._host_src_path = _resolve_host_src_path(host_src_path)
        self._kaggle_owner = kaggle_owner
        self._proxy_url = proxy_url
        self._poll_interval = max(1.0, float(poll_interval_seconds))
        self._worker_runner = worker_runner or _default_worker_runner
        self._worker_script = Path(__file__).resolve().parent / "harvest_worker.py"
        self._on_job_scored = on_job_scored
        self._clock = clock

        self._lock = threading.RLock()
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._load_jobs()

        self._thread: Optional[threading.Thread] = None
        if start_background:
            self._thread = threading.Thread(target=self._loop, name="harvest-submit-poller", daemon=True)
            self._thread.start()

    @property
    def outbox_dir(self) -> Path:
        return self._outbox_dir

    @property
    def account_state_dir(self) -> Path:
        return self._account_state_dir

    def close(self) -> None:
        self._stop.set()
        self._wake.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    def is_enabled(self) -> bool:
        return True

    def _sync_job_from_bridge(self, job: Dict[str, Any]) -> bool:
        """Refresh a Bridge-backed job from its authoritative outbox item without mutating completed history."""
        if str(job.get("phase") or "") == "scored":
            return False
        b_row = read_bridge_item(job.get("outbox_dir") or self._outbox_dir, job.get("bridge_item_id"))
        if b_row is None:
            return False
        proj = project_bridge_item(
            b_row,
            is_kernels_only=bool(job.get("is_kernels_only")),
            initial_phase=str(job.get("initial_phase") or job.get("phase") or "submit_pending"),
        )
        changed = False
        for k, v in proj.items():
            if job.get(k) != v:
                job[k] = v
                changed = True
        return changed

    def _load_jobs(self) -> None:
        if self._jobs_path is None or not self._jobs_path.is_file():
            return
        try:
            data = json.loads(self._jobs_path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and isinstance(data.get("jobs"), dict):
                self._jobs = {str(k): dict(v) for k, v in data["jobs"].items() if isinstance(v, dict)}
        except (OSError, ValueError, TypeError):
            self._jobs = {}
            return
        recovered = any(
            self._sync_job_from_bridge(job)
            for job in self._jobs.values()
            if str(job.get("phase") or "") in ACTIVE_JOB_PHASES
        )
        if recovered:
            self._save_jobs_locked()

    def _save_jobs_locked(self) -> None:
        if self._jobs_path is None:
            return
        try:
            _atomic_write_json(
                self._jobs_path,
                {"schema_version": 1, "updated_epoch": self._clock(), "jobs": self._jobs},
            )
        except OSError:
            pass

    @staticmethod
    def _public_job_view(job: Dict[str, Any]) -> Dict[str, Any]:
        view_src = job
        if str(job.get("phase") or "") != "scored" and job.get("bridge_item_id"):
            b_row = read_bridge_item(job.get("outbox_dir"), job.get("bridge_item_id"))
            if b_row is not None:
                view_src = {
                    **job,
                    **project_bridge_item(
                        b_row,
                        is_kernels_only=bool(job.get("is_kernels_only")),
                        initial_phase=str(job.get("initial_phase") or job.get("phase") or "submit_pending"),
                    ),
                }
        return {
            "job_id": view_src.get("job_id"),
            "bridge_item_id": view_src.get("bridge_item_id"),
            "competition": view_src.get("competition"),
            "run_id": view_src.get("run_id"),
            "run_name": view_src.get("run_name"),
            "candidate_id": view_src.get("candidate_id"),
            "tier": view_src.get("tier"),
            "mode": view_src.get("mode"),
            "is_kernels_only": bool(view_src.get("is_kernels_only")),
            "artifact_path": view_src.get("artifact_path"),
            "artifact_fingerprint": view_src.get("artifact_fingerprint"),
            "submission_filename": view_src.get("submission_filename"),
            "kaggle_owner": view_src.get("kaggle_owner"),
            "phase": view_src.get("phase"),
            "is_active": str(view_src.get("phase") or "") in ACTIVE_JOB_PHASES,
            "dataset": view_src.get("dataset"),
            "kernel": view_src.get("kernel"),
            "kernel_version": view_src.get("kernel_version"),
            "submission_ref": view_src.get("submission_ref"),
            "public_score": view_src.get("public_score"),
            "submission_status": view_src.get("submission_status"),
            "submit_attempted": bool(view_src.get("submit_attempted")),
            "kernel_push_attempted": bool(view_src.get("kernel_push_attempted")),
            "dataset_push_attempted": bool(view_src.get("dataset_push_attempted")),
            "quota_consumed": bool(view_src.get("quota_consumed")),
            "quota_uncertain": bool(view_src.get("quota_uncertain")),
            "unknown_outcome": bool(view_src.get("unknown_outcome")),
            "error": view_src.get("error"),
            "last_transient_error": view_src.get("last_transient_error"),
            "created_epoch": view_src.get("created_epoch"),
            "updated_epoch": view_src.get("updated_epoch"),
        }

    def list_jobs(self, limit: Optional[int] = 30) -> List[Dict[str, Any]]:
        with self._lock:
            rows = sorted(
                self._jobs.values(),
                key=lambda j: (
                    0 if j.get("phase") in ACTIVE_JOB_PHASES else 1,
                    -(float(j.get("updated_epoch") or j.get("created_epoch") or 0.0)),
                ),
            )
            sliced = rows if limit is None else rows[:limit]
            return [self._public_job_view(j) for j in sliced]

    def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            j = self._jobs.get(job_id)
            return self._public_job_view(j) if j is not None else None

    def enqueue_from_harvest(
        self,
        *,
        competition: str,
        run_id: str,
        candidate_id: Optional[str],
        harvest_queue: Dict[str, List[Dict[str, Any]]],
        benchmarks: Dict[str, Dict[str, Any]],
        retry: bool = False, target_account: Optional[str] = None, calibration_mode: bool = False, tree_path: Optional[Path] = None,
    ) -> Tuple[Optional[Dict[str, Any]], Optional[str], int]:
        """Validate server-side allowlist + dedup, stage artifact, and enqueue submission."""
        comp = (competition or "").strip()
        rid = (run_id or "").strip()
        cid = (candidate_id or "").strip()
        if not comp or not rid:
            return None, "missing_target", 400

        # Strictly resolve candidate from current live harvest_queue (never trust client paths!)
        matched: Optional[Dict[str, Any]] = None
        matched_tier = ""
        for tier in ("confirmed", "pending_verify"):
            for entry in harvest_queue.get(tier) or []:
                if entry.get("competition") != comp or entry.get("run_id") != rid:
                    continue
                if cid and entry.get("candidate_id") and str(entry.get("candidate_id")) != cid:
                    continue
                matched = entry
                matched_tier = tier
                break
            if matched is not None:
                break

        if matched is None:
            return None, "harvest_candidate_not_found", 404

        bm = benchmarks.get(comp) or {}
        if bm.get("ended"):
            return None, "competition_ended", 409

        # Check live quota if known (don't waste a kernel build when remaining_today is 0)
        sq = bm.get("submission_quota") if isinstance(bm.get("submission_quota"), dict) else None
        if sq and sq.get("submissions_disabled") is True:
            return None, "submissions_disabled", 409
        if sq and isinstance(sq.get("remaining_today"), int) and sq["remaining_today"] <= 0:
            return None, "daily_quota_exhausted", 409

        raw_path = str(matched.get("artifact_path") or "").strip()
        if not raw_path:
            return None, "missing_artifact_path", 400
        art_path = Path(raw_path).resolve()
        if not art_path.exists():
            return None, "artifact_not_found", 404

        is_kernels_only = bool(matched.get("is_kernels_only") or bm.get("kernels_only"))
        binfo = _bundle_fp_and_diff(art_path); fp, eff_owner = binfo["artifact_fingerprint"], (_resolve_owner((target_account or self._kaggle_owner).strip() or self._kaggle_owner, art_path) or self._kaggle_owner); promo = {**binfo, **matched, "tier": matched_tier, "artifact_fingerprint": fp, **({"scored_artifact_fingerprint": matched["artifact_fingerprint"]} if matched.get("artifact_fingerprint") and not isinstance(matched.get("scored_record"), dict) else {}), "primary_public": bm.get("primary_public") if bm.get("primary_public") is not None else matched.get("primary_public"), "direction": str(bm.get("direction") or matched.get("direction") or "max"), "tree_path": str(tree_path) if tree_path else None}
        try: validate_main_account_promotion(promo, target_account=eff_owner, primary_account=self._kaggle_owner, baseline_score=promo["primary_public"], direction=promo["direction"], scored_record=matched.get("scored_record") if isinstance(matched.get("scored_record"), dict) else None, tree_path=tree_path, calibration_mode=calibration_mode)
        except MainAccountPromotionError as exc: return None, str(exc), 403
        now = self._clock()

        with self._lock:
            # Deduplication & concurrency guard (projecting live Bridge outbox state first)
            for existing in self._jobs.values():
                if existing.get("competition") != comp:
                    continue
                self._sync_job_from_bridge(existing)
                ph = str(existing.get("phase") or "")
                # Prevent two Type C kernels or two identical artifacts submitting simultaneously
                if existing.get("artifact_fingerprint") == fp and _resolve_owner(str(existing.get("kaggle_owner") or self._kaggle_owner), art_path) == eff_owner.lower():
                    if ph in ACTIVE_JOB_PHASES:
                        return self._public_job_view(existing), "already_in_flight", 409
                    if ph == "scored":
                        return self._public_job_view(existing), "already_submitted", 409
                    if ph in ("failed", "rejected_quota") and not retry and (
                        bool(existing.get("quota_consumed"))
                        or bool(existing.get("quota_uncertain"))
                        or bool(existing.get("unknown_outcome"))
                        or (bool(existing.get("submit_attempted")) and not bool(existing.get("pre_create_failed")))
                    ):
                        return self._public_job_view(existing), "previous_attempt_failed_use_retry", 409
                if is_kernels_only and ph in ACTIVE_JOB_PHASES:
                    return self._public_job_view(existing), "competition_type_c_busy", 409

            job_id = f"hv-{int(now)}-{uuid.uuid4().hex[:6]}"
            bridge_item_id = bridge_item_id_for_job(job_id)
            staging_dir = self._staging_root / job_id
            try:
                staged = stage_harvest_artifact(
                    art_path,
                    is_kernels_only=is_kernels_only,
                    staging_dir=staging_dir,
                )
            except Exception as exc:
                shutil.rmtree(staging_dir, ignore_errors=True)
                return None, f"staging_failed: {exc}"[:300], 400

            job_key = f"{comp}::{matched.get('candidate_id') or rid}::{fp[:10]}"
            job: Dict[str, Any] = {
                "job_id": job_id,
                "bridge_item_id": bridge_item_id,
                "outbox_dir": str(self._outbox_dir),
                "account_state_dir": str(self._account_state_dir),
                "run_item_id": job_id,
                "key": job_key,
                "competition": comp,
                "run_id": rid,
                "run_name": matched.get("run_name"),
                "candidate_id": matched.get("candidate_id") or rid,
                "tier": matched_tier,
                "mode": staged["mode"],
                "is_kernels_only": is_kernels_only,
                "artifact_path": str(art_path),
                "artifact_fingerprint": fp,
                "submission_csv": staged["submission_csv"],
                "bundle_dir": staged["bundle_dir"],
                "submission_filename": staged["submission_filename"],
                "staging_run_dir": str(staging_dir / "run"),
                "kaggle_owner": eff_owner,
                "calibration_mode": bool(calibration_mode),
                "promotion_meta": promo,
                "retry": bool(retry),
                "initial_phase": staged["initial_phase"],
                "phase": staged["initial_phase"],
                "dataset": None, "kernel": None, "kernel_version": None,
                "submission_ref": None, "public_score": None, "submission_status": None,
                "submit_attempted": False, "kernel_push_attempted": False, "dataset_push_attempted": False,
                "quota_consumed": False, "quota_uncertain": False, "unknown_outcome": False,
                "error": None, "last_transient_error": None,
                "created_epoch": now,
                "updated_epoch": now,
            }
            self._jobs[job_id] = job
            self._save_jobs_locked()

        self._wake.set()
        return self._public_job_view(job), None, 202

    def release_pending_upload(self, job_id: str) -> Dict[str, Any]:
        """Delegate unbinding an unconfirmed manual upload to KaggleBridge.release_pending_upload."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise ValueError("unknown_harvest_job")
            self._sync_job_from_bridge(job)
            worker_payload = self._build_worker_payload(job_id, job, readonly=True, operation="release_pending_upload")
        res = self._worker_runner(
            kaggle_python=self._kaggle_python,
            worker_script=self._worker_script,
            payload=worker_payload,
            proxy_url=self._proxy_url,
        )
        with self._lock:
            cur = self._jobs.get(job_id)
            if cur is not None and self._sync_job_from_bridge(cur):
                cur["updated_epoch"] = self._clock()
                self._save_jobs_locked()
        if not res.get("ok"):
            raise ValueError(str(res.get("error") or "release_pending_upload_failed"))
        return dict(res.get("released") or {})

    def reconcile_late_scores(self, receipts: List[Dict[str, Any]], *, mid_ledger_path: Optional[Path] = None, tree_path: Optional[Path] = None, baseline_score: Optional[float] = None, direction: Optional[str] = None) -> Dict[str, Any]:
        with self._lock: res = sync_late_public_scores(receipts, mid_ledger_path=mid_ledger_path, harvest_jobs_path=self._jobs_path, tree_path=tree_path, baseline_score=baseline_score, direction=direction); (self._load_jobs() if res["harvest_jobs_updated"] else None); return res

    def _build_worker_payload(self, job_id: str, job: Dict[str, Any], *, readonly: bool, operation: str = "step") -> Dict[str, Any]:
        comp = str(job["competition"])
        bridge_item_id = str(job.get("bridge_item_id") or bridge_item_id_for_job(job_id))
        outbox_dir = str(job.get("outbox_dir") or self._outbox_dir)
        account_state_dir = str(job.get("account_state_dir") or self._account_state_dir)
        item_payload = {
            "key": job.get("key") or job_id,
            "task_id": f"harvest-{job_id[-6:]}",
            "candidate": str(job.get("candidate_id") or job_id),
            "phase": str(job.get("phase") or "submit_pending"),
            "initial_phase": str(job.get("initial_phase") or job.get("phase") or "submit_pending"),
            "is_kernels_only": bool(job.get("is_kernels_only")),
            "submission_csv": job.get("submission_csv") or "",
            "bundle_dir": job.get("bundle_dir") or "",
            "kaggle_owner": job.get("kaggle_owner") or self._kaggle_owner,
            "artifact_fingerprint": job.get("artifact_fingerprint"),
            "bundle_fingerprint": job.get("artifact_fingerprint"),
            "created_epoch": job.get("created_epoch"),
            "retry": bool(job.get("retry")),
            "dataset": job.get("dataset"),
            "dataset_id": job.get("dataset_id"),
            "dataset_created": bool(job.get("dataset_created")),
            "dataset_push_attempted": bool(job.get("dataset_push_attempted")),
            "kernel": job.get("kernel"),
            "kernel_dir": job.get("kernel_dir"),
            "kernel_version": job.get("kernel_version"),
            "kernel_id": job.get("kernel_id"),
            "kernel_push_attempted": bool(job.get("kernel_push_attempted")),
            "submission_ref": job.get("submission_ref"),
            "submit_attempted": bool(job.get("submit_attempted")),
            "submit_message": job.get("submit_message"),
            "quota_consumed": bool(job.get("quota_consumed")),
            "quota_uncertain": bool(job.get("quota_uncertain")),
            "unknown_outcome": bool(job.get("unknown_outcome")),
            "pre_create_failed": bool(job.get("pre_create_failed")),
        }
        if job.get("run_item_id"):
            item_payload["run_item_id"] = job["run_item_id"]
        settings_payload = {
            "competition": comp,
            "prefix": "hv",
            "kaggle_owner": job.get("kaggle_owner") or self._kaggle_owner,
            "calibration_mode": bool(job.get("calibration_mode")),
            "submission_filename": job.get("submission_filename") or "submission.csv",
            "direction": (job.get("promotion_meta") or {}).get("direction") or "max",
            "kernel_timeout_seconds": 3600,
            "max_score_wait_seconds": 0,
            "reserve_final": 0,
        }
        return {
            "operation": operation,
            "job_id": job_id,
            "bridge_item_id": bridge_item_id,
            "outbox_dir": outbox_dir,
            "account_state_dir": account_state_dir,
            "host_src": self._host_src_path,
            "staging_run_dir": job.get("staging_run_dir") or str(self._staging_root / job_id / "run"),
            "readonly": bool(readonly),
            "settings": settings_payload,
            "item": item_payload,
            "promotion_meta": job.get("promotion_meta"),
        }

    def step_active_jobs_once(self, *, readonly: bool = False) -> int:
        """Advance every active job by one step. Returns count of jobs stepped."""
        stepped, _ = self._step_active_jobs(readonly=readonly)
        return stepped

    def _step_active_jobs(self, *, readonly: bool = False) -> Tuple[int, bool]:
        with self._lock:
            active_ids = [
                jid for jid, j in self._jobs.items() if str(j.get("phase") or "") in ACTIVE_JOB_PHASES
            ]
        stepped = 0
        any_transitioned = False
        for jid in active_ids:
            if self._stop.is_set():
                break
            if self._step_single_job(jid, readonly=readonly):
                any_transitioned = True
            stepped += 1
        return stepped, any_transitioned

    def _step_single_job(self, job_id: str, *, readonly: bool = False) -> bool:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or str(job.get("phase") or "") not in ACTIVE_JOB_PHASES:
                return False
            if self._sync_job_from_bridge(job):
                self._save_jobs_locked()
            prev_phase = str(job.get("phase") or "")
            if prev_phase not in ACTIVE_JOB_PHASES:
                return False
            comp = str(job["competition"])
            worker_payload = self._build_worker_payload(job_id, job, readonly=readonly)

        try:
            res = self._worker_runner(
                kaggle_python=self._kaggle_python,
                worker_script=self._worker_script,
                payload=worker_payload,
                proxy_url=self._proxy_url,
            )
        except Exception as exc:
            res = {"ok": False, "error": f"{type(exc).__name__}: {exc}"[:400]}

        just_scored = False
        transitioned = False
        is_terminal = False
        now = self._clock()
        with self._lock:
            cur = self._jobs.get(job_id)
            if cur is None or str(cur.get("phase") or "") != prev_phase or str(cur.get("phase") or "") in TERMINAL_JOB_PHASES:
                return False
            outbox = cur.get("outbox_dir") or self._outbox_dir
            item_id = cur.get("bridge_item_id") or bridge_item_id_for_job(job_id)
            returned_id = str(res.get("bridge_item_id") or item_id) if res.get("ok") else item_id
            b_row = read_bridge_item(outbox, returned_id)
            if returned_id != item_id:
                # A duplicate may belong to another job in our own outbox.
                # Only follow the worker's verified manual operation.
                owner = (res.get("item") or {}).get("kaggle_owner")
                if (not b_row or b_row["id"] != returned_id or b_row.get("action") != "manual"
                        or b_row.get("competition") != cur["competition"] or not owner
                        or b_row.get("owner") != owner or b_row.get("account") != owner
                        or not res.get("artifact_sha") or b_row.get("artifact_sha") != res["artifact_sha"]):
                    return False
                cur["bridge_item_id"] = returned_id
            if b_row is not None:
                # Bridge outbox item is the single source of truth whenever KaggleBridge executed.
                cur.setdefault("bridge_item_id", str(b_row["id"]))
                cur.setdefault("outbox_dir", str(self._outbox_dir))
                self._sync_job_from_bridge(cur)
                if res.get("ok"):
                    cur["worker_net_retries"] = 0
            elif res.get("ok") and isinstance(res.get("item"), dict):
                # Mock worker_runner fallback (no Bridge outbox file created by custom runner).
                upd = res["item"]
                pre_create_failed = bool(upd.get("pre_create_failed")) and not upd.get("submission_ref")
                for k, v in upd.items():
                    if k in _MONOTONIC_ATTEMPT_KEYS and cur.get(k) is True and v is not True:
                        if not (k == "submit_attempted" and pre_create_failed):
                            continue
                    cur[k] = v
                cur["worker_net_retries"] = 0
                if upd.get("last_transient_error") is None:
                    cur["last_transient_error"] = None

            if not res.get("ok") and str(cur.get("phase") or "") == prev_phase:
                err_msg = str(res.get("error") or "unknown_worker_error")[:400]
                if res.get("manual_review_required"):
                    cur["unknown_outcome"] = True
                    cur["last_transient_error"] = err_msg
                elif _has_legacy_unknown_attempt(cur, prev_phase):
                    cur["unknown_outcome"] = True
                    if prev_phase == "submit_pending":
                        cur["quota_uncertain"] = True
                    cur["last_transient_error"] = cur.get("last_transient_error") or err_msg[:240]
                    cur["worker_net_retries"] = int(cur.get("worker_net_retries") or 0) + 1
                elif _is_transient_worker_error(err_msg) and prev_phase in ("dataset_wait", "kernel_wait", "score_wait"):
                    cur["last_transient_error"] = err_msg[:240]
                    cur["worker_net_retries"] = int(cur.get("worker_net_retries") or 0) + 1
                elif _is_transient_worker_error(err_msg):
                    retries = int(cur.get("worker_net_retries") or 0) + 1
                    cur["worker_net_retries"] = retries
                    if retries <= 3:
                        cur["last_transient_error"] = err_msg[:240]
                    else:
                        cur["phase"] = "failed"
                        cur["error"] = err_msg
                else:
                    cur["phase"] = "failed"
                    cur["error"] = err_msg

            new_phase = str(cur.get("phase") or "")
            transitioned = new_phase != prev_phase
            if prev_phase != "scored" and new_phase == "scored":
                just_scored = True
            cur["updated_epoch"] = now
            is_terminal = new_phase in TERMINAL_JOB_PHASES
            self._save_jobs_locked()

        if is_terminal:
            self._cleanup_job_staging(job_id)

        if just_scored and self._on_job_scored is not None:
            try:
                self._on_job_scored(comp)
            except Exception:
                pass
        return transitioned

    def _cleanup_job_staging(self, job_id: str) -> None:
        if not job_id or "/" in job_id or "\\" in job_id or ".." in job_id:
            return
        try:
            root = self._staging_root.resolve()
            target = (root / job_id).resolve()
            if target != root and target.parent == root and target.is_dir():
                shutil.rmtree(target, ignore_errors=True)
        except OSError:
            pass

    def _loop(self) -> None:
        while not self._stop.is_set():
            has_active = False
            with self._lock:
                has_active = any(str(j.get("phase") or "") in ACTIVE_JOB_PHASES for j in self._jobs.values())
            if not has_active:
                self._wake.wait(timeout=60.0)
                self._wake.clear()
                continue
            _stepped, transitioned = self._step_active_jobs()
            # During long-running wait phases (e.g. score_wait/kernel_wait) without transitions,
            # back off polling to 60s to avoid hammering the proxy; poll at _poll_interval on transitions.
            wait_sec = self._poll_interval if transitioned else max(self._poll_interval, 60.0)
            self._wake.wait(timeout=wait_sec)
            self._wake.clear()
