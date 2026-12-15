"""Durable asynchronous evaluations with fixed stage limits."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
import json
from math import isfinite
import os
from pathlib import Path
import re
import signal
import stat
import subprocess
from threading import Event, Lock, Thread
import time

from ._contracts import stored_path
from ._host import identifier, mask_sensitive_paths, read_object, redact_text, write_object

from .artifacts import Artifacts

ACTIVE = {"queued", "running"}
SENSITIVE_RESIDUAL_KEYS = frozenset({
    "y_true", "target", "targets", "label", "labels", "ground_truth", "truth",
    "private_truth", "truth_path",
    "row_id", "row_ids", "sample_id", "sample_ids", "station_id", "link_id", "timestamp",
    "per_sample_errors", "residuals", "worst_residuals", "y_pred",
    "oof", "oof_pred", "oof_preds", "oof_predictions", "predictions", "preds", "test_pred", "test_preds",
    "stderr", "stdout", "judge_log", "scorer_log", "raw_log", "logs", "traceback",
})
ALLOWED_SLICE_METRICS = frozenset({
    "score", "metric", "primary", "proxy", "n", "count",
    "mae", "rmse", "mse", "mape", "smape", "r2",
    "logloss", "log_loss", "brier",
    "accuracy", "balanced_accuracy", "f1", "macro_f1", "micro_f1",
    "precision", "recall", "auc", "roc_auc", "pr_auc",
    "mrr", "map", "ndcg", "iou", "dice", "pq",
})
ALLOWED_SLICE_LABELS = frozenset({"group", "slice", "split", "bucket", "name"})
_SAFE_METRIC_KEY_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_.-]{0,63}$")
_SAFE_STATUS_TOKEN_RE = re.compile(r"^[A-Za-z0-9_.-]{1,32}$")
_SAFE_SALT_TOKEN_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
_MAX_SLICE_GROUPS = 32
_MAX_WORST_SLICES = 10
_MAX_BREAKDOWN_KEYS = 32
_MAX_BREAKDOWN_SAMPLES = 32
_MAX_BREAKDOWN_TRACKS = 16
_MAX_TRACK_SUBMETRICS = 24
SCORE_SCHEMA_ERROR_EXIT_CODE = 65


class ScoreSchemaError(ValueError):
    """Raised when a judge score receipt violates the strict numeric/schema contract."""


def _normalize_salt_id(value) -> str | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        text = str(value)
    elif isinstance(value, str):
        text = value.strip()
    else:
        return None
    if not _SAFE_SALT_TOKEN_RE.fullmatch(text):
        return None
    if text.lower() in SENSITIVE_RESIDUAL_KEYS:
        return None
    return text


def _safe_allowed_salts(allowed_salts) -> frozenset[str]:
    if not allowed_salts:
        return frozenset()
    out: set[str] = set()
    for raw in allowed_salts:
        norm = _normalize_salt_id(raw)
        if norm is not None:
            out.add(norm)
    return frozenset(out)


def _safe_extra_metrics(allowed_metrics) -> frozenset[str]:
    if not allowed_metrics:
        return frozenset()
    out: set[str] = set()
    for raw in allowed_metrics:
        if (
            isinstance(raw, str)
            and _SAFE_METRIC_KEY_RE.fullmatch(raw)
            and raw.lower() not in SENSITIVE_RESIDUAL_KEYS
        ):
            out.add(raw)
    return frozenset(out)


def _clean_short_label(value, *, max_len: int = 64) -> str | None:
    if not isinstance(value, str):
        return None
    text = value.strip()
    if (
        not text
        or len(text) > max_len
        or "\n" in text
        or "\r" in text
        or "\x00" in text
        or text.startswith("/")
        or ".." in text
    ):
        return None
    return text


def _clean_numeric_metric(value):
    if value is None:
        return None, True
    if isinstance(value, bool):
        return None, False
    if isinstance(value, int):
        return int(value), True
    if isinstance(value, float) and isfinite(value):
        return round(float(value), 6), True
    return None, False


def sanitize_error_slices(raw_slices, *, allowed_metrics=None) -> dict | None:
    """Keep strictly aggregate non-leaky slice metrics; never expose row-level targets, IDs, or OOF."""
    if not isinstance(raw_slices, dict):
        return None
    metric_allowlist = ALLOWED_SLICE_METRICS | _safe_extra_metrics(allowed_metrics)

    def _clean_entry(entry) -> dict | None:
        if not isinstance(entry, dict):
            return None
        cleaned = {}
        for k, v in entry.items():
            if not isinstance(k, str) or k.lower() in SENSITIVE_RESIDUAL_KEYS:
                continue
            if k in ALLOWED_SLICE_LABELS:
                label = _clean_short_label(v, max_len=64)
                if label is not None:
                    cleaned[k] = label
            elif k in metric_allowlist:
                num, ok = _clean_numeric_metric(v)
                if ok:
                    cleaned[k] = num
        return cleaned or None

    out = {}
    by_group = raw_slices.get("by_group")
    if isinstance(by_group, dict):
        clean_section = {}
        for name, entry in sorted(by_group.items()):
            if len(clean_section) >= _MAX_SLICE_GROUPS:
                break
            clean_name = _clean_short_label(name, max_len=64)
            if clean_name is None or clean_name.lower() in SENSITIVE_RESIDUAL_KEYS:
                continue
            cleaned = _clean_entry(entry)
            if cleaned:
                clean_section[clean_name] = cleaned
        if clean_section:
            out["by_group"] = clean_section

    worst = raw_slices.get("worst_slices")
    if isinstance(worst, list):
        clean_worst = []
        for entry in worst[:_MAX_WORST_SLICES]:
            cleaned = _clean_entry(entry)
            if cleaned:
                clean_worst.append(cleaned)
        if clean_worst:
            out["worst_slices"] = clean_worst

    return out or None


def sanitize_breakdown(raw_breakdown, *, allowed_metrics=None, allowed_salts=None) -> dict | None:
    """Keep only allowlisted bounded aggregate breakdown metrics; reject row-level/OOF/log leaks."""
    if not isinstance(raw_breakdown, dict) or not raw_breakdown:
        return None
    metric_allowlist = ALLOWED_SLICE_METRICS | _safe_extra_metrics(allowed_metrics)
    salt_allowlist = _safe_allowed_salts(allowed_salts)

    def _clean_sub_dict(raw_map) -> dict | None:
        if not isinstance(raw_map, dict):
            return None
        clean_sub = {}
        for sk, sv in raw_map.items():
            if len(clean_sub) >= _MAX_TRACK_SUBMETRICS:
                break
            if not isinstance(sk, str) or sk.lower() in SENSITIVE_RESIDUAL_KEYS or sk not in metric_allowlist:
                continue
            num, ok = _clean_numeric_metric(sv)
            if ok:
                clean_sub[sk] = num
        return clean_sub or None

    samples = raw_breakdown.get("samples")
    if salt_allowlist and isinstance(samples, list) and samples:
        cleaned_samples = []
        seen_salts: set[str] = set()
        duplicate_salt = False
        for entry in samples[:_MAX_BREAKDOWN_SAMPLES]:
            if not isinstance(entry, dict):
                continue
            salt = _normalize_salt_id(entry.get("salt"))
            if salt is None or salt not in salt_allowlist:
                continue
            if salt in seen_salts:
                duplicate_salt = True
                break
            seen_salts.add(salt)
            item: dict = {"salt": salt}
            if isinstance(entry.get("valid"), bool):
                item["valid"] = entry["valid"]
            score_val, score_ok = _clean_numeric_metric(entry.get("score"))
            if score_ok and score_val is not None:
                item["score"] = float(score_val)
            raw_tracks = entry.get("tracks")
            if isinstance(raw_tracks, dict):
                tracks = {}
                for tk, tv in raw_tracks.items():
                    if len(tracks) >= _MAX_BREAKDOWN_TRACKS:
                        break
                    if (
                        not isinstance(tk, str)
                        or not _SAFE_METRIC_KEY_RE.fullmatch(tk)
                        or tk.lower() in SENSITIVE_RESIDUAL_KEYS
                        or not isinstance(tv, dict)
                    ):
                        continue
                    kept = {}
                    for fk, fv in tv.items():
                        if not isinstance(fk, str) or fk.lower() in SENSITIVE_RESIDUAL_KEYS:
                            continue
                        if fk == "status":
                            if isinstance(fv, str) and _SAFE_STATUS_TOKEN_RE.fullmatch(fv.strip()):
                                kept["status"] = fv.strip()
                        elif fk == "valid":
                            if isinstance(fv, bool):
                                kept["valid"] = fv
                        elif fk in ("metrics", "resources"):
                            sub = _clean_sub_dict(fv)
                            if sub:
                                kept[fk] = sub
                        elif fk in metric_allowlist:
                            num, ok = _clean_numeric_metric(fv)
                            if ok:
                                kept[fk] = num
                    if kept:
                        tracks[tk] = kept
                if tracks:
                    item["tracks"] = tracks
            if len(item) > 1:
                cleaned_samples.append(item)
        if not duplicate_salt and cleaned_samples:
            return {"samples": cleaned_samples}

    clean = {}
    for key, value in raw_breakdown.items():
        if len(clean) >= _MAX_BREAKDOWN_KEYS:
            break
        if not isinstance(key, str) or key.lower() in SENSITIVE_RESIDUAL_KEYS:
            continue
        if key == "status":
            if isinstance(value, str) and _SAFE_STATUS_TOKEN_RE.fullmatch(value.strip()):
                clean["status"] = value.strip()
            continue
        if key not in metric_allowlist:
            continue
        num, ok = _clean_numeric_metric(value)
        if ok:
            clean[key] = num
    return clean or None


def _quantile(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return round(sorted_vals[0], 6)
    pos = (len(sorted_vals) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = pos - lo
    return round(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac, 6)


def summarize_residuals(per_sample_errors, *, expose_val_residuals: bool = False, top_k: int = 10) -> dict | None:
    """Compute non-leaky aggregate residual diagnostics; emit row-level residuals ONLY if explicitly authorized."""
    if not isinstance(per_sample_errors, list) or not per_sample_errors:
        return None
    finite_abs: list[float] = []
    nan_or_inf = 0
    detailed_rows: list[tuple[float, dict]] = []

    for idx, item in enumerate(per_sample_errors):
        if isinstance(item, dict):
            raw_err = item.get("error")
            if raw_err is None and isinstance(item.get("y_true"), (int, float)) and isinstance(item.get("y_pred"), (int, float)):
                raw_err = float(item["y_pred"]) - float(item["y_true"])
            if not isinstance(raw_err, (int, float)) or not isfinite(float(raw_err)):
                nan_or_inf += 1
                continue
            err_val = float(raw_err)
            abs_err = abs(err_val)
            finite_abs.append(abs_err)
            if expose_val_residuals:
                detailed_rows.append((
                    abs_err,
                    {
                        "id": item.get("id", idx),
                        "y_true": item.get("y_true"),
                        "y_pred": item.get("y_pred"),
                        "error": round(err_val, 6),
                    },
                ))
        elif isinstance(item, (int, float)):
            if not isfinite(float(item)):
                nan_or_inf += 1
                continue
            err_val = float(item)
            abs_err = abs(err_val)
            finite_abs.append(abs_err)
            if expose_val_residuals:
                detailed_rows.append((abs_err, {"id": idx, "y_true": None, "y_pred": None, "error": round(err_val, 6)}))
        else:
            nan_or_inf += 1

    finite_abs.sort()
    if finite_abs:
        p50 = _quantile(finite_abs, 0.50)
        p90 = _quantile(finite_abs, 0.90)
        p95 = _quantile(finite_abs, 0.95)
        p99 = _quantile(finite_abs, 0.99)
        vmax = round(finite_abs[-1], 6)
        quantiles = {"p50": p50, "p90": p90, "p95": p95, "p99": p99, "max": vmax}
        p25 = _quantile(finite_abs, 0.25)
        p75 = _quantile(finite_abs, 0.75)
        iqr = max(0.0, p75 - p25)
        threshold = max(p95 * 3.0, p50 + 5.0 * iqr) if (p95 > 0 or iqr > 0) else p99
        extreme_outliers = sum(1 for v in finite_abs if v > threshold)
    else:
        quantiles = None
        extreme_outliers = 0

    out = {
        "error_quantiles": quantiles,
        "nan_or_inf_count": nan_or_inf,
        "extreme_outlier_count": extreme_outliers,
    }
    if expose_val_residuals:
        detailed_rows.sort(key=lambda pair: pair[0], reverse=True)
        out["worst_residuals"] = [row for _, row in detailed_rows[: max(1, int(top_k))]]
    return out


def build_eval_telemetry(
    result: dict,
    *,
    eval_wall_sec: float,
    vram_peak: tuple[int | None, int | None] = (None, None),
    telemetry_config: dict | None = None,
) -> dict:
    """Build objective factual telemetry for `rsi eval` while enforcing strict anti-leakage on residuals."""
    cfg = telemetry_config or {}
    expose = bool(cfg.get("expose_val_residuals", False))
    raw_errors = result.get("per_sample_errors")
    if raw_errors is None:
        raw_errors = result.get("residuals")

    sample_count = result.get("sample_count")
    if not isinstance(sample_count, int) or sample_count <= 0:
        if isinstance(result.get("rows"), int) and result["rows"] > 0:
            sample_count = int(result["rows"])
        elif isinstance(raw_errors, list) and len(raw_errors) > 0:
            sample_count = len(raw_errors)
        else:
            sample_count = None

    wall = round(max(0.0, float(eval_wall_sec)), 4)
    ms_per_sample = round((wall * 1000.0) / sample_count, 4) if sample_count else None

    full_test_samples = cfg.get("full_test_samples")
    full_test_scale = cfg.get("full_test_scale")
    estimated_full = None
    if isinstance(full_test_samples, int) and full_test_samples > 0 and sample_count:
        estimated_full = round(wall * (full_test_samples / sample_count), 3)
    elif isinstance(full_test_scale, (int, float)) and isfinite(float(full_test_scale)) and float(full_test_scale) > 0:
        estimated_full = round(wall * float(full_test_scale), 3)

    peak_vram_mb, total_vram_mb = vram_peak
    telemetry: dict = {
        "eval_wall_sec": wall,
        "sample_count": sample_count,
        "ms_per_sample": ms_per_sample,
        "estimated_full_test_sec": estimated_full,
        "peak_vram_mb": peak_vram_mb,
        "total_vram_mb": total_vram_mb,
    }
    budget_sec = cfg.get("inference_budget_sec")
    if isinstance(budget_sec, (int, float)) and isfinite(float(budget_sec)) and float(budget_sec) > 0:
        telemetry["inference_budget_sec"] = float(budget_sec)
        if estimated_full is not None:
            telemetry["within_inference_budget"] = bool(estimated_full <= float(budget_sec))

    allowed_metrics = cfg.get("allowed_metrics")
    allowed_salts = cfg.get("allowed_salts")
    residual_summary = summarize_residuals(raw_errors, expose_val_residuals=expose)
    if residual_summary is not None:
        telemetry.update(residual_summary)
    error_slices = sanitize_error_slices(result.get("error_slices"), allowed_metrics=allowed_metrics)
    if error_slices is not None:
        telemetry["error_slices"] = error_slices
    breakdown = sanitize_breakdown(
        result.get("breakdown"),
        allowed_metrics=allowed_metrics,
        allowed_salts=allowed_salts,
    )
    if breakdown is not None:
        telemetry["breakdown"] = breakdown
    return telemetry


_PUBLIC_TELEMETRY_NUMERIC_FIELDS = (
    "eval_wall_sec",
    "probe_wall_sec",
    "sample_count",
    "ms_per_sample",
    "estimated_full_test_sec",
    "peak_vram_mb",
    "total_vram_mb",
    "inference_budget_sec",
    "nan_or_inf_count",
    "extreme_outlier_count",
)
_QUANTILE_FIELDS = ("p50", "p90", "p95", "p99", "max")


def sanitize_public_telemetry(telem, *, telemetry_config: dict | None = None) -> dict | None:
    """Strictly project public eval telemetry so unapproved breakdown/sample/private fields never surface."""
    if not isinstance(telem, dict):
        return None
    cfg = telemetry_config or {}
    out: dict = {}
    for field in _PUBLIC_TELEMETRY_NUMERIC_FIELDS:
        if field in telem:
            val, ok = _clean_numeric_metric(telem[field])
            if ok:
                out[field] = val
    if isinstance(telem.get("within_inference_budget"), bool):
        out["within_inference_budget"] = telem["within_inference_budget"]
    if "error_quantiles" in telem:
        raw_q = telem["error_quantiles"]
        if raw_q is None:
            out["error_quantiles"] = None
        elif isinstance(raw_q, dict):
            clean_q = {}
            for qk in _QUANTILE_FIELDS:
                if qk in raw_q:
                    qv, ok = _clean_numeric_metric(raw_q[qk])
                    if ok and qv is not None:
                        clean_q[qk] = qv
            if clean_q:
                out["error_quantiles"] = clean_q
    allowed_metrics = cfg.get("allowed_metrics")
    allowed_salts = cfg.get("allowed_salts")
    if "error_slices" in telem:
        slices = sanitize_error_slices(telem["error_slices"], allowed_metrics=allowed_metrics)
        if slices is not None:
            out["error_slices"] = slices
    if "breakdown" in telem:
        breakdown = sanitize_breakdown(
            telem["breakdown"],
            allowed_metrics=allowed_metrics,
            allowed_salts=allowed_salts,
        )
        if breakdown is not None:
            out["breakdown"] = breakdown
    if bool(cfg.get("expose_val_residuals", False)) and isinstance(telem.get("worst_residuals"), list):
        safe_rows = []
        for entry in telem["worst_residuals"][:32]:
            if isinstance(entry, dict):
                safe_rows.append({k: entry.get(k) for k in ("id", "y_true", "y_pred", "error") if k in entry})
        if safe_rows:
            out["worst_residuals"] = safe_rows
    return out or None


DELIVERY_DIAGNOSTIC_PREFIX = "DELIVERY_DIAGNOSTIC: "
_DELIVERY_SLUG_PAT = r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}/[A-Za-z0-9][A-Za-z0-9._-]{0,127}"
_DELIVERY_SLUG_OR_INVALID_PAT = rf"(?:{_DELIVERY_SLUG_PAT}|\[invalid-slug\])"
_DELIVERY_UNAPPROVED_GROUP_PAT = (
    rf"(?:dataset_sources|model_sources|kernel_sources)="
    rf"\[{_DELIVERY_SLUG_OR_INVALID_PAT}(?:, {_DELIVERY_SLUG_OR_INVALID_PAT}){{0,4}}\]"
    rf"(?: \(\+[1-9][0-9]* more\))?"
)
_PUBLIC_DELIVERY_DIAGNOSTIC_RE = re.compile(
    r"^(?:"
    r"type_c_not_private"
    r"|type_c_gpu_required"
    r"|type_c_missing_metadata"
    r"|type_c_missing_code_file"
    r"|type_c_syntax_error"
    r"|type_c_missing_baseline_sources"
    r"|type_c_internet_must_be_disabled"
    r"|type_c_empty_file"
    r"|type_c_broken_symlink"
    r"|type_c_smoke_not_frozen"
    r"|type_c_bundle_rejected"
    r"|type_c_forbidden_pattern(?:: rule#[1-9][0-9]{0,4})?"
    r"|type_c_(?:local_asset_path|asset_not_ready|asset_route_mismatch|asset_original_forbidden|companion_quota_exceeded)"
    r"|type_c_source_too_large: [0-9]{1,12} > [0-9]{1,12}"
    r"|type_c_hidden_companion_asset"
    rf"|type_c_unapproved_source: {_DELIVERY_UNAPPROVED_GROUP_PAT}(?:; {_DELIVERY_UNAPPROVED_GROUP_PAT}){{0,2}}"
    r"|type_c_staged_smoke_failed(?:: (?:rc=-?[0-9]{1,6}|timeout|schema_invalid))?"
    r"|direct_zip_delivery_rejected"
    r"|csv_schema_invalid"
    r"|delivery_rejected"
    r")$"
)


def parse_public_delivery_diagnostic(raw: object, *, max_len: int = 240) -> str | None:
    """Validate a single-line delivery diagnostic against the strict public allowlist."""
    if not isinstance(raw, str):
        return None
    text = raw.strip()
    if not text or len(text) > max_len or "\n" in text or "\r" in text:
        return None
    if _PUBLIC_DELIVERY_DIAGNOSTIC_RE.fullmatch(text) is None:
        return None
    return text


def _read_sanitized_delivery_error(
    log_path: Path,
    *,
    allowed_root: Path | None = None,
    private_roots=(),
    max_bytes: int = 16384,
    max_len: int = 240,
) -> str:
    """Read only an allowlisted structured diagnostic from the bounded tail of a controlled delivery log."""
    _ = private_roots  # Retained only for signature compatibility; strict allowlist forbids free text.
    target = Path(log_path)
    try:
        if target.is_symlink():
            return "delivery_rejected"
        if allowed_root is not None:
            root_resolved = Path(allowed_root).resolve(strict=True)
            parent_resolved = target.parent.resolve(strict=True)
            if not parent_resolved.is_relative_to(root_resolved):
                return "delivery_rejected"
            rel_parent = parent_resolved.relative_to(root_resolved)
            cursor = root_resolved
            for part in rel_parent.parts:
                cursor = cursor / part
                if cursor.is_symlink():
                    return "delivery_rejected"
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
        fd = os.open(target, flags)
    except OSError:
        return "delivery_rejected"
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            return "delivery_rejected"
        start = max(0, int(st.st_size) - max(1, int(max_bytes)))
        if start > 0:
            os.lseek(fd, start, os.SEEK_SET)
        chunks: list[bytes] = []
        remaining = max(1, int(max_bytes))
        while remaining > 0:
            chunk = os.read(fd, remaining)
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
    except OSError:
        return "delivery_rejected"
    finally:
        with suppress(OSError):
            os.close(fd)
    data = b"".join(chunks)
    if start > 0 and b"\n" in data:
        data = data.split(b"\n", 1)[1]
    raw = data.decode("utf-8", errors="replace")
    lines = [line.strip() for line in raw.splitlines() if line.strip()]
    for line in reversed(lines):
        if line.startswith("DELIVERY_DIAGNOSTIC:"):
            candidate = line[len("DELIVERY_DIAGNOSTIC:"):].strip()
            parsed = parse_public_delivery_diagnostic(candidate, max_len=max_len)
            return parsed or "delivery_rejected"
    return "delivery_rejected"


class EvalQueue:
    def __init__(
        self,
        host,
        work,
        ruler,
        deadline,
        stages,
        *,
        concurrency=2,
        queue_limit=32,
        telemetry_config=None,
        submission_end=None,
        eval_intake_margin=30.0,
        companion_stage_seconds=0,
    ):
        if (not stages or not all(type(limit) in (int, float) and isfinite(limit) and limit > 0
                                  for _, limit, _ in stages)
                or not 1 <= concurrency <= queue_limit
                or type(eval_intake_margin) not in (int, float)
                or not isfinite(eval_intake_margin)
                or eval_intake_margin < 0):
            raise ValueError("invalid evaluation stage policy")
        self.host, self.work, self.artifacts = host, work, Artifacts(host)
        self.ruler, self.deadline, self.stages, self.limit = ruler, deadline, stages, queue_limit
        self.concurrency = int(concurrency)
        self.research_end = float(deadline)
        self.eval_intake_margin = float(eval_intake_margin)
        self.companion_stage_seconds = companion_stage_seconds
        self.telemetry_config = dict(telemetry_config or {})
        self.vram_sampler = self.telemetry_config.get("vram_sampler")
        if submission_end is not None:
            self.submission_end = float(submission_end)
            self.latest_start = min(self.research_end - self.eval_intake_margin, self.submission_end - 90.0)
            self.drain_deadline = max(self.latest_start, self.submission_end - 30.0)
        else:
            # Backward-compatible default when caller only supplies research_end (e.g., short unit tests).
            total_stage_limit = sum(limit for _, limit, _ in stages)
            self.submission_end = self.research_end
            self.latest_start = self.research_end - min(self.eval_intake_margin, total_stage_limit)
            self.drain_deadline = self.research_end
        self.jobs = host / "eval"
        self.jobs.mkdir(mode=0o700, exist_ok=True)
        self.lock = Lock()
        self.events = {}
        self.closed = False
        self.pool = ThreadPoolExecutor(max_workers=concurrency, thread_name_prefix="gen2-eval")
        for row in self.rows():
            if row["state"] in ACTIVE:
                self._start(row)

    def intake_status(self, now: float | None = None) -> dict:
        ts = time.time() if now is None else float(now)
        closes_at = float(self.latest_start)
        closes_in = max(0, int(round(closes_at - ts)))
        is_open = (not self.closed) and (ts < closes_at)
        return {
            "eval_intake_open": is_open,
            "eval_intake_closes_at": closes_at,
            "eval_intake_closes_in_sec": closes_in,
        }

    def stop_intake(self) -> None:
        with self.lock:
            self.closed = True

    def _path(self, cid):
        return self.jobs / f"{identifier(cid)}.json"

    def rows(self):
        return [read_object(path, "eval receipt") for path in self.jobs.glob("*.json")]

    def status(self, cid):
        return read_object(self._path(cid), "eval receipt")

    def _queue_facts(self) -> dict:
        rows = self.rows()
        queued_count = 0
        running_count = 0
        latest_finished_at = None
        last_completed_eval_seconds = None
        for row in rows:
            state = row.get("state")
            if state == "queued":
                queued_count += 1
            elif state == "running":
                running_count += 1
            elif state == "scored":
                started = row.get("started_at")
                finished = row.get("finished_at")
                if (
                    type(started) in (int, float)
                    and type(finished) in (int, float)
                    and isfinite(started)
                    and isfinite(finished)
                    and finished >= started
                ):
                    if latest_finished_at is None or finished > latest_finished_at:
                        latest_finished_at = float(finished)
                        last_completed_eval_seconds = round(float(finished) - float(started), 3)
        return {
            "queued_count": queued_count,
            "running_count": running_count,
            "max_concurrent": self.concurrency,
            "last_completed_eval_seconds": last_completed_eval_seconds,
        }

    def submit(self, request):
        remaining = self.latest_start - time.time()
        if remaining <= 0 or self.closed:
            raise ValueError("latest eval start has passed")
        with self.lock:
            if len(self.events) >= self.limit:
                raise ValueError("eval queue is full")
        frozen = self.artifacts.capture(self.work, request, self.ruler, time.monotonic() + min(remaining, 600))
        path = self._path(frozen["id"])
        with self.lock:
            if path.exists():
                return {
                    "eval_id": frozen["id"],
                    "state": self.status(frozen["id"])["state"],
                    "deduplicated": True,
                    **self._queue_facts(),
                }
            if self.closed or time.time() >= self.latest_start:
                raise ValueError("latest eval start has passed")
            if len(self.events) >= self.limit:
                raise ValueError("eval queue is full")
            row = {**frozen, "state": "queued", "queued_at": time.time(), "metric": self.ruler[0],
                   "fold": self.ruler[1], "seed": self.ruler[2], "note": str(request.get("note") or "")[:2000],
                   "dev_score": None, "proxy_score": None, "delivery": None}
            write_object(path, row)
            facts = self._queue_facts()
            self._start(row)
        return {"eval_id": frozen["id"], "state": "queued", "deduplicated": False, **facts}

    def _start(self, row):
        event = Event()
        self.events[row["id"]] = event
        self.pool.submit(self._evaluate, row, event)

    def cancel(self, cid):
        with self.lock:
            row = self.status(cid)
            if event := self.events.get(cid):
                event.set()
                return {"eval_id": cid, "state": row["state"], "cancel_requested": True}
            return {"eval_id": cid, "state": row["state"], "cancel_requested": False}

    def _evaluate(self, row, event):
        path = self._path(row["id"])
        try:
            if event.is_set():
                row["state"] = "cancelled"
            elif time.time() >= self.drain_deadline:
                row.update(state="timeout", error="latest_start_passed")
            else:
                row.update(state="running", started_at=time.time(), dev_score=None, proxy_score=None, delivery=None)
                artifact = stored_path(self.host, row["id"], row["identity"])
                for stage, limit, command in self.stages:
                    if event.is_set():
                        raise InterruptedError
                    if stage == "delivery" and row.get("artifact_bytes", 0) >= 100 * 1024**2:
                        limit += self.companion_stage_seconds
                    row.update(stage=stage)
                    write_object(path, row)
                    stage_start = time.monotonic()
                    vram_stop = Event()
                    vram_peak = [None, None]

                    def _sample_vram():
                        sampler = self.vram_sampler
                        if sampler is None:
                            return
                        while not vram_stop.is_set():
                            with suppress(Exception):
                                snap = sampler()
                                if isinstance(snap, tuple) and len(snap) == 2:
                                    used, total = snap
                                    if isinstance(used, (int, float)):
                                        vram_peak[0] = int(used) if vram_peak[0] is None else max(vram_peak[0], int(used))
                                    if isinstance(total, (int, float)):
                                        vram_peak[1] = int(total) if vram_peak[1] is None else max(vram_peak[1], int(total))
                            vram_stop.wait(0.25)

                    vram_thread = None
                    if stage == "score" and self.vram_sampler is not None:
                        vram_thread = Thread(target=_sample_vram, daemon=True)
                        vram_thread.start()
                    try:
                        result = self._run_stage(
                            command(row, artifact),
                            event,
                            limit,
                            self.host / f"{row['id']}-{stage}.log",
                            stage=stage,
                        )
                    finally:
                        vram_stop.set()
                        if vram_thread is not None:
                            vram_thread.join(timeout=1.0)
                    stage_wall = time.monotonic() - stage_start
                    if stage == "score":
                        dev_score = result.get("dev_score")
                        if type(dev_score) not in (int, float) or not isfinite(dev_score):
                            raise ScoreSchemaError("invalid judge score")
                        proxy_score = result.get("proxy_score")
                        if proxy_score is not None and (type(proxy_score) not in (int, float) or not isfinite(proxy_score)):
                            raise ScoreSchemaError("invalid judge score")
                        row["dev_score"] = dev_score
                        if proxy_score is not None:
                            row["proxy_score"] = proxy_score
                        row["telemetry"] = build_eval_telemetry(
                            result,
                            eval_wall_sec=stage_wall,
                            vram_peak=(vram_peak[0], vram_peak[1]),
                            telemetry_config=self.telemetry_config,
                        )
                    else:
                        row["delivery"] = result
                        if isinstance(row.get("telemetry"), dict):
                            row["telemetry"]["probe_wall_sec"] = round(max(0.0, float(stage_wall)), 4)
                row["state"] = "scored"
        except InterruptedError:
            row.update(state="cancelled", error="cancelled")
        except TimeoutError:
            row.update(state="timeout", error="stage_timeout")
        except ScoreSchemaError:
            row.update(state="error", error="score_schema_error")
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError):
            failed_stage = row.get("stage", "eval")
            update = {"state": "error", "error": f"{failed_stage}_failed"}
            if failed_stage == "delivery":
                detail = _read_sanitized_delivery_error(
                    self.host / f"{row['id']}-delivery.log",
                    allowed_root=self.host,
                )
                update["delivery_error"] = detail
                update["error"] = f"delivery_failed: {detail}"
            row.update(update)
        finally:
            row["finished_at"] = time.time()
            with self.lock:
                self.events.pop(row["id"], None)
                write_object(path, row)

    def _run_stage(self, command, event, limit, log, *, stage: str | None = None):
        deadline = time.monotonic() + min(limit, max(0.0, self.drain_deadline - time.time()))
        receipt = log.with_suffix(".receipt")
        receipt.unlink(missing_ok=True)
        with log.open("wb") as errors, receipt.open("wb") as output:
            command = ["/usr/bin/timeout", "--kill-after=3s", f"{limit}s", *command]
            with subprocess.Popen(command, stdout=output, stderr=errors, stdin=subprocess.DEVNULL,
                                  start_new_session=True) as proc:
                while proc.poll() is None:
                    if event.wait(.15) or time.monotonic() >= deadline:
                        # Timeout leads its own process group, including the scorer's namespace children.
                        with suppress(ProcessLookupError):
                            os.killpg(proc.pid, signal.SIGKILL)
                        proc.wait()
                        if event.is_set():
                            raise InterruptedError
                        raise TimeoutError
                if proc.returncode in (124, 137):
                    raise TimeoutError
                if stage == "score" and proc.returncode == SCORE_SCHEMA_ERROR_EXIT_CODE:
                    raise ScoreSchemaError("invalid judge score")
                if proc.returncode:
                    raise ValueError("judge stage rejected the candidate")
        try:
            return read_object(receipt, "judge stage receipt")
        except ValueError as exc:
            if stage == "score":
                raise ScoreSchemaError("invalid judge score receipt") from exc
            raise

    def close(self, *, wait_until: float | None = None, on_tick=None):
        with self.lock:
            self.closed = True
        if wait_until is not None:
            while time.time() < wait_until:
                with self.lock:
                    if not self.events:
                        break
                if on_tick is not None:
                    on_tick()
                time.sleep(0.25)
        with self.lock:
            self.closed = True
            for event in self.events.values():
                event.set()
        self.pool.shutdown()
