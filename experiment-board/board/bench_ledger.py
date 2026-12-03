"""Read-only Master Benchmark Ledger (`ledger.jsonl`) loader and live-overlay aggregator."""

from __future__ import annotations

import json
import math
import os
import re
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

DEFAULT_BENCH_LEDGER_PATH = Path("/mnt/disk1/zengzhitao/rsi-research/experiments/ledger.jsonl")

PURITY_ORDER: Tuple[str, ...] = (
    "PURE_CAUSAL",
    "EARLY_STOP",
    "CONFOUNDED",
    "INFRA_FAIL",
    "EXPLORATORY",
    "OFFLINE_PROXY",
    "LIVE",
)

_LIVE_ACTIVE_STATUSES = frozenset({"running", "closeout"})
_SEED_SUFFIX_RE = re.compile(r"-(42|2026|\d{1,5})$")
_CODEX_ARM_RE = re.compile(r"-(bare|skill-m)(?:-\d+)?$", re.IGNORECASE)
_META_SUFFIX = "-meta"


def _finite_float(val: Any) -> Optional[float]:
    if isinstance(val, bool) or val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _safe_int(val: Any) -> Optional[int]:
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, int):
        return val
    try:
        return int(str(val).strip())
    except (TypeError, ValueError):
        return None


def format_model_label(model: Any) -> Optional[str]:
    """Normalize `model` (str, list[str], or None) into a concise display string."""
    if model is None:
        return None
    if isinstance(model, str):
        s = model.strip()
        return s or None
    if isinstance(model, (list, tuple)):
        parts = [str(x).strip() for x in model if str(x or "").strip()]
        return " + ".join(parts) if parts else None
    s = str(model).strip()
    return s or None


def compute_ledger_total_tokens(tokens: Any) -> int:
    """Compute total tokens (`input + output`) from a ledger `tokens` object."""
    if not isinstance(tokens, dict):
        return 0
    inp = _safe_int(tokens.get("input")) or 0
    out = _safe_int(tokens.get("output")) or 0
    return max(0, inp) + max(0, out)


def canonical_exp_dir_from_source_path(source_path: Optional[str]) -> Optional[str]:
    """Map a ledger `source_path` (file, `-meta` dir, or run dir) to its canonical `exp_dir`."""
    raw = str(source_path or "").strip()
    if not raw:
        return None
    # Strip trailing slashes while preserving root
    norm = os.path.normpath(raw)
    base = os.path.basename(norm)
    # If it points to a file (JSON/MD/CSV/etc.), step up to parent directory
    if "." in base and not base.startswith("."):
        norm = os.path.dirname(norm)
        base = os.path.basename(norm)
    # If it points to `<exp_dir>/run`, step up to `<exp_dir>`
    if base == "run":
        norm = os.path.dirname(norm)
        base = os.path.basename(norm)
    # If it points to `<exp_dir>-meta`, strip `-meta`
    if base.endswith(_META_SUFFIX) and len(base) > len(_META_SUFFIX):
        norm = os.path.join(os.path.dirname(norm), base[: -len(_META_SUFFIX)])
    if os.path.exists(norm):
        return os.path.realpath(norm)
    return os.path.normpath(norm)


def canonical_exp_dir_for_disk_run(run: Dict[str, Any]) -> Optional[str]:
    """Extract canonical `exp_dir` from a parsed disk run summary."""
    raw = str(run.get("exp_dir") or "").strip()
    if not raw:
        return None
    norm = os.path.normpath(raw)
    if os.path.basename(norm) == "run":
        norm = os.path.dirname(norm)
    if os.path.exists(norm):
        return os.path.realpath(norm)
    return norm


def normalize_arm_token(raw: Optional[str]) -> str:
    """Normalize an arm string for cross-source deduplication."""
    s = str(raw or "").strip().lower()
    if s in {"", "none", "null"}:
        return ""
    if s in {"archive", "d+u/archived-first", "archived-first"}:
        return "archive"
    return s


def infer_disk_run_arm(run: Dict[str, Any]) -> Optional[str]:
    """Infer a stable arm label for a disk-discovered benchmark run."""
    batch = str(run.get("batch") or "").strip()
    batch_low = batch.lower()
    leaf = str(run.get("name") or "").split("/")[-1]
    leaf_low = leaf.lower()
    cond = str(run.get("condition") or "").strip()
    u_en = bool(run.get("u_enabled"))
    m_ver = str(run.get("m_version") or "").strip().lower()

    if "codex-sol-ab" in batch_low:
        m = _CODEX_ARM_RE.search(leaf_low)
        if m:
            return m.group(1).lower()
        if "skill-m" in leaf_low or "6skills" in m_ver:
            return "skill-m"
        if "bare" in leaf_low or "m0-bare" in m_ver:
            return "bare"

    if "lite6-20261117" in batch_low:
        if leaf_low.startswith("archive-"):
            return "D+U/archived-first"
        if leaf.endswith("-D+U") or (cond.upper() == "D" and u_en) or "m1-u-reflection" in m_ver:
            return "D+U"
        if leaf.endswith("-D"):
            return "D"
        if leaf.endswith("-S"):
            return "S"
        return cond.upper() or None

    if "lite-ab-20261201" in batch_low:
        return "obscura-r10-astra"
    if "lite-ds-20261201" in batch_low:
        return "obscura-r10-deepseek"

    # Generic pattern: `<slug>-<arm>-<seed>` if slug is a known prefix of leaf
    comp = str(run.get("competition") or "").strip().lower()
    if comp and leaf_low.startswith(comp + "-"):
        rest = leaf[len(comp) + 1 :]
        rest = _SEED_SUFFIX_RE.sub("", rest).strip("-")
        if rest and not rest.isdigit():
            return rest

    if cond:
        return f"{cond}+U" if (cond.upper() == "D" and u_en) else cond
    return None


def infer_disk_run_round(run: Dict[str, Any]) -> Optional[int]:
    """Infer round number (1 or 2) from a disk-discovered benchmark run when available."""
    batch_low = str(run.get("batch") or "").lower()
    m_ver = str(run.get("m_version") or "").lower()
    scope = str(run.get("benchmark_scope") or "").lower()
    leaf = str(run.get("name") or "").split("/")[-1].lower()
    if scope == "continuation" or "r2" in m_ver or "tree" in m_ver or leaf.endswith("-r2"):
        return 2
    if "lite-ab-20261201" in batch_low or "lite-ds-20261201" in batch_low:
        if run.get("baseline_score") is not None:
            return 2
        return 1
    return None


def extract_disk_run_seed(run: Dict[str, Any]) -> Optional[int]:
    if isinstance(run.get("seed"), int) and not isinstance(run.get("seed"), bool):
        return run["seed"]
    leaf = str(run.get("name") or "").split("/")[-1]
    m = _SEED_SUFFIX_RE.search(leaf)
    if m:
        return _safe_int(m.group(1))
    return None


def make_logical_key(
    campaign_id: Optional[str],
    task: Optional[str],
    arm: Optional[str],
    seed: Optional[int],
    round_val: Any,
) -> Tuple[str, str, str, Optional[int], Optional[str]]:
    return (
        str(campaign_id or "").strip().lower(),
        str(task or "").strip().lower(),
        normalize_arm_token(arm),
        _safe_int(seed),
        None if round_val is None else str(round_val).strip().lower(),
    )


def _date_to_epoch(date_str: Optional[str]) -> float:
    s = str(date_str or "").strip()
    if not s:
        return 0.0
    try:
        dt = datetime.strptime(s[:10], "%Y-%m-%d").replace(tzinfo=timezone.utc)
        return dt.timestamp()
    except ValueError:
        return 0.0


def _epoch_to_date(epoch: Optional[float]) -> Optional[str]:
    val = _finite_float(epoch)
    if val is None or val <= 0:
        return None
    try:
        return datetime.fromtimestamp(val, tz=timezone.utc).strftime("%Y-%m-%d")
    except (OSError, OverflowError, ValueError):
        return None


def _normalize_ledger_row(raw: Dict[str, Any], index: int) -> Dict[str, Any]:
    tokens_raw = raw.get("tokens")
    tokens: Optional[Dict[str, Optional[int]]] = None
    if isinstance(tokens_raw, dict):
        tokens = {
            "input": _safe_int(tokens_raw.get("input")),
            "cached": _safe_int(tokens_raw.get("cached")),
            "uncached": _safe_int(tokens_raw.get("uncached")),
            "output": _safe_int(tokens_raw.get("output")),
        }

    medal_raw = raw.get("medal")
    medal = str(medal_raw).strip().lower() if isinstance(medal_raw, str) and medal_raw.strip() else None

    valid_raw = raw.get("valid")
    valid: Optional[bool] = valid_raw if isinstance(valid_raw, bool) else None

    purity_raw = str(raw.get("causal_purity") or "").strip().upper()
    causal_purity = purity_raw or "EXPLORATORY"

    direction_raw = str(raw.get("direction") or "").strip().lower()
    direction = direction_raw if direction_raw in {"min", "max"} else None

    model_raw = raw.get("model")
    model_label = format_model_label(model_raw)

    return {
        "record_id": f"ledger:{index}",
        "source": "ledger",
        "run_id": None,
        "campaign_id": str(raw.get("campaign_id") or "").strip(),
        "date": str(raw.get("date") or "").strip() or None,
        "benchmark": str(raw.get("benchmark") or "").strip() or "Unknown",
        "split": str(raw.get("split") or "").strip() or None,
        "task": str(raw.get("task") or "").strip(),
        "arm": str(raw.get("arm") or "").strip() or None,
        "seed": _safe_int(raw.get("seed")),
        "round": _safe_int(raw.get("round")) if _safe_int(raw.get("round")) is not None else (
            str(raw.get("round")).strip() if raw.get("round") not in (None, "") else None
        ),
        "model": model_raw,
        "model_label": model_label,
        "code_sha": str(raw.get("code_sha") or "").strip() or None,
        "budget": str(raw.get("budget") or "").strip() or None,
        "metric": str(raw.get("metric") or "").strip() or None,
        "direction": direction,
        "local_dev": _finite_float(raw.get("local_dev")),
        "official_test": _finite_float(raw.get("official_test")),
        "dev_to_test_gap": _finite_float(raw.get("dev_to_test_gap")),
        "medal": medal,
        "rank": _safe_int(raw.get("rank")),
        "teams": _safe_int(raw.get("teams")),
        "valid": valid,
        "controller_status": str(raw.get("controller_status") or "").strip() or None,
        "tokens": tokens,
        "total_tokens": compute_ledger_total_tokens(tokens),
        "gpu_hours": _finite_float(raw.get("gpu_hours")),
        "wall_hours": _finite_float(raw.get("wall_hours")),
        "causal_purity": causal_purity,
        "source_path": str(raw.get("source_path") or "").strip() or None,
        "notes": str(raw.get("notes") or "").strip() or None,
    }


class BenchLedgerStore:
    """Thread-safe mtime/size-cached read-only loader for `ledger.jsonl`."""

    def __init__(self, ledger_path: Optional[Path] = DEFAULT_BENCH_LEDGER_PATH) -> None:
        self._path = ledger_path
        self._lock = threading.RLock()
        self._cached_sig: Optional[Tuple[int, int]] = None
        self._cached_mtime: Optional[float] = None
        self._cached_records: List[Dict[str, Any]] = []
        self._cached_meta: Dict[str, Any] = self._empty_meta()

    def _empty_meta(self, exists: bool = False, mtime: Optional[float] = None, parse_errors: int = 0) -> Dict[str, Any]:
        return {
            "path": str(self._path) if self._path is not None else None,
            "exists": exists,
            "mtime": mtime,
            "total_records": 0,
            "total_campaigns": 0,
            "mlebench_records": 0,
            "by_purity": {},
            "mlebench_by_purity": {},
            "parse_errors": parse_errors,
        }

    def load(self) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """Return `(normalized_records, ledger_meta)` with mtime/size caching."""
        with self._lock:
            if self._path is None:
                return [], self._empty_meta(exists=False)
            try:
                st = os.stat(self._path)
            except OSError:
                self._cached_sig = None
                self._cached_records = []
                self._cached_meta = self._empty_meta(exists=False)
                return [], dict(self._cached_meta)

            sig = (int(st.st_mtime_ns), int(st.st_size))
            if self._cached_sig == sig:
                return [dict(r) for r in self._cached_records], dict(self._cached_meta)

            records: List[Dict[str, Any]] = []
            parse_errors = 0
            try:
                with self._path.open("r", encoding="utf-8", errors="replace") as fh:
                    for idx, raw_line in enumerate(fh):
                        line = raw_line.strip()
                        if not line:
                            continue
                        try:
                            obj = json.loads(line)
                        except ValueError:
                            parse_errors += 1
                            continue
                        if not isinstance(obj, dict):
                            parse_errors += 1
                            continue
                        records.append(_normalize_ledger_row(obj, idx))
            except OSError:
                self._cached_sig = None
                self._cached_records = []
                self._cached_meta = self._empty_meta(exists=False)
                return [], dict(self._cached_meta)

            by_purity: Dict[str, int] = {}
            mle_by_purity: Dict[str, int] = {}
            campaigns: Set[str] = set()
            mle_count = 0
            for rec in records:
                cid = rec.get("campaign_id") or ""
                if cid:
                    campaigns.add(cid)
                p = rec.get("causal_purity") or "EXPLORATORY"
                by_purity[p] = by_purity.get(p, 0) + 1
                if str(rec.get("benchmark") or "").lower() == "mle-bench":
                    mle_count += 1
                    mle_by_purity[p] = mle_by_purity.get(p, 0) + 1

            meta = {
                "path": str(self._path),
                "exists": True,
                "mtime": float(st.st_mtime),
                "total_records": len(records),
                "total_campaigns": len(campaigns),
                "mlebench_records": mle_count,
                "by_purity": by_purity,
                "mlebench_by_purity": mle_by_purity,
                "parse_errors": parse_errors,
            }
            self._cached_sig = sig
            self._cached_mtime = float(st.st_mtime)
            self._cached_records = records
            self._cached_meta = meta
            return [dict(r) for r in records], dict(meta)


def _is_benchmark_disk_run(run: Dict[str, Any], known_mle_slugs: Set[str]) -> bool:
    """Return True if a disk-discovered run belongs to a benchmark campaign (not Kaggle live)."""
    if run.get("is_mlebench"):
        return True
    if str(run.get("profile") or "").strip().lower() == "benchmark":
        return True
    batch_low = str(run.get("batch") or "").lower()
    if "mlebench" in batch_low or "mle-bench" in batch_low or "bench" in batch_low:
        return True
    exp_dir = str(run.get("exp_dir") or "").replace("\\", "/")
    if "/rsi-research/" in exp_dir:
        return True
    comp = str(run.get("competition") or "").strip().lower()
    return bool(comp and comp in known_mle_slugs)


def build_ledger_match_indexes(
    ledger_records: Sequence[Dict[str, Any]],
) -> Tuple[Dict[str, int], Dict[Tuple[Any, ...], int], Dict[Tuple[Any, ...], int], Dict[Tuple[Any, ...], int]]:
    """Build multi-level lookup indexes from ledger records for deduplication and `run_id` linking."""
    by_exp_dir: Dict[str, int] = {}
    by_full_key: Dict[Tuple[Any, ...], int] = {}
    by_no_round_key: Dict[Tuple[Any, ...], int] = {}
    # Single-arm campaigns (e.g. lite-ab where disk has condition='D' vs ledger arm='obscura-r10-astra')
    arms_per_camp: Dict[str, Set[str]] = {}
    for rec in ledger_records:
        st = str(rec.get("controller_status") or "").lower()
        if st.startswith("preflight_rejected"):
            continue
        cid = str(rec.get("campaign_id") or "").strip().lower()
        arm = normalize_arm_token(rec.get("arm"))
        if cid and arm:
            arms_per_camp.setdefault(cid, set()).add(arm)

    by_single_arm_key: Dict[Tuple[Any, ...], int] = {}

    for idx, rec in enumerate(ledger_records):
        st = str(rec.get("controller_status") or "").lower()
        is_preflight = st.startswith("preflight_rejected")
        exp_dir = canonical_exp_dir_from_source_path(rec.get("source_path"))
        if exp_dir and exp_dir not in by_exp_dir:
            by_exp_dir[exp_dir] = idx
        if is_preflight:
            continue
        k_full = make_logical_key(
            rec.get("campaign_id"),
            rec.get("task"),
            rec.get("arm"),
            rec.get("seed"),
            rec.get("round"),
        )
        by_full_key.setdefault(k_full, idx)
        k_nr = (k_full[0], k_full[1], k_full[2], k_full[3])
        by_no_round_key.setdefault(k_nr, idx)
        if len(arms_per_camp.get(k_full[0], set())) <= 1:
            k_sa = (k_full[0], k_full[1], k_full[3], k_full[4])
            by_single_arm_key.setdefault(k_sa, idx)
            k_sa_nr = (k_full[0], k_full[1], k_full[3], None)
            by_single_arm_key.setdefault(k_sa_nr, idx)

    return by_exp_dir, by_full_key, by_no_round_key, by_single_arm_key


def match_disk_run_to_ledger(
    run: Dict[str, Any],
    indexes: Tuple[Dict[str, int], Dict[Tuple[Any, ...], int], Dict[Tuple[Any, ...], int], Dict[Tuple[Any, ...], int]],
) -> Optional[int]:
    """Return matched ledger record index for a disk-discovered run, or None if unlogged."""
    by_exp_dir, by_full_key, by_no_round_key, by_single_arm_key = indexes
    exp_dir = canonical_exp_dir_for_disk_run(run)
    if exp_dir and exp_dir in by_exp_dir:
        return by_exp_dir[exp_dir]

    campaign = str(run.get("batch") or "").strip()
    grade = run.get("official_grade") if isinstance(run.get("official_grade"), dict) else None
    task = str((grade.get("competition_id") if grade else None) or run.get("competition") or "").strip()
    arm = infer_disk_run_arm(run)
    seed = extract_disk_run_seed(run)
    rnd = infer_disk_run_round(run)

    k_full = make_logical_key(campaign, task, arm, seed, rnd)
    if k_full in by_full_key:
        return by_full_key[k_full]

    k_nr = (k_full[0], k_full[1], k_full[2], k_full[3])
    if k_nr in by_no_round_key:
        return by_no_round_key[k_nr]

    k_sa = (k_full[0], k_full[1], k_full[3], k_full[4])
    if k_sa in by_single_arm_key:
        return by_single_arm_key[k_sa]

    k_sa_nr = (k_full[0], k_full[1], k_full[3], None)
    if k_sa_nr in by_single_arm_key:
        return by_single_arm_key[k_sa_nr]

    return None


def _disk_run_to_overlay_record(run: Dict[str, Any], known_mle_slugs: Set[str]) -> Dict[str, Any]:
    eff_st = str(run.get("effective_status") or "").lower()
    is_active = eff_st in _LIVE_ACTIVE_STATUSES
    grade = run.get("official_grade") if isinstance(run.get("official_grade"), dict) else None
    task = str((grade.get("competition_id") if grade else None) or run.get("competition") or run.get("name") or "").strip()
    is_mle = bool(
        run.get("is_mlebench")
        or "mlebench" in str(run.get("batch") or "").lower()
        or "mle-bench" in str(run.get("batch") or "").lower()
        or task.lower() in known_mle_slugs
    )
    benchmark = "MLE-bench" if is_mle else str(run.get("batch") or "Benchmark")
    arm = infer_disk_run_arm(run)
    seed = extract_disk_run_seed(run)
    rnd = infer_disk_run_round(run)
    local_dev = _finite_float(run.get("best_local_score"))
    official_test = _finite_float(grade.get("score")) if grade else None
    gap = (
        round(official_test - local_dev, 6)
        if (official_test is not None and local_dev is not None)
        else None
    )
    medal: Optional[str] = None
    valid: Optional[bool] = None
    if grade:
        m = str(grade.get("medal") or "").lower()
        if m in {"gold", "silver", "bronze"}:
            medal = m
        elif grade.get("score") is not None or grade.get("valid_submission") is not None:
            medal = "none"
        if isinstance(grade.get("valid_submission"), bool):
            valid = grade["valid_submission"]

    inp_toks = _safe_int(run.get("input_tokens")) or 0
    out_toks = _safe_int(run.get("output_tokens")) or 0
    tokens = (
        {"input": inp_toks, "cached": None, "uncached": None, "output": out_toks}
        if (inp_toks > 0 or out_toks > 0)
        else None
    )
    gpu_s = _finite_float(run.get("gpu_charged_seconds"))
    wall_s = _finite_float(run.get("elapsed_seconds"))
    model = run.get("director_model")

    if is_active:
        purity = "LIVE"
    elif grade and str(grade.get("source") or "") == "early_stop":
        purity = "EARLY_STOP"
    elif eff_st in {"failed", "crashed"}:
        purity = "INFRA_FAIL"
    else:
        purity = "EXPLORATORY"

    return {
        "record_id": f"live:{run.get('run_id')}",
        "source": "live_overlay",
        "run_id": run.get("run_id"),
        "campaign_id": str(run.get("batch") or "live").strip(),
        "date": _epoch_to_date(run.get("started_epoch") or run.get("last_activity_epoch")),
        "benchmark": benchmark,
        "split": None,
        "task": task,
        "arm": arm,
        "seed": seed,
        "round": rnd,
        "model": model,
        "model_label": format_model_label(model),
        "code_sha": None,
        "budget": None,
        "metric": run.get("metric_name"),
        "direction": run.get("metric_mode"),
        "local_dev": local_dev,
        "official_test": official_test,
        "dev_to_test_gap": gap,
        "medal": medal,
        "rank": None,
        "teams": None,
        "valid": valid,
        "controller_status": eff_st or "unknown",
        "tokens": tokens,
        "total_tokens": inp_toks + out_toks,
        "gpu_hours": round(gpu_s / 3600.0, 2) if gpu_s is not None else None,
        "wall_hours": round(wall_s / 3600.0, 2) if wall_s is not None else None,
        "causal_purity": purity,
        "source_path": canonical_exp_dir_for_disk_run(run),
        "notes": f"Live overlay ({eff_st or 'running'})",
    }


def _common_source_prefix(paths: Sequence[str]) -> Optional[str]:
    clean = [p for p in paths if p]
    if not clean:
        return None
    if len(clean) == 1:
        p = clean[0]
        return os.path.dirname(p) if "." in os.path.basename(p) else p
    try:
        cp = os.path.commonpath(clean)
        return cp or clean[0]
    except ValueError:
        return clean[0]


def _group_campaigns(records: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    buckets: Dict[str, Dict[str, Any]] = {}
    for rec in records:
        cid = str(rec.get("campaign_id") or "unknown").strip() or "unknown"
        b = buckets.setdefault(
            cid,
            {
                "campaign_id": cid,
                "date": rec.get("date") or "",
                "benchmarks": set(),
                "tasks": set(),
                "records_count": 0,
                "arms": set(),
                "models": set(),
                "purity_counts": {},
                "graded_count": 0,
                "valid_count": 0,
                "gold": 0,
                "silver": 0,
                "bronze": 0,
                "live_count": 0,
                "source_paths": [],
            },
        )
        d = rec.get("date") or ""
        if d and d > b["date"]:
            b["date"] = d
        if rec.get("benchmark"):
            b["benchmarks"].add(str(rec["benchmark"]))
        if rec.get("task"):
            b["tasks"].add(str(rec["task"]))
        b["records_count"] += 1
        if rec.get("arm"):
            b["arms"].add(str(rec["arm"]))
        ml = rec.get("model_label") or format_model_label(rec.get("model"))
        if ml:
            b["models"].add(ml)
        p = str(rec.get("causal_purity") or "EXPLORATORY")
        b["purity_counts"][p] = b["purity_counts"].get(p, 0) + 1
        if rec.get("official_test") is not None:
            b["graded_count"] += 1
        if rec.get("valid") is True:
            b["valid_count"] += 1
        medal = str(rec.get("medal") or "").lower()
        if medal == "gold":
            b["gold"] += 1
        elif medal == "silver":
            b["silver"] += 1
        elif medal == "bronze":
            b["bronze"] += 1
        if rec.get("source") == "live_overlay":
            b["live_count"] += 1
        if rec.get("source_path"):
            b["source_paths"].append(str(rec["source_path"]))

    order_map = {p: i for i, p in enumerate(PURITY_ORDER)}
    out: List[Dict[str, Any]] = []
    for b in buckets.values():
        bench_list = sorted(b["benchmarks"])
        purities_sorted = sorted(
            b["purity_counts"].keys(),
            key=lambda p: (order_map.get(p, 99), p),
        )
        out.append(
            {
                "date": b["date"] or None,
                "campaign_id": b["campaign_id"],
                "benchmark": bench_list[0] if len(bench_list) == 1 else " / ".join(bench_list),
                "benchmarks": bench_list,
                "tasks_count": len(b["tasks"]),
                "records_count": b["records_count"],
                "arms": sorted(b["arms"]),
                "models": sorted(b["models"]),
                "purities": purities_sorted,
                "purity_counts": b["purity_counts"],
                "graded_count": b["graded_count"],
                "valid_count": b["valid_count"],
                "gold": b["gold"],
                "silver": b["silver"],
                "bronze": b["bronze"],
                "live_count": b["live_count"],
                "source_path": _common_source_prefix(b["source_paths"]),
            }
        )

    out.sort(
        key=lambda c: (
            0 if c["live_count"] > 0 else 1,
            -_date_to_epoch(c.get("date")),
            c["campaign_id"],
        )
    )
    return out


def build_bench_ledger_report(
    ledger_records: Sequence[Dict[str, Any]],
    ledger_meta: Dict[str, Any],
    all_runs: Sequence[Dict[str, Any]],
    known_mle_slugs: Set[str],
    now: float,
    *,
    benchmark: Optional[str] = None,
    purity: Optional[str] = None,
    campaign: Optional[str] = None,
    q: Optional[str] = None,
) -> Dict[str, Any]:
    """Combine `ledger.jsonl` master records with live disk overlay and apply optional filters."""
    combined: List[Dict[str, Any]] = [dict(r) for r in ledger_records]
    indexes = build_ledger_match_indexes(combined)

    live_overlay_count = 0
    for run in all_runs:
        if not _is_benchmark_disk_run(run, known_mle_slugs):
            continue
        eff_st = str(run.get("effective_status") or "").lower()
        is_active = eff_st in _LIVE_ACTIVE_STATUSES
        matched_idx = match_disk_run_to_ledger(run, indexes)

        if matched_idx is not None:
            # Link disk run_id so clicking a ledger row can open its detail view
            if combined[matched_idx].get("run_id") is None and run.get("run_id"):
                combined[matched_idx]["run_id"] = run["run_id"]
            # If the run is actively running/closeout (e.g. a previously held run just launched),
            # still overlay a LIVE record on top without dropping finalized history.
            if not is_active:
                continue
            if str(combined[matched_idx].get("controller_status") or "").lower() == "held_unlaunched":
                combined[matched_idx] = _disk_run_to_overlay_record(run, known_mle_slugs)
                live_overlay_count += 1
                continue

        if is_active or matched_idx is None:
            combined.append(_disk_run_to_overlay_record(run, known_mle_slugs))
            live_overlay_count += 1

    # Unfiltered totals across all combined records (so UI filter chips keep full counts)
    by_benchmark: Dict[str, int] = {}
    by_purity: Dict[str, int] = {}
    all_campaigns: Set[str] = set()
    for rec in combined:
        bm = str(rec.get("benchmark") or "Unknown")
        by_benchmark[bm] = by_benchmark.get(bm, 0) + 1
        p = str(rec.get("causal_purity") or "EXPLORATORY")
        by_purity[p] = by_purity.get(p, 0) + 1
        cid = str(rec.get("campaign_id") or "")
        if cid:
            all_campaigns.add(cid)

    # Sort benchmarks by count desc, then name
    by_benchmark_sorted = dict(
        sorted(by_benchmark.items(), key=lambda kv: (-kv[1], kv[0].lower()))
    )
    order_map = {p: i for i, p in enumerate(PURITY_ORDER)}
    by_purity_sorted = dict(
        sorted(by_purity.items(), key=lambda kv: (order_map.get(kv[0], 99), kv[0]))
    )

    # Apply query filters
    bm_f = (benchmark or "").strip().lower()
    pur_f = (purity or "").strip().upper()
    camp_f = (campaign or "").strip().lower()
    q_f = (q or "").strip().lower()

    filtered: List[Dict[str, Any]] = []
    for rec in combined:
        if bm_f and str(rec.get("benchmark") or "").strip().lower() != bm_f:
            continue
        if pur_f and str(rec.get("causal_purity") or "").strip().upper() != pur_f:
            continue
        if camp_f and str(rec.get("campaign_id") or "").strip().lower() != camp_f:
            continue
        if q_f:
            hay = " ".join(
                str(x)
                for x in (
                    rec.get("campaign_id"),
                    rec.get("benchmark"),
                    rec.get("task"),
                    rec.get("arm"),
                    rec.get("model_label"),
                    rec.get("controller_status"),
                    rec.get("causal_purity"),
                    rec.get("notes"),
                    rec.get("source_path"),
                    rec.get("code_sha"),
                )
                if x
            ).lower()
            if q_f not in hay:
                continue
        filtered.append(rec)

    # Sort records: live overlay first, newest date desc, campaign, task, arm
    filtered.sort(
        key=lambda r: (
            0 if r.get("source") == "live_overlay" else 1,
            -_date_to_epoch(r.get("date")),
            str(r.get("campaign_id") or ""),
            str(r.get("task") or ""),
            str(r.get("arm") or ""),
            r.get("seed") if isinstance(r.get("seed"), int) else -1,
        )
    )
    campaigns_out = _group_campaigns(filtered)

    return {
        "generated_at": now,
        "filters": {
            "benchmark": (benchmark or "").strip() or None,
            "purity": (purity or "").strip().upper() or None,
            "campaign": (campaign or "").strip() or None,
            "q": (q or "").strip() or None,
        },
        "totals": {
            "total_records": len(combined),
            "total_campaigns": len(all_campaigns),
            "benchmarks_count": len(by_benchmark_sorted),
            "by_benchmark": by_benchmark_sorted,
            "by_purity": by_purity_sorted,
            "live_overlay_count": live_overlay_count,
            "filtered_records": len(filtered),
            "filtered_campaigns": len(campaigns_out),
            "ledger_path": ledger_meta.get("path"),
            "ledger_exists": bool(ledger_meta.get("exists")),
            "ledger_mtime": ledger_meta.get("mtime"),
            "parse_errors": int(ledger_meta.get("parse_errors") or 0),
        },
        "campaigns": campaigns_out,
        "records": filtered,
    }
