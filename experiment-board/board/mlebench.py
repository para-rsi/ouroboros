"""MLE-Bench Lite / Full benchmark catalog, official threshold parser, and partition aggregator.

Strictly read-only:
- Reads official 22-task Lite split (`low.txt`), `medium.txt`, `high.txt`, `config.yaml`, and
  `leaderboard.csv` from the local `mle-bench` source tree to compute official Gold / Silver /
  Bronze / Median thresholds matching `mlebench/grade_helpers.py`.
- Scans prepared datasets under `mlebench_data_dir`.
- Attaches `OFFICIAL_GRADE.json` / `PRIVATE_GRADE.json` / `BENCHMARK_ENTRY.json` to discovered
  MLE-Bench runs and reads optional `operator/HOLD_NEXT.json` for queued/held trials.
"""

from __future__ import annotations

import csv
import json
import math
import os
import re
import statistics
import threading
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

DEFAULT_MLEBENCH_SOURCE_DIR = Path("/mnt/disk1/zengzhitao/rsi-lab/benchmarks/sources/mle-bench")
DEFAULT_MLEBENCH_DATA_DIR = Path("/mnt/disk2/zengzhitao/data/agent-benchmarks/mle-bench")

FALLBACK_LITE_SLUGS: Tuple[str, ...] = (
    "aerial-cactus-identification",
    "aptos2019-blindness-detection",
    "denoising-dirty-documents",
    "detecting-insults-in-social-commentary",
    "dog-breed-identification",
    "dogs-vs-cats-redux-kernels-edition",
    "histopathologic-cancer-detection",
    "jigsaw-toxic-comment-classification-challenge",
    "leaf-classification",
    "mlsp-2013-birds",
    "new-york-city-taxi-fare-prediction",
    "nomad2018-predict-transparent-conductors",
    "plant-pathology-2020-fgvc7",
    "random-acts-of-pizza",
    "ranzcr-clip-catheter-line-classification",
    "siim-isic-melanoma-classification",
    "spooky-author-identification",
    "tabular-playground-series-dec-2021",
    "tabular-playground-series-may-2022",
    "text-normalization-challenge-english-language",
    "text-normalization-challenge-russian-language",
    "the-icml-2013-whale-challenge-right-whale-redux",
)

_ACTIVE_STATUSES = frozenset({"running", "closeout", "crashed"})
_SEED_SUFFIX_RE = re.compile(r"-(42|2026|\d{1,5})$")


def _finite_float(val: Any) -> Optional[float]:
    if isinstance(val, bool) or val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _read_json_file(path: Path) -> Optional[Dict[str, Any]]:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8", errors="replace"))
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def _read_yaml_title(config_yaml: Path, fallback: str) -> str:
    if not config_yaml.is_file():
        return fallback
    try:
        for raw in config_yaml.read_text(encoding="utf-8", errors="replace").splitlines():
            line = raw.strip()
            if line.startswith("name:"):
                val = line.split(":", 1)[1].strip().strip('"').strip("'")
                if val:
                    return val
    except OSError:
        pass
    return fallback


def _read_leaderboard_scores(leaderboard_csv: Path) -> List[float]:
    if not leaderboard_csv.is_file():
        return []
    scores: List[float] = []
    try:
        with leaderboard_csv.open("r", encoding="utf-8", errors="replace", newline="") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                val = _finite_float(row.get("score"))
                if val is not None:
                    scores.append(val)
    except OSError:
        return []
    return scores


def compute_human_rank_pct(
    scores: List[float],
    score: Optional[float],
    lower_is_better: Optional[bool] = None,
) -> Optional[float]:
    """Compute exact HumanRank percentile (fraction * 100 of leaderboard teams beaten or tied)."""
    if not scores:
        return None
    if score is None:
        return 0.0
    s_val = _finite_float(score)
    if s_val is None:
        return 0.0
    lower = bool(scores[0] < scores[-1]) if lower_is_better is None else bool(lower_is_better)
    beaten = sum(1 for s in scores if (s_val <= s if lower else s_val >= s))
    return round((beaten * 100.0) / len(scores), 2)


def compute_mlebench_thresholds_from_csv(leaderboard_csv: Path) -> Optional[Dict[str, Any]]:
    """Compute official MLE-Bench medal & median thresholds matching `mlebench/grade_helpers.py`."""
    scores = _read_leaderboard_scores(leaderboard_csv)
    num_teams = len(scores)
    if num_teams <= 0:
        return None

    lower_is_better = bool(scores[0] < scores[-1])

    def _at(pos: int) -> float:
        idx = max(0, min(num_teams - 1, pos - 1))
        return float(scores[idx])

    if 1 <= num_teams < 100:
        gold = _at(max(1, int(num_teams * 0.1)))
        silver = _at(max(1, int(num_teams * 0.2)))
        bronze = _at(max(1, int(num_teams * 0.4)))
    elif 100 <= num_teams < 250:
        gold = _at(10)
        silver = _at(max(1, int(num_teams * 0.2)))
        bronze = _at(max(1, int(num_teams * 0.4)))
    elif 250 <= num_teams < 1000:
        gold = _at(10 + int(num_teams * 0.002))
        silver = _at(50)
        bronze = _at(100)
    else:
        gold = _at(10 + int(num_teams * 0.002))
        silver = _at(max(1, int(num_teams * 0.05)))
        bronze = _at(max(1, int(num_teams * 0.1)))

    med = float(statistics.median(scores))
    return {
        "gold_threshold": gold,
        "silver_threshold": silver,
        "bronze_threshold": bronze,
        "median_threshold": med,
        "is_lower_better": lower_is_better,
        "num_teams": num_teams,
        "top1_score": float(scores[0]),
    }


def load_mlebench_grade_for_run(exp_dir: str, run_dir: str) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Locate and parse official/private grade JSON for an MLE-Bench run directory."""
    exp_path = Path(exp_dir)
    run_path = Path(run_dir)
    candidates: List[Tuple[Path, str]] = [
        (exp_path / "OFFICIAL_GRADE.json", "official"),
        (run_path / "OFFICIAL_GRADE.json", "official"),
        (exp_path / "PRIVATE_GRADE.json", "private"),
        (exp_path.parent / f"{exp_path.name}-meta" / "PRIVATE_GRADE.json", "private"),
        (exp_path.parent / f"{exp_path.name}-meta" / "BENCHMARK_ENTRY.json", "private"),
    ]
    # Also check batch-level `results/<run_name>.json` (used by 20261201 batches)
    if exp_path.parent.name == "runs":
        candidates.append((exp_path.parent.parent / "results" / f"{exp_path.name}.json", "official"))

    for path, src_kind in candidates:
        raw = _read_json_file(path)
        if not raw:
            continue
        if "competition_id" not in raw and "gold_threshold" not in raw and "any_medal" not in raw:
            continue
        score = _finite_float(raw.get("score"))
        gold = bool(raw.get("gold_medal"))
        silver = bool(raw.get("silver_medal"))
        bronze = bool(raw.get("bronze_medal"))
        any_medal = bool(raw.get("any_medal")) or gold or silver or bronze
        above_median = bool(raw.get("above_median"))
        valid_sub = bool(raw.get("valid_submission"))
        if gold:
            medal = "gold"
        elif silver:
            medal = "silver"
        elif bronze:
            medal = "bronze"
        elif above_median:
            medal = "above_median"
        elif valid_sub:
            medal = "valid"
        else:
            medal = "none"
        return (
            {
                "source": src_kind,
                "competition_id": str(raw.get("competition_id") or "").strip() or None,
                "score": score,
                "gold_threshold": _finite_float(raw.get("gold_threshold")),
                "silver_threshold": _finite_float(raw.get("silver_threshold")),
                "bronze_threshold": _finite_float(raw.get("bronze_threshold")),
                "median_threshold": _finite_float(raw.get("median_threshold")),
                "gold_medal": gold,
                "silver_medal": silver,
                "bronze_medal": bronze,
                "any_medal": any_medal,
                "above_median": above_median,
                "valid_submission": valid_sub,
                "submission_exists": bool(raw.get("submission_exists")),
                "is_lower_better": raw.get("is_lower_better") if isinstance(raw.get("is_lower_better"), bool) else None,
                "human_rank_pct": _finite_float(raw.get("human_rank_pct")),
                "medal": medal,
                "created_at": raw.get("created_at"),
                "submission_path": raw.get("submission_path"),
                "grade_file": str(path),
            },
            str(path),
        )
    return None, None


class MleBenchCatalog:
    """Cached reader for official MLE-Bench task splits, thresholds, and local prepared data."""

    def __init__(
        self,
        source_dir: Optional[Path] = DEFAULT_MLEBENCH_SOURCE_DIR,
        data_dir: Optional[Path] = DEFAULT_MLEBENCH_DATA_DIR,
    ) -> None:
        self._source_dir = source_dir
        self._data_dir = data_dir
        self._lock = threading.Lock()
        self._loaded = False
        self._lite_slugs: List[str] = list(FALLBACK_LITE_SLUGS)
        self._split_by_slug: Dict[str, str] = {s: "lite" for s in FALLBACK_LITE_SLUGS}
        self._tasks_meta: Dict[str, Dict[str, Any]] = {}
        self._scores_by_slug: Dict[str, Tuple[List[float], bool]] = {}

    def _ensure_loaded(self) -> None:
        with self._lock:
            if self._loaded:
                return
            self._loaded = True
            src = self._source_dir
            if src is None or not src.is_dir():
                for slug in self._lite_slugs:
                    self._tasks_meta[slug] = {
                        "slug": slug,
                        "title": slug.replace("-", " ").title(),
                        "split": "lite",
                        "thresholds": None,
                    }
                return

            splits_dir = src / "experiments" / "splits"
            loaded_lite: List[str] = []
            split_map: Dict[str, str] = {}
            for split_name, fname in (("lite", "low.txt"), ("medium", "medium.txt"), ("high", "high.txt")):
                fp = splits_dir / fname
                if not fp.is_file():
                    continue
                try:
                    for raw_line in fp.read_text(encoding="utf-8", errors="replace").splitlines():
                        slug = raw_line.strip()
                        if not slug or slug.startswith("#"):
                            continue
                        split_map[slug] = split_name
                        if split_name == "lite":
                            loaded_lite.append(slug)
                except OSError:
                    pass
            if loaded_lite:
                self._lite_slugs = loaded_lite
            if split_map:
                self._split_by_slug = split_map

            comps_dir = src / "mlebench" / "competitions"
            for slug, split_name in self._split_by_slug.items():
                cdir = comps_dir / slug
                lb_csv = cdir / "leaderboard.csv"
                title = _read_yaml_title(cdir / "config.yaml", slug.replace("-", " ").title())
                scores = _read_leaderboard_scores(lb_csv)
                thresholds = compute_mlebench_thresholds_from_csv(lb_csv) if scores else None
                if scores and thresholds is not None:
                    self._scores_by_slug[slug] = (scores, bool(thresholds.get("is_lower_better")))
                self._tasks_meta[slug] = {
                    "slug": slug,
                    "title": title,
                    "split": split_name,
                    "thresholds": thresholds,
                }

    def all_known_slugs(self) -> Set[str]:
        self._ensure_loaded()
        return set(self._split_by_slug.keys())

    def lite_slugs(self) -> List[str]:
        self._ensure_loaded()
        return list(self._lite_slugs)

    def get_task_meta(self, slug: str) -> Optional[Dict[str, Any]]:
        self._ensure_loaded()
        return self._tasks_meta.get(slug)

    def compute_human_rank_pct(self, slug: str, score: Optional[float]) -> Optional[float]:
        self._ensure_loaded()
        entry = self._scores_by_slug.get(slug)
        if not entry:
            return None
        scores, lower = entry
        return compute_human_rank_pct(scores, score, lower)

    def prepared_slugs(self) -> Set[str]:
        out: Set[str] = set()
        if self._data_dir is None or not self._data_dir.is_dir():
            return out
        try:
            for entry in os.scandir(self._data_dir):
                if not entry.is_dir(follow_symlinks=False) or entry.name.startswith("."):
                    continue
                pub = os.path.join(entry.path, "prepared", "public")
                if os.path.isdir(pub):
                    out.add(entry.name)
        except OSError:
            pass
        return out


def is_mlebench_run(run: Dict[str, Any], known_slugs: Set[str]) -> bool:
    if run.get("is_mlebench"):
        return True
    batch = str(run.get("batch") or "").lower()
    if "mlebench" in batch:
        return True
    comp = str(run.get("competition") or "").strip().lower()
    return bool(comp and comp in known_slugs)


def _extract_seed(run: Dict[str, Any]) -> Optional[int]:
    if isinstance(run.get("seed"), int):
        return run["seed"]
    leaf = str(run.get("name") or "").split("/")[-1]
    m = _SEED_SUFFIX_RE.search(leaf)
    if m:
        try:
            return int(m.group(1))
        except ValueError:
            pass
    return None


def _classify_batch_arm(run: Dict[str, Any]) -> Tuple[str, str, str]:
    """Return `(batch_key, batch_label, arm_short)` for grouping & comparison."""
    batch = str(run.get("batch") or "mlebench")
    low = batch.lower()
    name_leaf = str(run.get("name") or "").split("/")[-1]
    cond = str(run.get("condition") or "").upper()
    u_en = bool(run.get("u_enabled"))
    d_model = str(run.get("director_model") or "").lower()
    tiers = run.get("executor_tiers") if isinstance(run.get("executor_tiers"), dict) else {}
    std_m = str(tiers.get("standard") or "").lower()
    frt_m = str(tiers.get("frontier") or "").lower()
    is_dual = bool(std_m and frt_m and std_m != frt_m)

    if "lite-ab-20261201" in low:
        return batch, "Obscura R10 · Astra 双档 (12-01)", "Astra 双档"
    if "lite-ds-20261201" in low:
        m_ver = str(run.get("m_version") or "").lower()
        is_r2 = bool(run.get("baseline_score") is not None or ("r2" in m_ver or "tree" in m_ver))
        return batch, "DeepSeek V4.1 Flash (12-01)", "DS R2 续跑" if is_r2 else "DS R1 冷启"
    if "lite6-20261117" in low:
        if name_leaf.startswith("archive-"):
            arm_key = f"{batch}::archive"
            return arm_key, "Lite6 (11-17) · Archive", "Archive"
        tag = "D+U" if (cond == "D" and u_en) or name_leaf.endswith("-D+U") else (cond or "D")
        arm_key = f"{batch}::{tag}"
        return arm_key, f"Lite6 (11-17) · {tag}", tag

    # Generic auto-classification for any future rsi-mlebench-* batches
    if is_dual:
        arm_short = "双档"
    elif "astra" in d_model:
        arm_short = "Astra"
    elif "deepseek" in d_model:
        arm_short = "DeepSeek"
    else:
        arm_short = cond or "run"
    return batch, f"{batch} ({arm_short})", arm_short


def _extract_round_tag(run: Dict[str, Any]) -> str:
    batch = str(run.get("batch") or "").lower()
    m_ver = str(run.get("m_version") or "").lower()
    if "lite-ds-20261201" in batch:
        if run.get("baseline_score") is not None or "tree" in m_ver or "r2" in m_ver:
            return "R2 续跑"
        return "R1 冷启"
    if "lite-ab-20261201" in batch:
        return "R1 冷启"
    if "lite6-20261117" in batch:
        leaf = str(run.get("name") or "").split("/")[-1]
        if leaf.startswith("phase1-"):
            return "Phase1"
        if leaf.startswith("phase2-"):
            return "Phase2"
        if leaf.startswith("archive-"):
            return "Archive"
    return ""


def _scan_held_trials(roots: Iterable[str], known_slugs: Set[str]) -> Dict[str, List[Dict[str, Any]]]:
    """Scan `rsi-mlebench-*/operator/HOLD_NEXT.json` for queued/held trials not yet started."""
    held_by_slug: Dict[str, List[Dict[str, Any]]] = {}
    seen_batch_dirs: Set[str] = set()
    for root in roots:
        if not root or not os.path.isdir(root):
            continue
        try:
            entries = list(os.scandir(root))
        except OSError:
            continue
        for entry in entries:
            if not entry.is_dir(follow_symlinks=False):
                continue
            if "mlebench" not in entry.name.lower():
                continue
            real_b = os.path.realpath(entry.path)
            if real_b in seen_batch_dirs:
                continue
            seen_batch_dirs.add(real_b)
            hold_path = Path(real_b) / "operator" / "HOLD_NEXT.json"
            data = _read_json_file(hold_path)
            if not data or not isinstance(data.get("held"), list):
                continue
            reason = str(data.get("reason") or "已挂起等待恢复")
            since = data.get("since")
            batch_name = entry.name
            for raw_item in data["held"]:
                item_name = str(raw_item or "").strip()
                if not item_name:
                    continue
                seed: Optional[int] = None
                slug = item_name
                m = _SEED_SUFFIX_RE.search(item_name)
                if m:
                    cand_slug = item_name[: m.start()]
                    if cand_slug in known_slugs or "-" in cand_slug:
                        slug = cand_slug
                        try:
                            seed = int(m.group(1))
                        except ValueError:
                            pass
                held_by_slug.setdefault(slug, []).append(
                    {
                        "batch": batch_name,
                        "trial": item_name,
                        "competition": slug,
                        "seed": seed,
                        "status": "held",
                        "reason": reason,
                        "since": since,
                    }
                )
    return held_by_slug


def _read_batch_handoff_snippet(roots: Iterable[str], batch_name: str) -> Optional[str]:
    for root in roots:
        hp = Path(root) / batch_name / "HANDOFF.md"
        if hp.is_file():
            try:
                lines = [ln.strip() for ln in hp.read_text(encoding="utf-8", errors="replace").splitlines()]
                paras = [ln for ln in lines if ln and not ln.startswith("#") and not ln.startswith("-")]
                if paras:
                    return paras[0][:220]
            except OSError:
                pass
    return None


def _medal_rank(medal: Optional[str]) -> int:
    return {"gold": 5, "silver": 4, "bronze": 3, "above_median": 2, "valid": 1, "none": 0}.get(
        str(medal or "").lower(), 0
    )


def _is_better_grade(a: Dict[str, Any], b: Optional[Dict[str, Any]]) -> bool:
    if b is None:
        return True
    ra, rb = _medal_rank(a.get("medal")), _medal_rank(b.get("medal"))
    if ra != rb:
        return ra > rb
    sa, sb = _finite_float(a.get("score")), _finite_float(b.get("score"))
    if sa is None:
        return False
    if sb is None:
        return True
    lower = a.get("is_lower_better")
    if lower is None:
        lower = b.get("is_lower_better")
    return (sa < sb) if lower else (sa > sb)


def _pct(num: int, den: int) -> Optional[float]:
    if den <= 0:
        return None
    return round((num * 100.0) / den, 1)


def build_mlebench_report(
    all_runs: List[Dict[str, Any]],
    catalog: MleBenchCatalog,
    roots: Iterable[str],
    now: float,
) -> Dict[str, Any]:
    """Aggregate official MLE-Bench Lite 22-task coverage, medals, batches, and live runs."""
    known_slugs = catalog.all_known_slugs()
    lite_slugs = catalog.lite_slugs()
    prepared_set = catalog.prepared_slugs()
    held_by_slug = _scan_held_trials(roots, known_slugs)

    mle_runs = [r for r in all_runs if is_mlebench_run(r, known_slugs)]

    batch_buckets: Dict[str, Dict[str, Any]] = {}
    runs_by_slug: Dict[str, List[Dict[str, Any]]] = {}
    active_out: List[Dict[str, Any]] = []

    tot_gpu_s = 0.0
    tot_tokens = 0
    tot_graded = 0
    tot_clean_graded = 0
    tot_crash_graded = 0
    tot_interrupted = 0
    tot_valid = 0
    tot_above_median = 0
    tot_any_medal = 0
    tot_clean_any_medal = 0
    tot_gold = 0
    tot_silver = 0
    tot_bronze = 0
    tot_hr_vals: List[float] = []

    for r in mle_runs:
        slug = str(r.get("competition") or "").strip()
        grade = r.get("official_grade") if isinstance(r.get("official_grade"), dict) else None
        if grade and grade.get("competition_id"):
            slug = str(grade["competition_id"])
        if not slug:
            continue

        batch_key, batch_label, arm_short = _classify_batch_arm(r)
        seed = _extract_seed(r)
        round_tag = _extract_round_tag(r)
        benchmark_scope = str(r.get("benchmark_scope") or "").strip().lower()
        if benchmark_scope not in ("independent", "continuation"):
            benchmark_scope = (
                "continuation"
                if (round_tag in ("R2 续跑", "Phase2", "Archive") or "r2" in arm_short.lower())
                else "independent"
            )
        if benchmark_scope == "continuation" and "::" not in batch_key:
            batch_key = f"{batch_key}::continuation"
            if "r2" not in batch_label.lower() and "续跑" not in batch_label:
                batch_label = f"{batch_label} · 续跑"

        eff_st = str(r.get("effective_status") or "").lower()
        is_active = eff_st in _ACTIVE_STATUSES
        is_crashed_terminal = eff_st in ("failed", "crashed", "stopped")
        grade_contaminated_by_crash = bool(grade is not None and is_crashed_terminal)
        is_interrupted = bool(r.get("interrupted") is not None or (grade is None and is_crashed_terminal))

        grade_out: Optional[Dict[str, Any]] = None
        if grade is not None:
            grade_out = dict(grade)
            hr = _finite_float(grade_out.get("human_rank_pct"))
            if hr is None:
                if not grade_out.get("valid_submission"):
                    hr = 0.0
                else:
                    hr = catalog.compute_human_rank_pct(slug, grade_out.get("score"))
            grade_out["human_rank_pct"] = hr
            grade_out["benchmark_scope"] = benchmark_scope
            grade_out["grade_contaminated_by_crash"] = grade_contaminated_by_crash

        gpu_s = float(r.get("gpu_charged_seconds") or 0.0)
        toks = int(r.get("input_tokens") or 0) + int(r.get("output_tokens") or 0)

        tot_gpu_s += gpu_s
        tot_tokens += toks

        tmeta = catalog.get_task_meta(slug) or {
            "slug": slug,
            "title": slug.replace("-", " ").title(),
            "split": "other",
            "thresholds": None,
        }
        thresholds = tmeta.get("thresholds")
        if thresholds is None and grade_out is not None and grade_out.get("gold_threshold") is not None:
            thresholds = {
                "gold_threshold": grade_out.get("gold_threshold"),
                "silver_threshold": grade_out.get("silver_threshold"),
                "bronze_threshold": grade_out.get("bronze_threshold"),
                "median_threshold": grade_out.get("median_threshold"),
                "is_lower_better": grade_out.get("is_lower_better"),
                "num_teams": None,
            }

        enriched = {
            "run_id": r.get("run_id"),
            "name": r.get("name"),
            "batch": r.get("batch"),
            "batch_key": batch_key,
            "batch_label": batch_label,
            "arm_short": arm_short,
            "round_tag": round_tag,
            "benchmark_scope": benchmark_scope,
            "grade_contaminated_by_crash": grade_contaminated_by_crash,
            "is_interrupted": is_interrupted,
            "seed": seed,
            "competition": slug,
            "title": tmeta.get("title") or slug,
            "effective_status": eff_st,
            "is_active": is_active,
            "director_model": r.get("director_model"),
            "executor_tiers": r.get("executor_tiers"),
            "p_version": r.get("p_version"),
            "m_version": r.get("m_version"),
            "condition": r.get("condition"),
            "u_enabled": bool(r.get("u_enabled")),
            "metric_name": r.get("metric_name"),
            "metric_mode": r.get("metric_mode"),
            "baseline_score": r.get("baseline_score"),
            "best_local_score": r.get("best_local_score"),
            "best_deliverable_score": r.get("best_deliverable_score"),
            "delta_vs_baseline": r.get("delta_vs_baseline"),
            "elapsed_seconds": r.get("elapsed_seconds"),
            "remaining_seconds": r.get("remaining_seconds"),
            "started_epoch": r.get("started_epoch"),
            "deadline_epoch": r.get("deadline_epoch"),
            "last_activity_epoch": r.get("last_activity_epoch"),
            "gpu_hours": round(gpu_s / 3600.0, 2),
            "total_tokens": toks,
            "gpu_binding": r.get("gpu_binding"),
            "task_counts": r.get("task_counts"),
            "candidates_count": r.get("candidates_count"),
            "anomalies": r.get("anomalies") or [],
            "official_grade": grade_out,
            "thresholds": thresholds,
        }
        runs_by_slug.setdefault(slug, []).append(enriched)
        if is_active:
            active_out.append(enriched)

        bb = batch_buckets.setdefault(
            batch_key,
            {
                "batch_key": batch_key,
                "batch": r.get("batch") or batch_key,
                "label": batch_label,
                "arm_short": arm_short,
                "scopes": set(),
                "runs": 0,
                "active_runs": 0,
                "held_runs": 0,
                "interrupted_runs": 0,
                "graded_runs": 0,
                "clean_graded_runs": 0,
                "crash_graded_runs": 0,
                "valid_runs": 0,
                "above_median_runs": 0,
                "any_medal_runs": 0,
                "clean_any_medal_runs": 0,
                "gold_runs": 0,
                "silver_runs": 0,
                "bronze_runs": 0,
                "hr_vals": [],
                "gpu_seconds": 0.0,
                "total_tokens": 0,
                "latest_epoch": 0.0,
                "models": set(),
                "p_versions": set(),
                "tasks": set(),
            },
        )
        bb["scopes"].add(benchmark_scope)
        bb["runs"] += 1
        if is_active:
            bb["active_runs"] += 1
        if is_interrupted:
            tot_interrupted += 1
            bb["interrupted_runs"] += 1
        bb["gpu_seconds"] += gpu_s
        bb["total_tokens"] += toks
        bb["tasks"].add(slug)
        if r.get("director_model"):
            bb["models"].add(str(r["director_model"]))
        if r.get("p_version"):
            bb["p_versions"].add(str(r["p_version"]))
        ts = float(r.get("last_activity_epoch") or r.get("started_epoch") or 0.0)
        if ts > bb["latest_epoch"]:
            bb["latest_epoch"] = ts

        if grade_out is not None:
            tot_graded += 1
            bb["graded_runs"] += 1
            if grade_contaminated_by_crash:
                tot_crash_graded += 1
                bb["crash_graded_runs"] += 1
            else:
                tot_clean_graded += 1
                bb["clean_graded_runs"] += 1
                if grade_out.get("human_rank_pct") is not None:
                    tot_hr_vals.append(float(grade_out["human_rank_pct"]))
                    bb["hr_vals"].append(float(grade_out["human_rank_pct"]))
            if grade_out.get("valid_submission"):
                tot_valid += 1
                bb["valid_runs"] += 1
            if grade_out.get("above_median"):
                tot_above_median += 1
                bb["above_median_runs"] += 1
            if grade_out.get("any_medal"):
                tot_any_medal += 1
                bb["any_medal_runs"] += 1
                if not grade_contaminated_by_crash:
                    tot_clean_any_medal += 1
                    bb["clean_any_medal_runs"] += 1
            if grade_out.get("gold_medal"):
                tot_gold += 1
                bb["gold_runs"] += 1
            elif grade_out.get("silver_medal"):
                tot_silver += 1
                bb["silver_runs"] += 1
            elif grade_out.get("bronze_medal"):
                tot_bronze += 1
                bb["bronze_runs"] += 1

    # Attach held counts into batch buckets
    total_held = 0
    for h_list in held_by_slug.values():
        for h in h_list:
            total_held += 1
            b_name = h["batch"]
            if b_name in batch_buckets:
                batch_buckets[b_name]["held_runs"] += 1

    batches_out: List[Dict[str, Any]] = []
    for bb in sorted(
        batch_buckets.values(),
        key=lambda x: (0 if x["active_runs"] > 0 else 1, -x["latest_epoch"], x["batch_key"]),
    ):
        g_cnt = bb["graded_runs"]
        clean_g_cnt = bb["clean_graded_runs"]
        scope_val = next(iter(bb["scopes"])) if len(bb["scopes"]) == 1 else "mixed"
        batches_out.append(
            {
                "batch_key": bb["batch_key"],
                "batch": bb["batch"],
                "label": bb["label"],
                "arm_short": bb["arm_short"],
                "benchmark_scope": scope_val,
                "runs": bb["runs"],
                "tasks_count": len(bb["tasks"]),
                "active_runs": bb["active_runs"],
                "held_runs": bb["held_runs"],
                "interrupted_runs": bb["interrupted_runs"],
                "graded_runs": g_cnt,
                "clean_graded_runs": clean_g_cnt,
                "crash_graded_runs": bb["crash_graded_runs"],
                "valid_runs": bb["valid_runs"],
                "valid_rate_pct": _pct(bb["valid_runs"], g_cnt),
                "above_median_runs": bb["above_median_runs"],
                "above_median_rate_pct": _pct(bb["above_median_runs"], g_cnt),
                "any_medal_runs": bb["any_medal_runs"],
                "any_medal_rate_pct": _pct(bb["any_medal_runs"], g_cnt),
                "clean_any_medal_runs": bb["clean_any_medal_runs"],
                "clean_any_medal_rate_pct": _pct(bb["clean_any_medal_runs"], clean_g_cnt),
                "mean_human_rank_pct": round(sum(bb["hr_vals"]) / len(bb["hr_vals"]), 2) if bb["hr_vals"] else None,
                "gold_runs": bb["gold_runs"],
                "silver_runs": bb["silver_runs"],
                "bronze_runs": bb["bronze_runs"],
                "gpu_hours": round(bb["gpu_seconds"] / 3600.0, 2),
                "total_tokens": bb["total_tokens"],
                "models": sorted(bb["models"])[:3],
                "p_versions": sorted(bb["p_versions"])[:2],
                "handoff_note": _read_batch_handoff_snippet(roots, bb["batch"]),
            }
        )

    # Assemble all 22 Lite tasks + any extra non-Lite tasks that have runs
    ordered_slugs: List[str] = list(lite_slugs)
    extra_slugs = sorted(s for s in set(runs_by_slug.keys()) | set(held_by_slug.keys()) if s not in set(ordered_slugs))
    ordered_slugs.extend(extra_slugs)

    tasks_out: List[Dict[str, Any]] = []
    attempted_lite = 0
    graded_lite = 0
    prepared_lite = 0
    clean_ind_graded_lite = 0
    clean_ind_any_medal_lite = 0
    tb_gold = tb_silver = tb_bronze = tb_any = tb_median = 0

    for slug in ordered_slugs:
        tmeta = catalog.get_task_meta(slug) or {
            "slug": slug,
            "title": slug.replace("-", " ").title(),
            "split": "other",
            "thresholds": None,
        }
        is_lite = tmeta.get("split") == "lite"
        is_prepared = slug in prepared_set
        if is_lite and is_prepared:
            prepared_lite += 1

        t_runs = runs_by_slug.get(slug, [])
        t_held = held_by_slug.get(slug, [])

        # Sort runs: active first, clean non-crash graded over crashed, highest medal/score, latest
        def _run_sort_key(item: Dict[str, Any]) -> Tuple[Any, ...]:
            og = item.get("official_grade")
            mr = _medal_rank(og.get("medal")) if og else -1
            crashed = 1 if item.get("grade_contaminated_by_crash") else 0
            ts = float(item.get("last_activity_epoch") or item.get("started_epoch") or 0.0)
            return (0 if item.get("is_active") else 1, crashed, -mr, -ts, str(item.get("run_id") or ""))

        t_runs.sort(key=_run_sort_key)

        best_grade: Optional[Dict[str, Any]] = None
        best_grade_run: Optional[Dict[str, Any]] = None
        best_clean_grade: Optional[Dict[str, Any]] = None
        best_clean_grade_run: Optional[Dict[str, Any]] = None
        best_ind_grade: Optional[Dict[str, Any]] = None
        best_ind_run: Optional[Dict[str, Any]] = None
        for tr in t_runs:
            og = tr.get("official_grade")
            if og is None:
                continue
            if _is_better_grade(og, best_grade):
                best_grade = og
                best_grade_run = tr
            if not tr.get("grade_contaminated_by_crash"):
                if _is_better_grade(og, best_clean_grade):
                    best_clean_grade = og
                    best_clean_grade_run = tr
                if tr.get("benchmark_scope") == "independent" and _is_better_grade(og, best_ind_grade):
                    best_ind_grade = og
                    best_ind_run = tr
        if best_clean_grade is not None:
            best_grade = best_clean_grade
            best_grade_run = best_clean_grade_run

        thresholds = tmeta.get("thresholds")
        if thresholds is None and best_grade is not None and best_grade.get("gold_threshold") is not None:
            thresholds = {
                "gold_threshold": best_grade.get("gold_threshold"),
                "silver_threshold": best_grade.get("silver_threshold"),
                "bronze_threshold": best_grade.get("bronze_threshold"),
                "median_threshold": best_grade.get("median_threshold"),
                "is_lower_better": best_grade.get("is_lower_better"),
                "num_teams": None,
            }

        active_cnt = sum(1 for tr in t_runs if tr.get("is_active"))
        latest_dev_run = next(
            (tr for tr in t_runs if tr.get("is_active") and tr.get("best_local_score") is not None),
            next((tr for tr in t_runs if tr.get("best_local_score") is not None), None),
        )

        if is_lite and t_runs:
            attempted_lite += 1
        if is_lite and best_grade is not None:
            graded_lite += 1
            if best_grade.get("gold_medal"):
                tb_gold += 1
                tb_any += 1
            elif best_grade.get("silver_medal"):
                tb_silver += 1
                tb_any += 1
            elif best_grade.get("bronze_medal"):
                tb_bronze += 1
                tb_any += 1
            if best_grade.get("above_median"):
                tb_median += 1
        if is_lite and best_ind_grade is not None:
            clean_ind_graded_lite += 1
            if best_ind_grade.get("any_medal"):
                clean_ind_any_medal_lite += 1

        if active_cnt > 0:
            state = "running"
        elif best_grade is not None:
            state = "graded"
        elif t_runs:
            state = "attempted"
        elif t_held:
            state = "held"
        elif is_prepared:
            state = "prepared"
        else:
            state = "unprepared"

        tasks_out.append(
            {
                "slug": slug,
                "title": tmeta.get("title") or slug,
                "split": tmeta.get("split") or "other",
                "prepared": is_prepared,
                "state": state,
                "thresholds": thresholds,
                "runs_count": len(t_runs),
                "active_count": active_cnt,
                "held_count": len(t_held),
                "best_grade": (
                    {
                        **best_grade,
                        "run_id": best_grade_run.get("run_id") if best_grade_run else None,
                        "batch_key": best_grade_run.get("batch_key") if best_grade_run else None,
                        "arm_short": best_grade_run.get("arm_short") if best_grade_run else None,
                        "seed": best_grade_run.get("seed") if best_grade_run else None,
                    }
                    if best_grade is not None
                    else None
                ),
                "best_grade_independent": (
                    {
                        **best_ind_grade,
                        "run_id": best_ind_run.get("run_id") if best_ind_run else None,
                        "batch_key": best_ind_run.get("batch_key") if best_ind_run else None,
                        "arm_short": best_ind_run.get("arm_short") if best_ind_run else None,
                        "seed": best_ind_run.get("seed") if best_ind_run else None,
                    }
                    if best_ind_grade is not None
                    else None
                ),
                "latest_dev": (
                    {
                        "score": latest_dev_run.get("best_local_score"),
                        "metric_name": latest_dev_run.get("metric_name"),
                        "metric_mode": latest_dev_run.get("metric_mode"),
                        "run_id": latest_dev_run.get("run_id"),
                        "arm_short": latest_dev_run.get("arm_short"),
                        "seed": latest_dev_run.get("seed"),
                        "is_active": latest_dev_run.get("is_active"),
                    }
                    if latest_dev_run is not None
                    else None
                ),
                "runs": t_runs,
                "held_items": t_held,
            }
        )

    # Sort tasks: active first -> graded (by medal desc) -> attempted/held -> prepared -> unprepared
    _state_pri = {"running": 0, "graded": 1, "attempted": 2, "held": 3, "prepared": 4, "unprepared": 5}
    tasks_out.sort(
        key=lambda t: (
            0 if t["split"] == "lite" else 1,
            _state_pri.get(t["state"], 9),
            -_medal_rank((t.get("best_grade") or {}).get("medal")),
            -t["active_count"],
            t["slug"],
        )
    )

    active_out.sort(key=lambda r: (r.get("remaining_seconds") if isinstance(r.get("remaining_seconds"), (int, float)) else 1e9, r.get("competition") or ""))

    return {
        "generated_at": now,
        "totals": {
            "lite_total": len(lite_slugs),
            "prepared_lite": prepared_lite,
            "attempted_lite": attempted_lite,
            "graded_lite": graded_lite,
            "total_runs": len(mle_runs),
            "active_runs": len(active_out),
            "held_runs": total_held,
            "graded_runs": tot_graded,
            "clean_graded_runs": tot_clean_graded,
            "crash_graded_runs": tot_crash_graded,
            "interrupted_runs": tot_interrupted,
            "valid_runs": tot_valid,
            "valid_rate_pct": _pct(tot_valid, tot_graded),
            "above_median_runs": tot_above_median,
            "above_median_rate_pct": _pct(tot_above_median, tot_graded),
            "any_medal_runs": tot_any_medal,
            "any_medal_rate_pct": _pct(tot_any_medal, tot_graded),
            "clean_any_medal_runs": tot_clean_any_medal,
            "clean_any_medal_rate_pct": _pct(tot_clean_any_medal, tot_clean_graded),
            "clean_independent_graded_lite": clean_ind_graded_lite,
            "clean_independent_any_medal_lite": clean_ind_any_medal_lite,
            "clean_independent_any_medal_pct": _pct(clean_ind_any_medal_lite, clean_ind_graded_lite),
            "mean_human_rank_pct": round(sum(tot_hr_vals) / len(tot_hr_vals), 2) if tot_hr_vals else None,
            "gold_runs": tot_gold,
            "silver_runs": tot_silver,
            "bronze_runs": tot_bronze,
            "task_best_gold": tb_gold,
            "task_best_silver": tb_silver,
            "task_best_bronze": tb_bronze,
            "task_best_any_medal": tb_any,
            "task_best_any_medal_pct": _pct(tb_any, graded_lite),
            "task_best_above_median": tb_median,
            "task_best_above_median_pct": _pct(tb_median, graded_lite),
            "total_gpu_hours": round(tot_gpu_s / 3600.0, 2),
            "total_tokens": tot_tokens,
        },
        "batches": batches_out,
        "active_runs": active_out,
        "tasks": tasks_out,
    }
