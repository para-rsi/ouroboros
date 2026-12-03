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

from board.bench_ledger import (
    PURITY_ORDER,
    build_ledger_match_indexes,
    extract_disk_run_seed,
    format_model_label,
    infer_disk_run_arm,
    match_disk_run_to_ledger,
)

PRIMARY_MLEBENCH_SOURCE_DIR = Path("/mnt/disk1/zengzhitao/rsi-research/vendor/mle-bench")
FALLBACK_MLEBENCH_SOURCE_DIR = Path("/mnt/disk1/zengzhitao/rsi-lab/benchmarks/sources/mle-bench")
DEFAULT_MLEBENCH_SOURCE_DIR = (
    PRIMARY_MLEBENCH_SOURCE_DIR if PRIMARY_MLEBENCH_SOURCE_DIR.is_dir() else FALLBACK_MLEBENCH_SOURCE_DIR
)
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
        (exp_path / "OFFICIAL_GRADE_EARLY_STOP.json", "early_stop"),
        (run_path / "OFFICIAL_GRADE_EARLY_STOP.json", "early_stop"),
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
            if src == PRIMARY_MLEBENCH_SOURCE_DIR and not src.is_dir() and FALLBACK_MLEBENCH_SOURCE_DIR.is_dir():
                src = FALLBACK_MLEBENCH_SOURCE_DIR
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
    if "mlebench" in batch or "mle-bench" in batch:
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

    if "codex-sol-ab" in low:
        arm = infer_disk_run_arm(run) or (cond or "run")
        return f"{batch}::{arm}", f"Codex Sol A/B (12-01) · {arm}", arm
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

    # Generic auto-classification for any future rsi-mlebench-* / rsi-research batches
    inferred_arm = infer_disk_run_arm(run)
    if inferred_arm and inferred_arm.upper() not in {"D", "S"}:
        return f"{batch}::{inferred_arm}", f"{batch} · {inferred_arm}", inferred_arm
    if is_dual:
        arm_short = "双档"
    elif "astra" in d_model:
        arm_short = "Astra"
    elif "deepseek" in d_model:
        arm_short = "DeepSeek"
    else:
        arm_short = cond or "run"
    return batch, f"{batch} ({arm_short})", arm_short


def _classify_ledger_batch_arm(rec: Dict[str, Any]) -> Tuple[str, str, str, str]:
    """Return `(batch_key, batch_label, arm_short, benchmark_scope)` for a ledger MLE-bench row."""
    cid = str(rec.get("campaign_id") or "mlebench").strip()
    low = cid.lower()
    arm = str(rec.get("arm") or "").strip()
    arm_low = arm.lower()
    rnd = rec.get("round")

    if "codex-sol-ab" in low:
        tag = arm or "run"
        return f"{cid}::{tag}", f"Codex Sol A/B (12-01) · {tag}", tag, "independent"

    if "lite-ab-20261201" in low:
        return cid, "Obscura R10 · Astra 双档 (12-01)", "Astra 双档", "independent"

    if "lite-ds-20261201" in low:
        if rnd == 2 or str(rnd) == "2":
            return f"{cid}::continuation", "DeepSeek V4.1 Flash (12-01) · 续跑", "DS R2 续跑", "continuation"
        return cid, "DeepSeek V4.1 Flash (12-01)", "DS R1 冷启", "independent"

    if "lite6-20261117" in low:
        if "archived" in arm_low or arm_low == "archive":
            return f"{cid}::archive", "Lite6 (11-17) · Archive", "Archive", "continuation"
        tag = arm or "D"
        scope = "continuation" if tag == "D+U" else "independent"
        return f"{cid}::{tag}", f"Lite6 (11-17) · {tag}", tag, scope

    if "skill-ab-mle-20261001" in low:
        tag = arm or "run"
        return f"{cid}::{tag}", f"Skill A/B MLE (10-01) · {tag}", tag, "independent"

    scope = "continuation" if (rnd is not None and str(rnd).isdigit() and int(str(rnd)) >= 2) else "independent"
    if arm:
        return f"{cid}::{arm}", f"{cid} · {arm}", arm, scope
    return cid, cid, "run", scope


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
    """Scan `rsi-mlebench-*/operator/HOLD_NEXT.json` (and under `rsi-research/`) for queued/held trials."""
    held_by_slug: Dict[str, List[Dict[str, Any]]] = {}
    seen_batch_dirs: Set[str] = set()
    scan_dirs: List[str] = []
    for root in roots:
        if not root or not os.path.isdir(root):
            continue
        scan_dirs.append(root)
        rr = os.path.join(root, "rsi-research")
        if os.path.isdir(rr):
            scan_dirs.append(rr)

    for base_dir in scan_dirs:
        try:
            entries = list(os.scandir(base_dir))
        except OSError:
            continue
        for entry in entries:
            if not entry.is_dir(follow_symlinks=False):
                continue
            low_name = entry.name.lower()
            if "mlebench" not in low_name and "mle-bench" not in low_name:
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
        for hp in (
            Path(root) / batch_name / "HANDOFF.md",
            Path(root) / "rsi-research" / batch_name / "HANDOFF.md",
        ):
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


def _is_ledger_mle_non_trial(rec: Dict[str, Any], known_slugs: Set[str]) -> bool:
    """Return True for smoke tests / preflight config rejections that are not actual MLE-Bench runs."""
    st = str(rec.get("controller_status") or "").strip().lower()
    arm = str(rec.get("arm") or "").strip().lower()
    task = str(rec.get("task") or "").strip().lower()
    if st.startswith("preflight_rejected"):
        return True
    if "startup-rejected" in arm or "startup-budget-rejected" in arm:
        return True
    if task not in known_slugs and ("smoke" in task or arm == "smoke"):
        return True
    return False


def _date_to_epoch(date_str: Optional[str]) -> float:
    from datetime import datetime, timezone

    s = str(date_str or "").strip()
    if not s:
        return 0.0
    try:
        return datetime.strptime(s[:10], "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp()
    except ValueError:
        return 0.0


def _build_ledger_enriched_run(
    rec: Dict[str, Any],
    disk_run: Optional[Dict[str, Any]],
    catalog: MleBenchCatalog,
) -> Optional[Dict[str, Any]]:
    slug = str(rec.get("task") or "").strip()
    if not slug:
        return None
    batch_key, batch_label, arm_short, benchmark_scope = _classify_ledger_batch_arm(rec)
    cid = str(rec.get("campaign_id") or "mlebench").strip()
    seed = rec.get("seed") if isinstance(rec.get("seed"), int) else None
    rnd = rec.get("round")
    if "lite-ds-20261201" in cid.lower():
        round_tag = "R2 续跑" if benchmark_scope == "continuation" else "R1 冷启"
    elif "lite6-20261117" in cid.lower():
        if arm_short == "Archive":
            round_tag = "Archive"
        elif arm_short == "D+U":
            round_tag = "Phase2"
        else:
            round_tag = ""
    elif rnd is not None:
        round_tag = f"R{rnd}"
    else:
        round_tag = ""

    purity = str(rec.get("causal_purity") or "EXPLORATORY").upper()
    ctrl_st = str(rec.get("controller_status") or "completed").strip()
    eff_st = ctrl_st.lower()
    if eff_st.startswith("failed"):
        eff_st = "failed"
    elif eff_st.startswith("completed"):
        eff_st = "completed"
    elif eff_st.startswith("stopped"):
        eff_st = "stopped"

    tmeta = catalog.get_task_meta(slug) or {
        "slug": slug,
        "title": slug.replace("-", " ").title(),
        "split": "other",
        "thresholds": None,
    }
    thresholds = tmeta.get("thresholds")
    disk_grade = (
        disk_run.get("official_grade")
        if (isinstance(disk_run, dict) and isinstance(disk_run.get("official_grade"), dict))
        else None
    )
    if thresholds is None and disk_grade is not None and disk_grade.get("gold_threshold") is not None:
        thresholds = {
            "gold_threshold": disk_grade.get("gold_threshold"),
            "silver_threshold": disk_grade.get("silver_threshold"),
            "bronze_threshold": disk_grade.get("bronze_threshold"),
            "median_threshold": disk_grade.get("median_threshold"),
            "is_lower_better": disk_grade.get("is_lower_better"),
            "num_teams": None,
        }

    official_test = _finite_float(rec.get("official_test"))
    local_dev = _finite_float(rec.get("local_dev"))
    dev_to_test_gap = _finite_float(rec.get("dev_to_test_gap"))
    if dev_to_test_gap is None and official_test is not None and local_dev is not None:
        dev_to_test_gap = round(official_test - local_dev, 6)

    medal_raw = rec.get("medal")
    valid_raw = rec.get("valid")
    rank_val = rec.get("rank") if isinstance(rec.get("rank"), int) else None
    teams_val = rec.get("teams") if isinstance(rec.get("teams"), int) else None

    grade_out: Optional[Dict[str, Any]] = None
    if official_test is not None or medal_raw is not None:
        valid_sub = bool(valid_raw) if isinstance(valid_raw, bool) else True
        m_low = str(medal_raw or "").strip().lower()
        gold = m_low == "gold"
        silver = m_low == "silver"
        bronze = m_low == "bronze"
        any_medal = gold or silver or bronze
        is_official_medal_eval = medal_raw is not None

        above_median = False
        if any_medal:
            above_median = True
        elif (
            disk_grade is not None
            and isinstance(disk_grade.get("above_median"), bool)
            and official_test is not None
            and _finite_float(disk_grade.get("score")) is not None
            and abs(float(disk_grade["score"]) - official_test) <= 1e-6
        ):
            above_median = bool(disk_grade["above_median"])
        elif (
            is_official_medal_eval
            and valid_sub
            and official_test is not None
            and thresholds is not None
            and _finite_float(thresholds.get("median_threshold")) is not None
        ):
            med = float(thresholds["median_threshold"])
            lower = bool(thresholds.get("is_lower_better"))
            above_median = (official_test <= med) if lower else (official_test >= med)

        if gold:
            medal_disp = "gold"
        elif silver:
            medal_disp = "silver"
        elif bronze:
            medal_disp = "bronze"
        elif above_median:
            medal_disp = "above_median"
        elif valid_sub:
            medal_disp = "valid"
        else:
            medal_disp = "none"

        hr: Optional[float] = None
        if not valid_sub:
            hr = 0.0
        elif is_official_medal_eval and official_test is not None:
            hr = catalog.compute_human_rank_pct(slug, official_test)
            if hr is None and rank_val is not None and teams_val and teams_val > 0:
                hr = round(((teams_val - rank_val + 1) * 100.0) / teams_val, 2)
        elif rank_val is not None and teams_val and teams_val > 0:
            hr = round(((teams_val - rank_val + 1) * 100.0) / teams_val, 2)

        grade_contaminated = bool(purity == "INFRA_FAIL")
        is_lower = (
            bool(thresholds["is_lower_better"])
            if (thresholds is not None and thresholds.get("is_lower_better") is not None)
            else (rec.get("direction") == "min" if rec.get("direction") in {"min", "max"} else None)
        )
        grade_out = {
            "source": "ledger" if is_official_medal_eval else "ledger_local",
            "competition_id": slug,
            "score": official_test,
            "gold_threshold": thresholds.get("gold_threshold") if thresholds else None,
            "silver_threshold": thresholds.get("silver_threshold") if thresholds else None,
            "bronze_threshold": thresholds.get("bronze_threshold") if thresholds else None,
            "median_threshold": thresholds.get("median_threshold") if thresholds else None,
            "gold_medal": gold,
            "silver_medal": silver,
            "bronze_medal": bronze,
            "any_medal": any_medal,
            "above_median": above_median,
            "valid_submission": valid_sub,
            "submission_exists": valid_sub,
            "is_lower_better": is_lower,
            "human_rank_pct": hr,
            "medal": medal_disp,
            "rank": rank_val,
            "teams": teams_val,
            "benchmark_scope": benchmark_scope,
            "grade_contaminated_by_crash": grade_contaminated,
            "grade_file": rec.get("source_path"),
        }

    grade_contaminated_by_crash = bool(grade_out is not None and purity == "INFRA_FAIL")
    is_interrupted = bool(grade_out is None and (eff_st in ("failed", "crashed", "stopped") or purity == "INFRA_FAIL"))

    gpu_hours = _finite_float(rec.get("gpu_hours"))
    if gpu_hours is None and disk_run is not None:
        gpu_hours = round(float(disk_run.get("gpu_charged_seconds") or 0.0) / 3600.0, 2)
    gpu_hours_val = round(gpu_hours, 2) if gpu_hours is not None else 0.0

    toks = int(rec.get("total_tokens") or 0)
    if toks == 0 and disk_run is not None:
        toks = int(disk_run.get("input_tokens") or 0) + int(disk_run.get("output_tokens") or 0)

    wall_hours = _finite_float(rec.get("wall_hours"))
    elapsed_seconds = (
        round(wall_hours * 3600.0, 1)
        if wall_hours is not None
        else (disk_run.get("elapsed_seconds") if disk_run is not None else None)
    )
    date_epoch = _date_to_epoch(rec.get("date"))
    last_activity_epoch = (
        disk_run.get("last_activity_epoch")
        if (disk_run is not None and disk_run.get("last_activity_epoch"))
        else date_epoch
    )
    started_epoch = (
        disk_run.get("started_epoch")
        if (disk_run is not None and disk_run.get("started_epoch"))
        else date_epoch
    )

    model_label = rec.get("model_label") or format_model_label(rec.get("model"))
    if not model_label and disk_run is not None:
        model_label = disk_run.get("director_model")

    name_label = (
        disk_run.get("name")
        if (disk_run is not None and disk_run.get("name"))
        else f"{slug}-{rec.get('arm') or 'run'}{f'-{seed}' if seed is not None else ''}"
    )

    return {
        "run_id": disk_run.get("run_id") if disk_run is not None else None,
        "record_id": rec.get("record_id"),
        "source": "ledger",
        "causal_purity": purity,
        "code_sha": rec.get("code_sha"),
        "arm": rec.get("arm"),
        "round": rnd,
        "date": rec.get("date"),
        "rank": rank_val,
        "teams": teams_val,
        "local_dev": local_dev,
        "official_test": official_test,
        "dev_to_test_gap": dev_to_test_gap,
        "notes": rec.get("notes"),
        "source_path": rec.get("source_path"),
        "controller_status": ctrl_st,
        "name": name_label,
        "batch": cid,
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
        "is_active": False,
        "director_model": model_label,
        "executor_tiers": disk_run.get("executor_tiers") if disk_run is not None else None,
        "p_version": disk_run.get("p_version") if disk_run is not None else None,
        "m_version": disk_run.get("m_version") if disk_run is not None else None,
        "condition": disk_run.get("condition") if disk_run is not None else rec.get("arm"),
        "u_enabled": bool(disk_run.get("u_enabled")) if disk_run is not None else ("+u" in str(rec.get("arm") or "").lower()),
        "metric_name": rec.get("metric") or (disk_run.get("metric_name") if disk_run is not None else None),
        "metric_mode": rec.get("direction") or (disk_run.get("metric_mode") if disk_run is not None else None),
        "baseline_score": disk_run.get("baseline_score") if disk_run is not None else None,
        "best_local_score": local_dev if local_dev is not None else (disk_run.get("best_local_score") if disk_run is not None else None),
        "best_deliverable_score": disk_run.get("best_deliverable_score") if disk_run is not None else None,
        "delta_vs_baseline": disk_run.get("delta_vs_baseline") if disk_run is not None else None,
        "elapsed_seconds": elapsed_seconds,
        "remaining_seconds": None,
        "started_epoch": started_epoch,
        "deadline_epoch": None,
        "last_activity_epoch": last_activity_epoch,
        "gpu_hours": gpu_hours_val,
        "total_tokens": toks,
        "gpu_binding": disk_run.get("gpu_binding") if disk_run is not None else None,
        "task_counts": disk_run.get("task_counts") if disk_run is not None else None,
        "candidates_count": disk_run.get("candidates_count") if disk_run is not None else None,
        "anomalies": [],
        "official_grade": grade_out,
        "thresholds": thresholds,
    }


def build_mlebench_report(
    all_runs: List[Dict[str, Any]],
    catalog: MleBenchCatalog,
    roots: Iterable[str],
    now: float,
    ledger_records: Optional[List[Dict[str, Any]]] = None,
    ledger_meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Aggregate official MLE-Bench Lite 22-task coverage, medals, batches, and live runs.

    When `ledger_records` is provided, `ledger.jsonl` (`benchmark == "MLE-bench"`) is the primary
    source of truth for finalized/early-stop/failed/held runs, and active or unlogged disk runs
    are overlaid live without double counting.
    """
    known_slugs = catalog.all_known_slugs()
    lite_slugs = catalog.lite_slugs()
    prepared_set = catalog.prepared_slugs()
    held_by_slug = _scan_held_trials(roots, known_slugs)

    mle_disk_runs = [r for r in all_runs if is_mlebench_run(r, known_slugs)]

    # Partition MLE-bench ledger records (if any) into trials, held, and excluded non-trials
    mle_ledger_all = [
        r
        for r in (ledger_records or [])
        if str(r.get("benchmark") or "").strip().lower() == "mle-bench"
    ]
    trial_ledger: List[Dict[str, Any]] = []
    held_ledger: List[Dict[str, Any]] = []
    excluded_non_trial_count = 0
    for rec in mle_ledger_all:
        ctrl_low = str(rec.get("controller_status") or "").strip().lower()
        if ctrl_low == "held_unlaunched":
            held_ledger.append(rec)
        elif _is_ledger_mle_non_trial(rec, known_slugs):
            excluded_non_trial_count += 1
        else:
            trial_ledger.append(rec)

    # Match disk runs against trial_ledger for linking & deduplication
    trial_indexes = build_ledger_match_indexes(trial_ledger)
    matched_disk_by_trial_idx: Dict[int, Dict[str, Any]] = {}
    suppressed_trial_indices: Set[int] = set()
    active_keys: Set[Tuple[str, str, Optional[int]]] = set()
    overlay_disk_runs: List[Dict[str, Any]] = []

    for r in mle_disk_runs:
        eff_st = str(r.get("effective_status") or "").lower()
        is_live_running = eff_st in {"running", "closeout"}
        slug_hint = str(
            ((r.get("official_grade") or {}).get("competition_id") if isinstance(r.get("official_grade"), dict) else None)
            or r.get("competition")
            or ""
        ).strip()
        seed_hint = extract_disk_run_seed(r)
        matched_idx = match_disk_run_to_ledger(r, trial_indexes) if trial_ledger else None

        if is_live_running:
            overlay_disk_runs.append(r)
            active_keys.add((str(r.get("batch") or "").strip().lower(), slug_hint.lower(), seed_hint))
            if matched_idx is not None:
                suppressed_trial_indices.add(matched_idx)
        elif matched_idx is not None:
            matched_disk_by_trial_idx.setdefault(matched_idx, r)
        else:
            overlay_disk_runs.append(r)

    # Merge ledger held_unlaunched rows into held_by_slug (dedup against HOLD_NEXT.json & active live runs)
    seen_held_keys: Set[Tuple[str, str, Optional[int]]] = set()
    for slug, items in list(held_by_slug.items()):
        deduped_items: List[Dict[str, Any]] = []
        for h in items:
            hk = (str(h.get("batch") or "").strip().lower(), slug.lower(), h.get("seed"))
            if hk in active_keys or hk in seen_held_keys:
                continue
            seen_held_keys.add(hk)
            deduped_items.append(h)
        held_by_slug[slug] = deduped_items

    for rec in held_ledger:
        slug = str(rec.get("task") or "").strip()
        if not slug:
            continue
        cid = str(rec.get("campaign_id") or "").strip()
        seed = rec.get("seed") if isinstance(rec.get("seed"), int) else None
        hk = (cid.lower(), slug.lower(), seed)
        if hk in active_keys or hk in seen_held_keys:
            continue
        seen_held_keys.add(hk)
        held_by_slug.setdefault(slug, []).append(
            {
                "batch": cid,
                "trial": f"{slug}-{seed}" if seed is not None else slug,
                "competition": slug,
                "seed": seed,
                "status": "held",
                "reason": rec.get("notes") or "已挂起等待恢复 (ledger)",
                "since": rec.get("date"),
                "source": "ledger",
            }
        )

    enriched_runs: List[Dict[str, Any]] = []

    # 1) Primary source of truth: finalized/early-stop/failed trial records from ledger.jsonl
    for idx, rec in enumerate(trial_ledger):
        if idx in suppressed_trial_indices:
            continue
        enr = _build_ledger_enriched_run(rec, matched_disk_by_trial_idx.get(idx), catalog)
        if enr is not None:
            enriched_runs.append(enr)

    # 2) Live overlay: active runs or newly completed/unlogged disk runs
    live_overlay_count = 0
    for r in overlay_disk_runs:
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
        grade_is_early_stop = bool(grade is not None and str(grade.get("source") or "") == "early_stop")
        grade_contaminated_by_crash = bool(grade is not None and is_crashed_terminal and not grade_is_early_stop)
        is_interrupted = bool(r.get("interrupted") is not None or (grade is None and is_crashed_terminal))

        if eff_st in {"running", "closeout"}:
            purity = "LIVE"
        elif grade_is_early_stop:
            purity = "EARLY_STOP"
        elif is_crashed_terminal:
            purity = "INFRA_FAIL"
        else:
            purity = "EXPLORATORY"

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

        local_dev = _finite_float(r.get("best_local_score"))
        official_test = _finite_float(grade_out.get("score")) if grade_out else None
        dev_to_test_gap = (
            round(official_test - local_dev, 6)
            if (official_test is not None and local_dev is not None)
            else None
        )

        live_overlay_count += 1
        enriched_runs.append(
            {
                "run_id": r.get("run_id"),
                "record_id": f"live:{r.get('run_id')}",
                "source": "live_overlay",
                "causal_purity": purity,
                "code_sha": None,
                "arm": infer_disk_run_arm(r) or arm_short,
                "round": None,
                "date": None,
                "rank": None,
                "teams": None,
                "local_dev": local_dev,
                "official_test": official_test,
                "dev_to_test_gap": dev_to_test_gap,
                "notes": None,
                "source_path": r.get("exp_dir"),
                "controller_status": eff_st,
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
        )

    batch_buckets: Dict[str, Dict[str, Any]] = {}
    runs_by_slug: Dict[str, List[Dict[str, Any]]] = {}
    active_out: List[Dict[str, Any]] = []

    tot_gpu_hours = 0.0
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

    for enriched in enriched_runs:
        slug = enriched["competition"]
        batch_key = enriched["batch_key"]
        batch_label = enriched["batch_label"]
        arm_short = enriched["arm_short"]
        benchmark_scope = enriched["benchmark_scope"]
        is_active = bool(enriched["is_active"])
        is_interrupted = bool(enriched["is_interrupted"])
        grade_contaminated_by_crash = bool(enriched["grade_contaminated_by_crash"])
        grade_out = enriched.get("official_grade")
        gpu_h = float(enriched.get("gpu_hours") or 0.0)
        toks = int(enriched.get("total_tokens") or 0)

        tot_gpu_hours += gpu_h
        tot_tokens += toks

        runs_by_slug.setdefault(slug, []).append(enriched)
        if is_active:
            active_out.append(enriched)

        bb = batch_buckets.setdefault(
            batch_key,
            {
                "batch_key": batch_key,
                "batch": enriched.get("batch") or batch_key,
                "label": batch_label,
                "arm_short": arm_short,
                "scopes": set(),
                "sources": set(),
                "purity_counts": {},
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
                "gpu_hours": 0.0,
                "total_tokens": 0,
                "latest_epoch": 0.0,
                "models": set(),
                "p_versions": set(),
                "tasks": set(),
            },
        )
        bb["scopes"].add(benchmark_scope)
        bb["sources"].add(str(enriched.get("source") or "live_overlay"))
        p_tag = str(enriched.get("causal_purity") or "EXPLORATORY")
        bb["purity_counts"][p_tag] = bb["purity_counts"].get(p_tag, 0) + 1
        bb["runs"] += 1
        if is_active:
            bb["active_runs"] += 1
        if is_interrupted:
            tot_interrupted += 1
            bb["interrupted_runs"] += 1
        bb["gpu_hours"] += gpu_h
        bb["total_tokens"] += toks
        bb["tasks"].add(slug)
        if enriched.get("director_model"):
            bb["models"].add(str(enriched["director_model"]))
        if enriched.get("p_version"):
            bb["p_versions"].add(str(enriched["p_version"]))
        ts = float(enriched.get("last_activity_epoch") or enriched.get("started_epoch") or 0.0)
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

    purity_order_map = {p: i for i, p in enumerate(PURITY_ORDER)}
    batches_out: List[Dict[str, Any]] = []
    for bb in sorted(
        batch_buckets.values(),
        key=lambda x: (0 if x["active_runs"] > 0 else 1, -x["latest_epoch"], x["batch_key"]),
    ):
        g_cnt = bb["graded_runs"]
        clean_g_cnt = bb["clean_graded_runs"]
        scope_val = next(iter(bb["scopes"])) if len(bb["scopes"]) == 1 else "mixed"
        purities_sorted = sorted(
            bb["purity_counts"].keys(),
            key=lambda p: (purity_order_map.get(p, 99), p),
        )
        batches_out.append(
            {
                "batch_key": bb["batch_key"],
                "batch": bb["batch"],
                "label": bb["label"],
                "arm_short": bb["arm_short"],
                "benchmark_scope": scope_val,
                "sources": sorted(bb["sources"]),
                "purities": purities_sorted,
                "purity_counts": bb["purity_counts"],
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
                "gpu_hours": round(bb["gpu_hours"], 2),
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

    meta = ledger_meta or {}
    ledger_summary = {
        "path": meta.get("path"),
        "exists": bool(meta.get("exists")),
        "mtime": meta.get("mtime"),
        "total_records": int(meta.get("total_records") or len(ledger_records or [])),
        "total_campaigns": int(meta.get("total_campaigns") or 0),
        "mlebench_records": int(meta.get("mlebench_records") or len(mle_ledger_all)),
        "mlebench_trial_runs": len(trial_ledger) - len(suppressed_trial_indices),
        "mlebench_held_records": len(held_ledger),
        "mlebench_excluded_records": excluded_non_trial_count,
        "live_overlay_runs": live_overlay_count,
        "by_purity": dict(meta.get("by_purity") or {}),
        "mlebench_by_purity": dict(meta.get("mlebench_by_purity") or {}),
    }

    return {
        "generated_at": now,
        "ledger_summary": ledger_summary,
        "totals": {
            "lite_total": len(lite_slugs),
            "prepared_lite": prepared_lite,
            "attempted_lite": attempted_lite,
            "graded_lite": graded_lite,
            "total_runs": len(enriched_runs),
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
            "total_gpu_hours": round(tot_gpu_hours, 2),
            "total_tokens": tot_tokens,
        },
        "batches": batches_out,
        "active_runs": active_out,
        "tasks": tasks_out,
    }
