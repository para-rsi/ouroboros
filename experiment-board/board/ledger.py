"""Unified read-only Bench Ledger, MLE-Bench report, and Experiment Index."""

from __future__ import annotations

import contextlib, csv, hashlib, json, math, re, sqlite3, stat, statistics, threading, time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from board.config import DEFAULT_BENCH_LEDGER_PATH, FALLBACK_MLEBENCH_SOURCE_DIR, PRIMARY_MLEBENCH_SOURCE_DIR, as_dict, finite_float, safe_int

DEFAULT_MLEBENCH_SOURCE_DIR = PRIMARY_MLEBENCH_SOURCE_DIR if PRIMARY_MLEBENCH_SOURCE_DIR.is_dir() else FALLBACK_MLEBENCH_SOURCE_DIR
DEFAULT_MLEBENCH_DATA_DIR = Path("/mnt/disk2/zengzhitao/data/agent-benchmarks/mle-bench")

PURITY_ORDER = ("PURE_CAUSAL", "EARLY_STOP", "CONFOUNDED", "INFRA_FAIL", "EXPLORATORY", "OFFLINE_PROXY", "LIVE")
_PURITY_RANK = {p: i for i, p in enumerate(PURITY_ORDER)}
LIVE_RUNNING_STATUSES, ACTIVE_OR_CRASHED_STATUSES = frozenset({"running", "closeout"}), frozenset({"running", "closeout", "crashed"})
_SEED_RE, _CODEX_ARM_RE, _IDENT_RE = re.compile(r"-(42|2026|\d{1,5})$"), re.compile(r"-(bare|skill-m)(?:-\d+)?$", re.I), re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,199}$")
_DARVIN_CANON_RE = re.compile(r"^darvin-(?:ppt322(?:-office-k3ds)?|word(?:329|_329|-delivery|_delivery|-coldstart|-docx-dev|_docx)|obstacle270)-(?:cont|gen2|gpu16)-(?:v011-|smoke-)?[0-9]{8}-(?:r[123]|[0-9]{6}(?:-(?:[a-f0-9]{4}|r4champ|cleanroom-bridge|t0-bridge))?)(?:-owner-blueprint-ooxml-visloop|-word329-full-research-auto)?$")
_PACK_SLUG_RE, _SECRET_HINT_RE = re.compile(r"^[a-z][a-z0-9_-]{1,31}$"), re.compile(r"(?:token|secret|key|passwd|password|cookie|auth)", re.I)

FALLBACK_LITE_SLUGS: Tuple[str, ...] = ("aerial-cactus-identification", "aptos2019-blindness-detection", "denoising-dirty-documents", "detecting-insults-in-social-commentary", "dog-breed-identification", "dogs-vs-cats-redux-kernels-edition", "histopathologic-cancer-detection", "jigsaw-toxic-comment-classification-challenge", "leaf-classification", "mlsp-2013-birds", "new-york-city-taxi-fare-prediction", "nomad2018-predict-transparent-conductors", "plant-pathology-2020-fgvc7", "random-acts-of-pizza", "ranzcr-clip-catheter-line-classification", "siim-isic-melanoma-classification", "spooky-author-identification", "tabular-playground-series-dec-2021", "tabular-playground-series-may-2022", "text-normalization-challenge-english-language", "text-normalization-challenge-russian-language", "the-icml-2013-whale-challenge-right-whale-redux")
_DARVIN_TITLES = {"action314": "动作识别 #314", "asr277": "语音识别 #277", "face255": "人脸识别 #255", "obstacle270": "障碍物 #270", "ppt322": "PPT 演示文稿 #322", "vop294": "VOP #294", "word_329": "Word 文档 #329", "word_delivery": "Word 文档交付"}
_DARVIN_PACKS = {"ppt322": "ppt322", "ppt-322": "ppt322", "word329": "word_329", "word_329": "word_329", "word-329": "word_329", "word_delivery": "word_delivery", "word-delivery": "word_delivery", "word_docx": "word_delivery", "obstacle270": "obstacle270", "action314": "action314", "asr277": "asr277", "face255": "face255", "vop294": "vop294"}
_DARVIN_SUBNETS = {314: "action314", 277: "asr277", 255: "face255", 270: "obstacle270", 322: "ppt322", 294: "vop294", 329: "word_329"}
_STATUS_MAP = {"completed": "completed", "done": "completed", "succeeded": "completed", "success": "completed", "ok": "completed", "sealed": "completed", "running": "running", "research": "running", "submission": "running", "sealing": "running", "closeout": "running", "active": "running", "failed": "failed", "error": "failed", "crashed": "failed", "aborted": "failed", "expired": "failed", "timeout": "failed", "stopped": "cancelled", "cancelled": "cancelled", "canceled": "cancelled", "paused": "paused", "queued": "queued", "pending": "pending"}


format_model_label = lambda model: (" + ".join(str(x).strip() for x in model if str(x or "").strip()) or None) if isinstance(model, (list, tuple)) else (str(model).strip() or None if model is not None else None)
compute_ledger_total_tokens = lambda tokens: (max(0, safe_int(tokens.get("input")) or 0) + max(0, safe_int(tokens.get("output")) or 0)) if isinstance(tokens, dict) else 0
normalize_arm_token = lambda raw: {"baseline": "bare", "vanilla": "bare", "control": "bare"}.get(s := re.sub(r"[^a-z0-9]+", "_", str(raw or "").strip().lower()).strip("_"), s)
_logical_key = lambda cid, task, arm, seed, rnd: (str(cid or "").strip().lower(), str(task or "").strip().lower(), normalize_arm_token(arm), safe_int(seed), safe_int(rnd))


def _date_epoch(s: Optional[str]) -> float:
    with contextlib.suppress(ValueError):
        return datetime.strptime(str(s or "")[:10], "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp()
    return 0.0


def _infer_arm_seed_round(run: Dict[str, Any]) -> Tuple[Optional[str], Optional[int], Optional[int]]:
    nm = str(run.get("name") or run.get("run_id") or "")
    arm = str(run.get("condition") or "").strip() or (m.group(1).lower() if (m := _CODEX_ARM_RE.search(nm)) else ("u" if run.get("u_enabled") else None))
    seed = safe_int(run.get("seed")) or (int(m.group(1)) if (m := _SEED_RE.search(nm)) else None)
    rnd = safe_int(run.get("round")) or (int(m.group(1)) if (m := re.search(r"(?:^|[_-])r(\d+)(?:$|[_-])", nm, re.I)) else None)
    return arm, seed, rnd


_pct = lambda num, den: round((num * 100.0) / den, 1) if den > 0 else None
_medal_rank = lambda m: {"gold": 3, "silver": 2, "bronze": 1}.get(str(m or "").lower(), 0)
_epoch_date = lambda ep: datetime.fromtimestamp(fv, tz=timezone.utc).strftime("%Y-%m-%d") if ((fv := finite_float(ep)) and fv > 0) else None
_grade_key = lambda g: (int(bool(g.get("valid_submission"))), _medal_rank(g.get("medal")), int(bool(g.get("above_median"))), -(float(hr) if (hr := finite_float(g.get("human_rank_pct"))) is not None else 999.0))


def _norm_ledger_row(raw: Dict[str, Any], idx: int) -> Dict[str, Any]:
    med, toks = str(raw.get("medal") or "none").strip().lower(), raw.get("tokens")
    return {"record_id": str(raw.get("record_id") or f"ledger:{idx}"), "source": "ledger", "run_id": raw.get("run_id"), "campaign_id": str(raw.get("campaign_id") or "unknown").strip(), "date": str(raw.get("date") or "").strip() or None, "benchmark": str(raw.get("benchmark") or "MLE-bench").strip(), "split": raw.get("split"), "task": str(raw.get("task") or "").strip(), "arm": str(raw.get("arm") or "").strip() or None, "seed": safe_int(raw.get("seed")), "round": safe_int(raw.get("round")), "model": raw.get("model"), "model_label": format_model_label(raw.get("model")), "code_sha": raw.get("code_sha"), "budget": raw.get("budget"), "metric": raw.get("metric"), "direction": raw.get("direction"), "local_dev": finite_float(raw.get("local_dev")), "official_test": finite_float(raw.get("official_test")), "dev_to_test_gap": finite_float(raw.get("dev_to_test_gap")), "medal": med if med in ("gold", "silver", "bronze") else "none", "rank": safe_int(raw.get("rank")), "teams": safe_int(raw.get("teams")), "valid": bool(raw.get("valid")) if raw.get("valid") is not None else None, "controller_status": str(raw.get("controller_status") or "").strip() or None, "causal_purity": str(raw.get("causal_purity") or "EXPLORATORY").strip().upper() or "EXPLORATORY", "wall_hours": finite_float(raw.get("wall_hours")), "gpu_hours": finite_float(raw.get("gpu_hours")), "tokens": toks, "total_tokens": compute_ledger_total_tokens(toks), "notes": str(raw.get("notes") or ""), "source_path": str(raw.get("source_path") or "") or None}


class BenchLedgerStore:
    def __init__(self, ledger_path: Optional[Path] = DEFAULT_BENCH_LEDGER_PATH) -> None:
        self._path = Path(ledger_path) if ledger_path else None
        self._lock, self._sig, self._records = threading.RLock(), (-1, -1), []
        self._meta: Dict[str, Any] = {"exists": False, "path": str(self._path) if self._path else None, "mtime": None, "parse_errors": 0}

    def load(self) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        with self._lock:
            if self._path is None or not self._path.is_file():
                self._records, self._meta = [], {"exists": False, "path": str(self._path) if self._path else None, "mtime": None, "parse_errors": 0}
                return [], dict(self._meta)
            try:
                st = self._path.stat()
            except OSError:
                return list(self._records), dict(self._meta)
            if (sig := (st.st_mtime_ns, st.st_size)) != self._sig:
                rows, errs = [], 0
                try:
                    for raw in self._path.read_text(encoding="utf-8", errors="replace").splitlines():
                        if s := raw.strip():
                            try:
                                obj = json.loads(s)
                                rows.append(_norm_ledger_row(obj, len(rows))) if isinstance(obj, dict) else (errs := errs + 1)
                            except ValueError:
                                errs += 1
                except OSError:
                    errs += 1
                self._records, self._sig, self._meta = rows, sig, {"exists": True, "path": str(self._path), "mtime": st.st_mtime, "parse_errors": errs}
            return [dict(r) for r in self._records], dict(self._meta)


def _match_disk_to_ledger(all_runs: Sequence[Dict[str, Any]], recs: Sequence[Dict[str, Any]], known_mle: Set[str]) -> Tuple[Dict[int, Dict[str, Any]], List[Dict[str, Any]]]:
    by_path = {str(r["source_path"]).rstrip("/"): i for i, r in enumerate(recs) if r.get("source_path")}
    by_key = {_logical_key(r["campaign_id"], r["task"], r["arm"], r["seed"], r["round"]): i for i, r in enumerate(recs)}
    matched, overlays = {}, []
    for run in all_runs:
        comp = str(run.get("competition") or "").strip()
        if not (run.get("is_mlebench") or comp in known_mle or "bench" in str(run.get("batch") or "").lower()):
            continue
        arm, seed, rnd = _infer_arm_seed_round(run)
        idx = by_path.get(str(run.get("run_dir") or "").rstrip("/"))
        idx = idx if idx is not None else by_key.get(_logical_key(run.get("batch"), comp, arm, seed, rnd))
        (matched.__setitem__(idx, run) if idx is not None else overlays.append(run))
    return matched, overlays


def build_bench_ledger_report(*, ledger_records: Sequence[Dict[str, Any]], ledger_meta: Dict[str, Any], all_runs: Sequence[Dict[str, Any]], known_mle_slugs: Set[str], now: Optional[float] = None, benchmark: Optional[str] = None, purity: Optional[str] = None, campaign: Optional[str] = None, q: Optional[str] = None) -> Dict[str, Any]:
    now_f, (_, overlays) = float(now if now is not None else time.time()), _match_disk_to_ledger(all_runs, ledger_records, known_mle_slugs)
    combined = [dict(r) for r in ledger_records] + [
        {"record_id": f"live:{r.get('run_id')}", "source": "live_overlay", "run_id": r.get("run_id"), "campaign_id": str(r.get("batch") or "live"), "date": _epoch_date(r.get("started_epoch") or r.get("last_activity_epoch")), "benchmark": "MLE-bench" if (r.get("is_mlebench") or r.get("competition") in known_mle_slugs) else "Benchmark", "split": None, "task": str(r.get("competition") or ""), "arm": asr[0], "seed": asr[1], "round": asr[2], "model": r.get("model"), "model_label": format_model_label(r.get("model")), "code_sha": None, "budget": None, "metric": r.get("metric_name"), "direction": r.get("metric_mode"), "local_dev": finite_float(r.get("best_local_score")), "official_test": None, "dev_to_test_gap": None, "medal": "none", "rank": None, "teams": None, "valid": None, "controller_status": str(r.get("effective_status") or "running"), "causal_purity": "LIVE", "wall_hours": round(float(r["elapsed_seconds"]) / 3600.0, 2) if finite_float(r.get("elapsed_seconds")) else None, "gpu_hours": round(float(r["gpu_charged_seconds"]) / 3600.0, 2) if finite_float(r.get("gpu_charged_seconds")) else None, "tokens": {"input": (it := int(r.get("input_tokens") or 0)), "output": (ot := int(r.get("output_tokens") or 0))}, "total_tokens": it + ot, "notes": "", "source_path": r.get("run_dir")}
        for r in overlays for asr in (_infer_arm_seed_round(r),)
    ]
    combined.sort(key=lambda r: (-_date_epoch(r.get("date")), str(r.get("campaign_id") or ""), str(r.get("task") or ""), str(r.get("record_id") or "")))
    fb, fp, fc, fq = (benchmark or "").strip().lower(), (purity or "").strip().upper(), (campaign or "").strip().lower(), (q or "").strip().lower()
    filtered = [r for r in combined if (not fb or str(r.get("benchmark") or "").lower() == fb) and (not fp or (str(r.get("causal_purity") or "").upper() in ("PURE", "PURE_CAUSAL", "EARLY_STOP") if fp == "CLEAN" else str(r.get("causal_purity") or "").upper() == fp)) and (not fc or str(r.get("campaign_id") or "").lower() == fc) and (not fq or fq in f"{r.get('campaign_id','')} {r.get('task','')} {r.get('arm','')} {r.get('model_label','')} {r.get('notes','')}".lower())]
    by_bm, by_pur, camps = {}, {}, {}
    for r in combined:
        by_bm[str(r["benchmark"])], by_pur[str(r["causal_purity"])] = by_bm.get(str(r["benchmark"]), 0) + 1, by_pur.get(str(r["causal_purity"]), 0) + 1
    for r in filtered:
        cid, sp = str(r.get("campaign_id") or "unknown"), r.get("source_path")
        c = camps.setdefault(cid, {"date": r.get("date"), "campaign_id": cid, "benchmark": r.get("benchmark"), "_bms": set(), "_tasks": set(), "records_count": 0, "_arms": set(), "_models": set(), "purity_counts": {}, "graded_count": 0, "valid_count": 0, "gold": 0, "silver": 0, "bronze": 0, "live_count": 0, "source_path": str(Path(sp).parent) if (isinstance(sp, str) and sp.endswith(".json")) else sp})
        c["records_count"] += 1
        c["_bms"].add(str(r.get("benchmark") or ""))
        for rk, ck in (("task", "_tasks"), ("arm", "_arms"), ("model_label", "_models")):
            if r.get(rk):
                c[ck].add(str(r[rk]))
        pr = str(r.get("causal_purity") or "EXPLORATORY")
        c["purity_counts"][pr] = c["purity_counts"].get(pr, 0) + 1
        c["graded_count"], c["valid_count"], c["live_count"] = c["graded_count"] + int(r.get("official_test") is not None), c["valid_count"] + int(r.get("valid") is True), c["live_count"] + int(r.get("source") == "live_overlay")
        for m in ("gold", "silver", "bronze"):
            c[m] += int(r.get("medal") == m)
    camp_rows = [{"date": c["date"], "campaign_id": c["campaign_id"], "benchmark": c["benchmark"], "benchmarks": sorted(x for x in c["_bms"] if x), "tasks_count": len(c["_tasks"]), "records_count": c["records_count"], "arms": sorted(c["_arms"]), "models": sorted(c["_models"]), "purities": sorted(c["purity_counts"], key=lambda x: _PURITY_RANK.get(x, 99)), "purity_counts": c["purity_counts"], "graded_count": c["graded_count"], "valid_count": c["valid_count"], "gold": c["gold"], "silver": c["silver"], "bronze": c["bronze"], "live_count": c["live_count"], "source_path": c["source_path"]} for c in sorted(camps.values(), key=lambda x: (-_date_epoch(x["date"]), x["campaign_id"]))]
    return {"generated_at": now_f, "filters": {"benchmark": benchmark or None, "purity": purity or None, "campaign": campaign or None, "q": q or None}, "totals": {"ledger_exists": bool(ledger_meta.get("exists")), "ledger_path": ledger_meta.get("path"), "ledger_mtime": ledger_meta.get("mtime"), "parse_errors": int(ledger_meta.get("parse_errors") or 0), "total_records": len(combined), "filtered_records": len(filtered), "total_campaigns": len({str(r.get("campaign_id") or "") for r in combined}), "filtered_campaigns": len(camp_rows), "benchmarks_count": len(by_bm), "by_benchmark": by_bm, "by_purity": by_pur, "live_overlay_count": len(overlays)}, "campaigns": camp_rows, "records": filtered}


def _csv_thresholds(csv_path: Path) -> Optional[Dict[str, Any]]:
    with contextlib.suppress(OSError):
        scores = [float(r["score"]) for r in csv.DictReader(csv_path.open(encoding="utf-8", errors="replace")) if finite_float(r.get("score")) is not None]
        if (n := len(scores)) >= 2:
            g = min(n - 1, max(1, int(math.floor(n * 0.002 + 10)) if n >= 1000 else (10 if n >= 250 else max(1, int(math.ceil(n * 0.1))))))
            s, b = min(n - 1, max(g, int(math.ceil(n * 0.05)))), min(n - 1, max(g, int(math.ceil(n * 0.1))))
            return {"teams": n, "lower_is_better": scores[0] < scores[-1], "gold": scores[g - 1], "silver": scores[s - 1], "bronze": scores[b - 1], "median": statistics.median(scores)}
    return None


class MleBenchCatalog:
    def __init__(self, source_dir: Optional[Path] = DEFAULT_MLEBENCH_SOURCE_DIR, data_dir: Optional[Path] = DEFAULT_MLEBENCH_DATA_DIR) -> None:
        self._source_dir, self._data_dir = (Path(source_dir) if source_dir else None), (Path(data_dir) if data_dir else None)
        self._lite, self._meta = list(FALLBACK_LITE_SLUGS), {}
        if self._source_dir and (lp := self._source_dir / "experiments/splits/low.txt").is_file():
            with contextlib.suppress(OSError):
                if got := [s.strip() for s in lp.read_text(encoding="utf-8").splitlines() if s.strip() and not s.startswith("#")]:
                    self._lite = got
        self._known: Set[str] = set(self._lite) | ({d.name for d in (self._source_dir / "mlebench/competitions").iterdir() if d.is_dir() and (d / "config.yaml").is_file()} if (self._source_dir and (self._source_dir / "mlebench/competitions").is_dir()) else set())

    def all_known_slugs(self) -> Set[str]:
        return set(self._known)

    def list_lite_slugs(self) -> List[str]:
        return list(self._lite)

    def get_task_meta(self, slug: str) -> Optional[Dict[str, Any]]:
        if not (s := (slug or "").strip()) or s not in self._known:
            return None
        if s not in self._meta:
            prep = bool(self._data_dir and (self._data_dir / s / "prepared/public").is_dir())
            thr = _csv_thresholds(p) if (self._source_dir and (p := self._source_dir / "mlebench/competitions" / s / "leaderboard.csv").is_file()) else None
            self._meta[s] = {"slug": s, "title": " ".join(w.capitalize() for w in s.split("-")), "split": "lite" if s in self._lite else "extra", "prepared": prep, "thresholds": thr}
        return dict(self._meta[s])


def build_mlebench_report(*, all_runs: Sequence[Dict[str, Any]], catalog: MleBenchCatalog, roots: Sequence[str], now: Optional[float] = None, ledger_records: Sequence[Dict[str, Any]] = (), ledger_meta: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    _ = roots
    now_f, lm = float(now if now is not None else time.time()), (ledger_meta or {})
    mle_recs = [r for r in ledger_records if "mle" in str(r.get("benchmark") or "").lower()]
    matched, overlays = _match_disk_to_ledger(all_runs, mle_recs, catalog.all_known_slugs())
    trials, active_runs, batches, tasks_map = [], [], {}, {}

    def _task_slot(sl: str, default_split: str = "extra") -> Dict[str, Any]:
        if sl not in tasks_map:
            m = catalog.get_task_meta(sl) or {"slug": sl, "title": " ".join(w.capitalize() for w in sl.split("-")), "split": default_split, "prepared": False, "thresholds": None}
            tasks_map[sl] = {**m, "state": "unattempted", "runs_count": 0, "active_count": 0, "held_count": 0, "best_grade": None, "best_grade_independent": None, "latest_dev": None, "held_items": [], "runs": []}
        return tasks_map[sl]

    for sl in catalog.list_lite_slugs():
        _task_slot(sl, "lite")

    def _add_trial(row: Dict[str, Any]) -> None:
        trials.append(row)
        t = _task_slot(sl := row["competition"])
        t["runs"].append(row)
        t["runs_count"] += 1
        if row["is_active"]:
            t["active_count"] += 1
            active_runs.append(row)
        if g0 := row.get("official_grade"):
            g = {**g0, "arm_short": row["arm_short"], "batch_key": row["batch_key"], "run_id": row.get("run_id"), "seed": row.get("seed")}
            if t["best_grade"] is None or _grade_key(g) > _grade_key(t["best_grade"]):
                t["best_grade"] = g
            if row["benchmark_scope"] == "independent" and (t["best_grade_independent"] is None or _grade_key(g) > _grade_key(t["best_grade_independent"])):
                t["best_grade_independent"] = g
        if row.get("best_local_score") is not None and t["latest_dev"] is None:
            t["latest_dev"] = {"arm_short": row["arm_short"], "is_active": row["is_active"], "metric_mode": row.get("metric_mode"), "metric_name": row.get("metric_name"), "run_id": row.get("run_id"), "score": row["best_local_score"], "seed": row.get("seed")}
        b = batches.setdefault(row["batch_key"], {"batch_key": row["batch_key"], "batch": row["batch"], "label": f"{row['batch']} · {row['arm_short']}", "arm_short": row["arm_short"], "benchmark_scope": row["benchmark_scope"], "_srcs": set(), "_latest": 0.0, "purity_counts": {}, "runs": 0, "_tasks": set(), "active_runs": 0, "held_runs": 0, "interrupted_runs": 0, "graded_runs": 0, "clean_graded_runs": 0, "crash_graded_runs": 0, "valid_runs": 0, "gold_runs": 0, "silver_runs": 0, "bronze_runs": 0, "any_medal_runs": 0, "clean_any_medal_runs": 0, "above_median_runs": 0, "_hr": [], "gpu_hours": 0.0, "total_tokens": 0, "_models": set(), "_pvers": set(), "handoff_note": None})
        b["_latest"], b["runs"], b["active_runs"], b["gpu_hours"], b["total_tokens"] = max(b["_latest"], _date_epoch(row.get("date"))), b["runs"] + 1, b["active_runs"] + int(row["is_active"]), round(b["gpu_hours"] + float(row.get("gpu_hours") or 0.0), 3), b["total_tokens"] + int(row.get("total_tokens") or 0)
        b["_srcs"].add(row["source"])
        b["_tasks"].add(sl)
        pr = row["causal_purity"]
        b["purity_counts"][pr] = b["purity_counts"].get(pr, 0) + 1
        if row.get("director_model"):
            b["_models"].add(str(row["director_model"]))
        if g := row.get("official_grade"):
            is_clean, has_m = pr in ("PURE", "PURE_CAUSAL", "EARLY_STOP"), g["medal"] in ("gold", "silver", "bronze")
            b["graded_runs"], b["clean_graded_runs"], b["crash_graded_runs"], b["valid_runs"], b["any_medal_runs"], b["clean_any_medal_runs"], b["above_median_runs"] = b["graded_runs"] + 1, b["clean_graded_runs"] + int(is_clean), b["crash_graded_runs"] + int(not is_clean), b["valid_runs"] + int(bool(g.get("valid_submission"))), b["any_medal_runs"] + int(has_m), b["clean_any_medal_runs"] + int(is_clean and has_m), b["above_median_runs"] + int(bool(g.get("above_median")))
            for m in ("gold", "silver", "bronze"):
                b[f"{m}_runs"] += int(g["medal"] == m)
            if finite_float(g.get("human_rank_pct")) is not None:
                b["_hr"].append(float(g["human_rank_pct"]))

    def _mle_row(src: str, rid: Any, rec_id: Any, sl: str, cid: str, arm: Any, arm_s: str, seed: Any, rnd: Any, scope: str, purity: str, status: str, is_active: bool, local_dev: Any, official_test: Any, gap: Any, metric: Any, direction: Any, grade: Optional[Dict[str, Any]], gpu_h: float, wall_h: Optional[float], toks: int, model_lbl: Any, date_s: Any, code_sha: Any = None, sp: Any = None, notes: str = "", rank: Any = None, teams: Any = None) -> Dict[str, Any]:
        ep = _date_epoch(date_s) or None
        return {"source": src, "record_id": rec_id, "run_id": rid, "name": f"{sl}-{arm_s}-{seed}" if seed is not None else f"{sl}-{arm_s}", "competition": sl, "title": " ".join(w.capitalize() for w in sl.split("-")), "batch": cid, "batch_key": f"{cid}::{arm_s}", "batch_label": f"{cid} · {arm_s}", "arm": arm, "arm_short": arm_s, "condition": arm, "seed": seed, "round": rnd, "round_tag": f"R{rnd}" if rnd is not None else None, "benchmark_scope": scope, "causal_purity": purity, "controller_status": status, "effective_status": status, "is_active": is_active, "is_interrupted": False, "grade_contaminated_by_crash": False, "metric_name": metric, "metric_mode": direction, "local_dev": local_dev, "best_local_score": local_dev, "best_deliverable_score": None, "baseline_score": None, "delta_vs_baseline": None, "official_test": official_test, "dev_to_test_gap": gap, "official_grade": grade, "rank": rank, "teams": teams, "thresholds": None, "director_model": model_lbl, "code_sha": code_sha, "p_version": None, "m_version": None, "u_enabled": False, "executor_tiers": None, "gpu_binding": None, "gpu_hours": gpu_h, "total_tokens": toks, "elapsed_seconds": round(float(wall_h) * 3600.0, 1) if wall_h is not None else None, "remaining_seconds": None, "deadline_epoch": None, "started_epoch": ep, "last_activity_epoch": ep, "candidates_count": None, "task_counts": None, "anomalies": [], "notes": notes, "source_path": sp, "date": date_s}

    for idx, rec in enumerate(mle_recs):
        if sl := str(rec.get("task") or "").strip():
            arm_s, cid = normalize_arm_token(rec.get("arm")) or "default", str(rec.get("campaign_id") or "ledger")
            scope = "continuation" if ("ulocal" in arm_s or "cont" in arm_s or (rec.get("round") or 0) > 1) else "independent"
            rk, tm, disk = rec.get("rank"), rec.get("teams"), matched.get(idx)
            hr, val_f = (round(((tm - rk + 1) * 100.0) / tm, 2) if (rk and tm and tm > 0) else None), bool(rec.get("valid") if rec.get("valid") is not None else True)
            grade = {"source": "ledger", "competition_id": sl, "score": rec["official_test"], "medal": rec["medal"], "gold_medal": rec["medal"] == "gold", "silver_medal": rec["medal"] == "silver", "bronze_medal": rec["medal"] == "bronze", "any_medal": rec["medal"] in ("gold", "silver", "bronze"), "above_median": bool(hr is not None and hr >= 50.0) or rec["medal"] != "none", "valid_submission": val_f, "submission_exists": val_f, "is_lower_better": str(rec.get("direction") or "").lower() == "min", "gold_threshold": None, "silver_threshold": None, "bronze_threshold": None, "median_threshold": None, "grade_file": rec.get("source_path"), "grade_contaminated_by_crash": False, "human_rank_pct": hr, "rank": rk, "teams": tm, "benchmark_scope": scope} if rec.get("official_test") is not None else None
            _add_trial(_mle_row("ledger", (disk or {}).get("run_id"), rec["record_id"], sl, cid, rec.get("arm"), arm_s, rec.get("seed"), rec.get("round"), scope, rec["causal_purity"], str((disk or {}).get("effective_status") or rec.get("controller_status") or "completed"), bool(disk and disk.get("effective_status") in LIVE_RUNNING_STATUSES), rec.get("local_dev"), rec.get("official_test"), rec.get("dev_to_test_gap"), rec.get("metric"), rec.get("direction"), grade, float(rec.get("gpu_hours") or 0.0), rec.get("wall_hours"), int(rec.get("total_tokens") or 0), rec.get("model_label"), rec.get("date"), rec.get("code_sha"), rec.get("source_path"), str(rec.get("notes") or ""), rk, tm))
    for r in overlays:
        if sl := str(r.get("competition") or "").strip():
            arm, seed, rnd = _infer_arm_seed_round(r)
            el = finite_float(r.get("elapsed_seconds"))
            _add_trial(_mle_row("live_overlay", r.get("run_id"), f"live:{r.get('run_id')}", sl, str(r.get("batch") or "live"), arm, normalize_arm_token(arm) or "live", seed, rnd, "independent", "LIVE", str(r.get("effective_status") or "running"), r.get("effective_status") in LIVE_RUNNING_STATUSES, finite_float(r.get("best_local_score")), None, None, r.get("metric_name"), r.get("metric_mode"), None, round(float(r.get("gpu_charged_seconds") or 0.0) / 3600.0, 3), (el / 3600.0 if el else None), int(r.get("input_tokens") or 0) + int(r.get("output_tokens") or 0), format_model_label(r.get("model")), _epoch_date(r.get("started_epoch")), sp=r.get("run_dir")))
    batch_rows = [{**{k: v for k, v in b.items() if not k.startswith("_")}, "sources": sorted(b["_srcs"]), "purities": sorted(b["purity_counts"], key=lambda x: _PURITY_RANK.get(x, 99)), "tasks_count": len(b["_tasks"]), "models": sorted(b["_models"]), "p_versions": sorted(b["_pvers"]), "valid_rate_pct": _pct(b["valid_runs"], b["graded_runs"]), "any_medal_rate_pct": _pct(b["any_medal_runs"], b["graded_runs"]), "clean_any_medal_rate_pct": _pct(b["clean_any_medal_runs"], b["clean_graded_runs"]), "above_median_rate_pct": _pct(b["above_median_runs"], b["graded_runs"]), "mean_human_rank_pct": round(statistics.mean(b["_hr"]), 2) if b["_hr"] else None} for b in sorted(batches.values(), key=lambda x: (-x["_latest"], x["batch_key"]))]
    for t in tasks_map.values():
        t["state"] = "running" if t["active_count"] else ("graded" if t["best_grade"] else ("attempted" if t["runs_count"] else ("prepared" if t["prepared"] else "unprepared")))
    lite_slugs = catalog.list_lite_slugs()
    lite_tasks, s_b = [tasks_map[s] for s in lite_slugs if s in tasks_map], (lambda k: sum(b[k] for b in batch_rows))
    gr_tot, cgr_tot, any_m, c_any_m, abv_m, val_tot = s_b("graded_runs"), s_b("clean_graded_runs"), s_b("any_medal_runs"), s_b("clean_any_medal_runs"), s_b("above_median_runs"), s_b("valid_runs")
    all_hr = [float(t["official_grade"]["human_rank_pct"]) for t in trials if t.get("official_grade") and finite_float(t["official_grade"].get("human_rank_pct")) is not None]
    tb_g, tb_s, tb_b = (sum(1 for t in lite_tasks if (t["best_grade"] or {}).get("medal") == m) for m in ("gold", "silver", "bronze"))
    gr_lite, tb_any, tb_abv = sum(1 for t in lite_tasks if t["best_grade"] is not None), tb_g + tb_s + tb_b, sum(1 for t in lite_tasks if (t["best_grade"] or {}).get("above_median"))
    ci_gr, ci_m = sum(1 for t in lite_tasks if t["best_grade_independent"] is not None), sum(1 for t in lite_tasks if (t["best_grade_independent"] or {}).get("any_medal"))
    _cnt_p = lambda rows: {p: sum(1 for r in rows if r["causal_purity"] == p) for p in dict.fromkeys(r["causal_purity"] for r in rows)}
    return {
        "generated_at": now_f,
        "ledger_summary": {"exists": bool(lm.get("exists")), "path": lm.get("path"), "mtime": lm.get("mtime"), "total_records": len(ledger_records), "total_campaigns": len({r.get("campaign_id") for r in ledger_records}), "by_purity": _cnt_p(ledger_records), "mlebench_records": len(mle_recs), "mlebench_by_purity": _cnt_p(mle_recs), "mlebench_trial_runs": len(trials), "mlebench_held_records": 0, "mlebench_excluded_records": 0, "live_overlay_runs": len(overlays)},
        "totals": {"lite_total": len(set(lite_slugs)), "prepared_lite": sum(1 for t in lite_tasks if t["prepared"]), "attempted_lite": sum(1 for t in lite_tasks if t["runs_count"] > 0), "graded_lite": gr_lite, "total_runs": len(trials), "active_runs": len(active_runs), "held_runs": 0, "interrupted_runs": 0, "graded_runs": gr_tot, "clean_graded_runs": cgr_tot, "crash_graded_runs": gr_tot - cgr_tot, "valid_runs": val_tot, "valid_rate_pct": _pct(val_tot, gr_tot), "gold_runs": s_b("gold_runs"), "silver_runs": s_b("silver_runs"), "bronze_runs": s_b("bronze_runs"), "any_medal_runs": any_m, "any_medal_rate_pct": _pct(any_m, gr_tot), "clean_any_medal_runs": c_any_m, "clean_any_medal_rate_pct": _pct(c_any_m, cgr_tot), "above_median_runs": abv_m, "above_median_rate_pct": _pct(abv_m, gr_tot), "mean_human_rank_pct": round(statistics.mean(all_hr), 2) if all_hr else None, "task_best_gold": tb_g, "task_best_silver": tb_s, "task_best_bronze": tb_b, "task_best_any_medal": tb_any, "task_best_any_medal_pct": _pct(tb_any, gr_lite), "task_best_above_median": tb_abv, "task_best_above_median_pct": _pct(tb_abv, gr_lite), "clean_independent_graded_lite": ci_gr, "clean_independent_any_medal_lite": ci_m, "clean_independent_any_medal_pct": _pct(ci_m, ci_gr), "total_gpu_hours": round(s_b("gpu_hours"), 3), "total_tokens": s_b("total_tokens")},
        "batches": batch_rows, "active_runs": active_runs,
        "tasks": sorted(tasks_map.values(), key=lambda t: (0 if t["split"] == "lite" else 1, -_medal_rank((t["best_grade"] or {}).get("medal")), -(float((t["best_grade"] or {}).get("human_rank_pct") or -1)), 0 if t["runs_count"] > 0 else 1, 0 if t["prepared"] else 1, t["slug"])),
    }


def _exp_iso(v: Any) -> Optional[str]:
    if v is None or isinstance(v, bool):
        return None
    if isinstance(v, (int, float)) and math.isfinite(float(v)) and 0 < float(v) < 4102444800:
        return datetime.fromtimestamp(float(v), tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
    if isinstance(v, str) and (s := v.strip()):
        if re.match(r"^\d{4}-\d{2}-\d{2}T", s):
            return s[:-6] + "Z" if s.endswith("+00:00") else (s if s.endswith("Z") else s + "Z")
        with contextlib.suppress(ValueError):
            if math.isfinite(fv := float(s)) and 0 < fv < 4102444800:
                return datetime.fromtimestamp(fv, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
    return None


_exp_ident = lambda v: s if (_IDENT_RE.fullmatch(s := str(v or "").strip()) and ".." not in s) else None
_exp_status = lambda raw: _STATUS_MAP.get(str(raw or "").strip().lower(), "unknown")
_d_id = lambda v: hashlib.sha256(str(v).encode("utf-8")).hexdigest()[:16]


def _d_dir(p: Path) -> bool:
    with contextlib.suppress(OSError):
        return p.is_dir() and not p.is_symlink()
    return False


def _d_stamp(p: Path) -> Optional[str]:
    with contextlib.suppress(OSError):
        return _exp_iso(st.st_mtime) if stat.S_ISREG((st := p.lstat()).st_mode) else None
    return None


def _read_safe_json(p: Path, *, lines: bool = False) -> Any:
    with contextlib.suppress(OSError, ValueError):
        if stat.S_ISREG((st := p.lstat()).st_mode) and st.st_size <= 16 * 1024 * 1024:
            txt = p.read_text(encoding="utf-8", errors="replace")
            if not lines:
                return obj if isinstance(obj := json.loads(txt), dict) else {}
            out = []
            for ln in txt.splitlines():
                with contextlib.suppress(ValueError):
                    if ln.strip() and isinstance(obj := json.loads(ln), dict):
                        out.append(obj)
            return out
    return [] if lines else {}


def _curves(events: List[Dict[str, Any]]) -> None:
    smap: Dict[Tuple[Any, ...], Tuple[str, Optional[float]]] = {}
    for ev in events:
        if ev.get("stage") in ("dev", "platform") and (sc := finite_float(ev.get("score"))) is not None:
            key = (str(ev.get("stage")), ev.get("metric"), ev.get("version"), ev.get("direction"))
            sid, best = smap.setdefault(key, (f"s{len(smap) + 1}", None))
            direction, ev["series"] = (ev.get("direction") or "max"), sid
            if (base := finite_float(ev.get("baseline"))) is not None:
                ev["delta"], ev["gain"] = sc - base, ((base - sc) if direction == "min" else (sc - base))
            nb = sc if (best is None or (sc < best if direction == "min" else sc > best)) else best
            ev["best"], smap[key] = nb, (sid, nb)


def _darvin_records(config: Any):
    history: Dict[Tuple[str, str], Tuple[str, str, Optional[float]]] = {}
    drow = lambda k, rid, st, at, src, kind="run": {"line": "darvin", "target": "darvin:" + k, "title": _DARVIN_TITLES.get(k, k), "run_id": rid, "status": st, "updated_at": at, "source": src, "kind": kind}
    for raw in dict.fromkeys(config.darvin_runs_dirs):
        if not _d_dir(root := Path(raw)):
            continue
        for base in sorted(p for p in root.iterdir() if _d_dir(p)):
            if base.name.startswith("darvin-") and not base.name.endswith(".meta"):
                s_d, l_d, m_d = _read_safe_json(base / "BOARD_SUMMARY.json"), _read_safe_json(base / "LIVE_STATUS.json"), _read_safe_json(base / "RUN_MANIFEST.json")
                if not (s_d or l_d or m_d) or any(d.get("run_id", base.name) != base.name for d in (s_d, l_d, m_d)):
                    continue
                nm, task = base.name, m_d.get("task")
                key = _DARVIN_PACKS.get(str(task)) or next((v for pfx, v in (("darvin-ppt322-", "ppt322"), ("darvin-word329-", "word_329"), ("darvin-word_329-", "word_329"), ("darvin-word-329-", "word_329"), ("darvin-word-delivery-", "word_delivery"), ("darvin-word-docx-", "word_delivery"), ("darvin-obstacle270-", "obstacle270")) if nm.startswith(pfx)), None)
                if not key:
                    rk = task if (isinstance(task, str) and task not in ("darvin", "kaggle", "traffic") and _PACK_SLUG_RE.fullmatch(task)) else (m[1] if (m := re.match(r"darvin-([a-z][a-z0-9_-]{1,31}?)-(?:gen2|cont|gpu16)-", nm)) else None)
                    if not rk or _SECRET_HINT_RE.search(rk):
                        continue
                    key = rk.replace("-", "_")
                ph, ts, err = l_d.get("phase", s_d.get("phase")), finite_float(l_d.get("updated_at")) or finite_float(s_d.get("heartbeat")), l_d.get("last_error") or s_d.get("last_error")
                st = (_exp_status(err) if err != "budget_exhausted" else "completed") if (ph == "sealed" and err) else (("running" if ts and 0 <= time.time() - ts < 180 else "unknown") if ph in ("research", "running", "submission", "sealing") else _exp_status(ph))
                nm = nm if _DARVIN_CANON_RE.fullmatch(nm) else ("darvin-" + key + "-" + _d_id(nm))
                yield drow(key, nm, st, _exp_iso(ts), "运行摘要" if s_d or l_d else "启动清单", "job" if key == "obstacle270" else "run"), "gen", base
            elif (m := re.fullmatch(r"[0-9]{8}-(action314|asr277|face255|obstacle270|vop294|ppt322)-[a-z0-9-]+", base.name)):
                key, db = m[1], base / "ledger/ledger.sqlite3"
                if _d_dir(db.parent) and _d_stamp(db):
                    with contextlib.suppress(sqlite3.Error), contextlib.closing(sqlite3.connect(db.absolute().as_uri() + "?mode=ro&immutable=1", uri=True)) as conn:
                        if conn.execute("SELECT type FROM sqlite_master WHERE name='job'").fetchone() == ("table",):
                            for jid, jst, jsc, jts in conn.execute("SELECT job_id, status, final_score, updated_at FROM job"):
                                if jid and (its := _exp_iso(jts)) and ((key, _d_id(jid)) not in history or its > history[(key, _d_id(jid))][0]):
                                    history[(key, _d_id(jid))] = (its, str(jst).lower(), finite_float(jsc))
            elif base.name == "submissions":
                for sub in sorted(p for p in base.iterdir() if _d_dir(p)):
                    doc = _read_safe_json(sub / "SUBMISSION_RECEIPT.json")
                    k, it, jb = _DARVIN_SUBNETS.get(safe_int(as_dict(doc.get("target")).get("subnet_id"))), as_dict(doc.get("submission")), as_dict(doc.get("terminal_outcome")) or as_dict(doc.get("post_verification"))
                    if k and it.get("submission_id") is not None:
                        s = str(jb.get("status", jb.get("job_status"))).lower()
                        yield drow(k, "submission-" + _d_id((k, it.get("submission_id"), it.get("model_app_id"))), _exp_status(s), _exp_iso(jb.get("recorded_at_utc", doc.get("recorded_at_utc"))), "提交回执", "job"), "sub", (jb, s)
    for (k, jid), (at, st, sc) in history.items():
        yield drow(k, "reference-" + jid, _exp_status(st), at, "历史平台台账", "job"), "sub", ({"final_score": sc}, st)


def _darvin_detail(config: Any, target: str, run_id: str) -> Dict[str, Any]:
    for row, kind, data in _darvin_records(config):
        if (row["target"], row["run_id"]) != (target, run_id):
            continue
        events, res, warns = [], {}, []
        if kind == "sub":
            events = [{"stage": "platform", "status": row["status"], "source": row["source"], "label": "平台回执", "at": row["updated_at"], "time_basis": "event" if row["updated_at"] else None, "candidate": None, "metric": "平台正式分", "score": finite_float(data[0].get("final_score")) if row["status"] == "completed" else None, "direction": "max"}]
        elif kind == "gen":
            p, warns = data, ["费用和令牌仅为轮级用量摘要。评测耗时仅计批次，缺失时请看轮级耗时。"]
            s_d, l_d, f_d, c_d = _read_safe_json(p / "BOARD_SUMMARY.json"), _read_safe_json(p / "LIVE_STATUS.json"), _read_safe_json(p / "FINAL_SELECTION_RECEIPT.json"), _read_safe_json(p / "COST_SUMMARY.json")
            it, ot = safe_int(c_d.get("input_tokens")), safe_int(c_d.get("output_tokens"))
            res = {"cost_usd": finite_float(c_d.get("usd_spent", c_d.get("cost_usd"))), "tokens": (it + ot) if (it is not None and ot is not None) else None, "elapsed_s": finite_float(l_d.get("elapsed_sec"))}
            direction, baseline = ({1: "max", -1: "min"}.get(safe_int(s_d.get("direction"))) or "max"), finite_float(f_d.get("t0_dev_score"))
            for fp in (sorted((p / "eval_receipts").glob("e-*.json")) if _d_dir(p / "eval_receipts") else ()):
                rcpt = _read_safe_json(fp)
                sc = finite_float(rcpt.get("dev_score", rcpt.get("case_mean_score", rcpt.get("score"))))
                lbl = "开发评测 · 交付就绪" if (rcpt.get("delivery_ready") is True or as_dict(rcpt.get("delivery")).get("delivery_ready") is True) else "开发评测"
                events.append({"stage": "dev", "status": "completed" if sc is not None else "failed", "source": "公开评测回执", "label": lbl, "at": _exp_iso(rcpt.get("recorded_at_utc") or rcpt.get("created_at")) or _d_stamp(fp), "time_basis": "event" if rcpt.get("recorded_at_utc") else "file", "candidate": fp.stem[:14], "attempt": "1", "eval_id": fp.stem, "score": sc, "n": safe_int(rcpt.get("cases_total", rcpt.get("n"))), "direction": direction, "metric": rcpt.get("metric") or "case_mean_score", "version": rcpt.get("ruler_id") or rcpt.get("dataset"), "baseline": baseline, "resources": {"elapsed_s": finite_float(rcpt.get("batch_elapsed_s", rcpt.get("elapsed_s")))}})
            if f_d:
                refs = f_d.get("refs")
                ref = refs[0] if isinstance(refs, list) and len(refs) == 1 and isinstance(refs[0], str) else None
                lbl = ("封箱回退起点" if f_d.get("is_t0_fallback") is True else "封箱记录") + (" · 交付就绪" if as_dict(f_d.get("delivery")).get("delivery_ready") is True else "")
                events.append({"stage": "activity", "status": "completed", "source": "封箱回执", "label": lbl, "at": _exp_iso(f_d.get("sealed_at")), "time_basis": "event" if f_d.get("sealed_at") else None, "candidate": ref[:14] if ref else None, "attempt": "1", "score": finite_float(f_d.get("dev_score")), "metric": "封箱开发分", "baseline": baseline})
        _curves(events)
        return {"run": row, "events": events, "resources": res, "warnings": warns}
    return {}


def _detail_gen2_or_legacy(row: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], Dict[str, Any], Set[str]]:
    if row.get("kind") == "archive":
        d = as_dict(row.get("_data"))
        evs = [{"stage": stg, "status": "completed", "source": row["source"], "label": lbl, "at": row["updated_at"], "score": sc, "direction": d.get("metric_mode") or d.get("direction") or "max"} for stg, lbl, k1, k2 in (("dev", "开发评测", "best_local_score", "local_dev"), ("platform", "平台成绩", "best_public_score", "official_test")) if (sc := finite_float(d.get(k1, d.get(k2)))) is not None]
        return evs, {"cost_usd": finite_float(d.get("cost_usd")), "elapsed_s": finite_float(d.get("elapsed_seconds"))}, set()
    if not (p := row.get("_path")) or not p.is_dir():
        return [], {}, {"未找到运行目录"}
    summary, cost = _read_safe_json(p / "BOARD_SUMMARY.json"), _read_safe_json(p / "COST_SUMMARY.json")
    direction = {1: "max", -1: "min"}.get(safe_int(summary.get("direction"))) or "max"
    events = [{"stage": "dev", "status": "completed" if (sc := finite_float(rc.get("dev_score", rc.get("score")))) is not None else "failed", "source": "评测回执", "label": "开发评测", "at": _exp_iso(rc.get("created_at")) or _d_stamp(fp), "eval_id": fp.stem, "score": sc, "direction": direction} for fp in (sorted((p / "eval_receipts").glob("*.json")) if _d_dir(p / "eval_receipts") else ()) for rc in (_read_safe_json(fp),)]
    events.extend({"stage": "platform", "status": "completed", "source": "PUBLIC_LB.json", "label": "公开榜成绩", "at": _exp_iso(ver.get("observed_at")), "eval_id": eid, "score": sc, "direction": direction} for eid, item in as_dict(_read_safe_json(p / "PUBLIC_LB.json").get("records")).items() if (sc := finite_float((ver := as_dict(as_dict(item).get("verified"))).get("score"))) is not None)
    return events, {"cost_usd": finite_float(cost.get("usd_spent")), "tokens": compute_ledger_total_tokens(cost) or None, "elapsed_s": finite_float(summary.get("elapsed_sec"))}, set()


class ExperimentIndex:
    def __init__(self, store: Any = None) -> None:
        self.store, self.lock, self.snapshot, self.expires, self._store_gen = store, threading.Lock(), None, 0.0, -1

    def _build_index(self, config: Any):
        from board.benchmarks import canonical_comp_slug, cross_gen_run_rank
        from board.gen1 import open_gen1_archive
        from board.ouroboros import load_gen2_runs, resolve_gen2_experiment_status

        records, by_can, targets, warnings = {}, {}, {}, set()

        def add(row: Dict[str, Any]) -> None:
            if not (tg := _exp_ident(row["target"])):
                return
            ln, rid = row["line"], _exp_ident(row.get("run_id"))
            if not rid:
                targets.setdefault((ln, tg), {"line": ln, "target": tg, "title": row.get("title") if ln == "darvin" else tg, "count": 0})
                return
            key, ck = (ln, tg, rid), (ln, canonical_comp_slug(tg) if ln == "kaggle" else tg, rid)
            if (prev := by_can.get(ck)) is not None:
                if not (row.get("_rank") is not None and prev.get("_rank") is not None and row["_rank"] >= prev["_rank"]):
                    return
                records.pop((prev["line"], prev["target"], prev["run_id"]), None)
            row.setdefault("kind", "run")
            row.setdefault("title", tg)
            row["updated_at"] = _exp_iso(row.get("updated_at"))
            records[key] = by_can[ck] = row

        g2_runs = self.store.get_gen2_runs_snapshot() if (self.store and hasattr(self.store, "get_gen2_runs_snapshot")) else load_gen2_runs([str(r) for r in (config.gen2_roots or ()) if r], state_dir=config.gen2_state_dir)
        for run in g2_runs or ():
            if isinstance(run, dict) and run.get("run_dir"):
                p, il = Path(str(run["run_dir"])), str(run.get("line") or "kaggle").strip().lower()
                rid, tg = _exp_ident(run.get("run_id")), _exp_ident(run.get("competition"))
                if il != "darvin" and not {"darvin-rsi", "rsi-research"}.intersection(p.parts) and rid and tg and not (tg == "gen2" and not (p / "RUN_MANIFEST.json").is_file()):
                    add({"line": "kaggle" if il == "kaggle" else "bench", "target": tg, "run_id": rid, "updated_at": _exp_iso(run.get("updated_at")), "status": run.get("experiment_status") or resolve_gen2_experiment_status(run), "source": "运行清单", "_path": p, "_rank": cross_gen_run_rank(run.get("updated_at"), is_gen2=True)})
        if (jpath := Path(__file__).parent.parent / "config/experiment_jobs.json").is_file():
            with contextlib.suppress(OSError, ValueError, KeyError, TypeError):
                for spec in json.loads(jpath.read_bytes()):
                    if _exp_ident(spec.get("root")):
                        evs = []
                        for step in spec.get("steps") or ():
                            if step.get("last_status"):
                                evs.append({"stage": "activity", "status": step["last_status"], "source": "受信交接快照", "candidate": _exp_ident(step.get("id")), "at": _exp_iso(step.get("as_of")), "label": "等待资源"})
                            if rc := step.get("receipt"):
                                rp = Path("/mnt/zt/local") / spec["root"] / rc
                                if not rp.exists() and step.get("last_status") and (Path("/mnt/zt/local") / spec["root"]).is_dir():
                                    continue
                                a = _read_safe_json(rp)
                                ph = "missing" if not rp.exists() else ("completed" if a.get("ended") and a.get("exit") == 0 and a.get("docker_exit") == 0 else ("failed" if a.get("ended") else "unknown"))
                                evs.append({"stage": "activity", "status": ph, "source": "独立测量回执", "candidate": _exp_ident(step.get("id")), "at": _exp_iso(a.get("ended") or a.get("started")), "label": "独立测量，未绑定科研轮"})
                        if evs:
                            add({"line": "kaggle", "target": spec["target"], "run_id": spec["run_id"], "kind": "job", "title": "独立测量 · " + spec["run_id"], "status": evs[-1]["status"], "source": "独立测量回执", "updated_at": evs[-1]["at"], "_events": evs})
        if config.egguo_registry_path:
            for k in as_dict(_read_safe_json(config.egguo_registry_path).get("competitions")):
                if _exp_ident(k):
                    add({"line": "kaggle", "target": k})
        g1_runs, dmap, arch = self.store.get_gen1_runs_for_experiments() if (self.store and hasattr(self.store, "get_gen1_runs_for_experiments")) else ((a.runs, a.discovered_by_id, a) if (config.gen1_archive_path and (a := open_gen1_archive(config.gen1_archive_path)).frozen) else ([], {}, None))
        if arch is not None:
            warnings.update(arch.warnings)
        frozen = bool(arch is not None and arch.frozen)
        for a in g1_runs:
            if isinstance(a, dict) and a.get("competition") and a.get("run_id"):
                disc = dmap.get(a["run_id"])
                add({"line": "bench" if a.get("is_mlebench") else "kaggle", "target": a["competition"], "run_id": a["run_id"], "kind": "archive", "updated_at": _exp_iso(a.get("last_activity_epoch")), "status": _exp_status(a.get("effective_status")), "source": "第一代归档" if frozen else "第一代兼容扫描", "_data": a, "_path": Path(disc.run_dir) if disc else None, "_rank": cross_gen_run_rank(a.get("last_activity_epoch"), a.get("started_epoch"), is_gen2=False)})
        if config.bench_ledger_path:
            for i, a in enumerate(_read_safe_json(config.bench_ledger_path, lines=True), 1):
                add({"line": "bench", "target": _exp_ident(a.get("task")) or "bench-other", "run_id": f"{_exp_ident(a.get('campaign_id')) or 'bench'}-row-{i}", "status": _exp_status(a.get("controller_status")), "kind": "archive", "updated_at": _exp_iso(f"{a.get('date')}T00:00:00Z"), "source": "Bench 汇总账本（日）", "_data": a})
        drows = [r for r, _, _ in _darvin_records(config)]
        drows.extend({"line": "darvin", "target": "darvin:" + k, "title": ttl} for k, ttl in _DARVIN_TITLES.items() if not any(r["target"] == "darvin:" + k for r in drows))
        for r in drows:
            add(r)
        pub_keys = ("line", "target", "title", "run_id", "kind", "updated_at", "status", "source")
        items = sorted(({k: r.get(k) for k in pub_keys} for r in records.values()), key=lambda x: x["updated_at"] or "", reverse=True)
        for r in items:
            targets.setdefault((r["line"], r["target"]), {"line": r["line"], "target": r["target"], "title": r["title"] if r["line"] == "darvin" else r["target"], "count": 0})["count"] += 1
        return records, items, sorted(targets.values(), key=lambda x: (x["line"], x["target"])), sorted(warnings)

    def _get(self, config: Any):
        gen = self.store.get_gen2_generation() if (self.store and hasattr(self.store, "get_gen2_generation")) else -1
        with self.lock:
            now = time.monotonic()
            if self.snapshot is None or now >= self.expires or gen != self._store_gen:
                self.snapshot, self.expires, self._store_gen = self._build_index(config), now + 15.0, gen
            return self.snapshot

    def query(self, config: Any, is_detail: bool, query: Dict[str, list[str]]) -> Tuple[int, Dict[str, Any]]:
        q1 = lambda k: (query.get(k) or [""])[0].strip()
        records, items, tlist, warns = self._get(config)
        if not is_detail:
            ln, tg, st, q = q1("line").lower(), q1("target"), q1("status").lower(), q1("q").lower()
            out = [r for r in items if (not ln or r["line"] == ln) and (not tg or r["target"] == tg) and (not st or r["status"] == st) and (not q or q in f"{r['target']} {r['title']} {r['run_id']} {r['source']}".lower())]
            return 200, {"items": out, "targets": tlist, "total": len(out), "warnings": warns}
        ln, tg, rid = q1("line").lower(), q1("target"), q1("run_id")
        if ln == "darvin":
            return (200, det) if (det := _darvin_detail(config, tg, rid)) else (404, {"error": "not_found"})
        if (row := records.get((ln, tg, rid))) is None:
            return 404, {"error": "not_found"}
        events, res, dw = _detail_gen2_or_legacy(row)
        _curves(events)
        return 200, {"run": {k: row.get(k) for k in ("line", "target", "title", "run_id", "kind", "updated_at", "status", "source")}, "events": events, "resources": res, "warnings": sorted(dw)}
