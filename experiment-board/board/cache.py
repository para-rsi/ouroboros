"""In-memory state cache, Cockpit GPU merger, Gen1/Gen2 aggregation, and API facade."""

from __future__ import annotations

import contextlib
import json
import os
from pathlib import Path
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple
import urllib.error
import urllib.request

from board.benchmarks import BenchmarkStore, aggregate_kaggle_competition_activity, compute_unified_running_summary
from board.config import BoardConfig
from board.gen1 import (
    GEN1_LIVE_RUNNING_STATUSES, DiscoveredRun, Gen1ArchiveReader, SystemdUnitInfo, build_evolution_report,
    detect_deadline_selection_anomalies, discover_disk_runs, discover_runs, discover_systemd_runs,
    group_runs_by_competition, open_gen1_archive, parse_run_detail, parse_run_summary,
    parse_shared_gpu_waiters, read_log_tail, read_research_report,
)
from board.ouroboros import (
    build_unified_delivery_guard, enrich_gpu_machines_with_leases, inspect_gen2_run_bundle,
    load_authoritative_gpu_leases, load_darvin_line, load_gen2_runs, load_rsi_research_line,
    read_gen2_notes, read_gen2_run_bundle_file,
)
from board.harvest import HarvestSubmitManager, reconcile_lb_refresh
from board.launcher import LauncherManager
from board.ledger import BenchLedgerStore, MleBenchCatalog, build_bench_ledger_report, build_mlebench_report
from board.summaries import RunSummaryStore, SummaryStore, validate_run_id

_WINDOW_SECONDS: Dict[str, Optional[float]] = {"24h": 86400.0, "7d": 7 * 86400.0, "30d": 30 * 86400.0, "all": None}
_ACTIVE_STATUSES = frozenset({"running", "stalled", "booting", "degraded"})
_GPU_STAT_KEYS = ("utilization_pct", "utilization_gpu", "memory_used_mb", "memory_total_mb", "temperature_c")


def _default_cockpit_fetcher(cockpit_url: str, timeout: float) -> Optional[Dict[str, Any]]:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with contextlib.suppress(urllib.error.URLError, TimeoutError, OSError, ValueError):
        with opener.open(urllib.request.Request(cockpit_url.rstrip("/") + "/api/simple/machines", headers={"Accept": "application/json"}), timeout=timeout) as resp:
            return data if (resp.status == 200 and isinstance(data := json.loads(resp.read().decode("utf-8", errors="replace")), dict)) else None
    return None


def _parse_cockpit_machines(payload: Optional[Dict[str, Any]]) -> Tuple[bool, List[Dict[str, Any]], Dict[Tuple[str, int], Dict[str, Any]]]:
    if not payload or not isinstance(payload.get("machines"), list):
        return False, [], {}
    machines, lookup = [], {}
    for m in (x for x in payload["machines"] if isinstance(x, dict)):
        probe = m.get("last_probe") if isinstance(m.get("last_probe"), dict) else {}
        mid, name = str(m.get("machine_id") or m.get("id") or m.get("name") or "").strip().lower(), str(m.get("name") or m.get("machine_id") or m.get("id") or "?").strip()
        st, raw_gpus = str(probe.get("status") or m.get("status") or "unknown"), (probe.get("gpus") if isinstance(probe.get("gpus"), list) else (m.get("gpus") if isinstance(m.get("gpus"), list) else ()))
        gpus_out, used_sum, tot_sum, util_sum, busy_cnt = [], 0.0, 0.0, 0.0, 0
        for idx, g in enumerate(raw_gpus):
            if not isinstance(g, dict):
                continue
            gidx, used, tot, util = (int(g["index"]) if isinstance(g.get("index"), int) else idx), float(g.get("memory_used_mb") or 0.0), float(g.get("memory_total_mb") or 0.0), float(g.get("utilization_pct") if g.get("utilization_pct") is not None else (g.get("utilization_gpu") or 0.0))
            is_busy = bool(g.get("processes")) or used >= 2048.0
            used_sum, tot_sum, util_sum, busy_cnt = used_sum + used, tot_sum + tot, util_sum + util, busy_cnt + int(is_busy)
            ge = {"index": gidx, "name": g.get("name"), "memory_used_mb": round(used, 1), "memory_total_mb": round(tot, 1), "utilization_pct": round(util, 1), "utilization_gpu": round(util, 1), "temperature_c": g.get("temperature_c"), "busy": is_busy}
            gpus_out.append(ge)
            for al in {x for raw in (mid, name) if (s := raw.strip().lower()) for x in (s, "gpu16" if s == "local" else ("local" if s == "gpu16" else s))}:
                lookup[(al, gidx)] = {**ge, "machine_id": mid, "machine_name": name, "machine_status": st}
        machines.append({"machine_id": mid, "name": name, "current": bool(m.get("current")), "status": st, "checked_at": probe.get("checked_at"), "gpu_total": len(gpus_out), "gpu_busy": busy_cnt, "gpu_count": len(gpus_out), "memory_used_gb": round(used_sum / 1024.0, 1), "memory_total_gb": round(tot_sum / 1024.0, 1), "avg_utilization_pct": round(util_sum / len(gpus_out), 1) if gpus_out else 0.0, "gpus": gpus_out})
    return True, machines, lookup


class BoardStateStore:
    def __init__(self, config: BoardConfig, systemd_discoverer: Callable[[], List[SystemdUnitInfo]] = discover_systemd_runs, disk_discoverer: Callable[[List[str]], List[str]] = discover_disk_runs, cockpit_fetcher: Callable[[str, float], Optional[Dict[str, Any]]] = _default_cockpit_fetcher, benchmark_store: Optional[BenchmarkStore] = None, summary_store: Optional[SummaryStore] = None, run_summary_store: Optional[RunSummaryStore] = None, harvest_manager: Optional[HarvestSubmitManager] = None, launcher_manager: Optional[LauncherManager] = None, clock: Callable[[], float] = time.time, late_receipts_fetcher: Optional[Callable[[str, str], List[Dict[str, Any]]]] = None) -> None:
        c = config
        self.config, self._clock, self._late_receipts_fetcher = c, clock, late_receipts_fetcher
        self._systemd_discoverer, self._disk_discoverer, self._cockpit_fetcher, self._lock = systemd_discoverer, disk_discoverer, cockpit_fetcher, threading.RLock()
        self._benchmarks = benchmark_store or BenchmarkStore(portfolio_dir=c.portfolio_dir, egguo_registry_path=c.egguo_registry_path, roots=list(dict.fromkeys([*c.roots, *(c.gen2_roots or ())])), cache_path=c.benchmark_cache_path, history_path=c.standings_history_path, proxy_url=c.kaggle_proxy_url, live_ttl_seconds=c.live_kaggle_ttl_seconds, active_ttl_seconds=c.active_kaggle_ttl_seconds, enable_live_kaggle=c.enable_live_kaggle, on_lb_refresh=lambda s, d, r: reconcile_lb_refresh(s, d, r, self), competition_memory_dir=c.competition_memory_dir, kaggle_owner=c.kaggle_owner, kaggle_pool_path=c.kaggle_pool_path, gen2_state_dir=c.gen2_state_dir, harvest_jobs_path=c.harvest_jobs_path, clock=clock)
        self._summaries = summary_store or SummaryStore(portfolio_dir=c.portfolio_dir, cache_path=c.summary_cache_path, proxy_url=c.kaggle_proxy_url, phanthy_api_url=c.phanthy_api_url, phanthy_api_key_path=c.phanthy_api_key_path, primary_model=c.summary_primary_model, fallback_model=c.summary_fallback_model, enable_auto=c.enable_auto_summary, clock=clock)
        self._run_summaries = run_summary_store or RunSummaryStore(cache_path=c.run_summary_cache_path, primary_url=c.run_summary_api_url, primary_model=c.run_summary_model, primary_env_path=c.run_summary_env_path, phanthy_api_url=c.phanthy_api_url, phanthy_api_key_path=c.phanthy_api_key_path, fallback_primary_model=c.summary_primary_model, fallback_secondary_model=c.summary_fallback_model, timeout_seconds=c.run_summary_timeout_seconds, clock=clock)
        self._harvest = harvest_manager or HarvestSubmitManager(jobs_path=c.harvest_jobs_path, staging_root=c.harvest_staging_dir, kaggle_python=c.kaggle_python, host_src_path=c.host_src_path, kaggle_owner=c.kaggle_owner, proxy_url=c.kaggle_proxy_url, on_job_scored=self._benchmarks.invalidate_live_competition, clock=clock, start_background=bool(c.harvest_jobs_path is not None), account_state_dir=(Path(c.gen2_state_dir) / "_kaggle-accounts") if c.gen2_state_dir else None)
        self._launcher = launcher_manager or LauncherManager(jobs_path=c.launcher_jobs_path, plans_path=c.launcher_plans_path, views_path=c.launcher_views_path, templates_path=c.launcher_templates_path, alerts_path=c.launcher_alerts_path, kaggle_pool_path=c.kaggle_pool_path, kaggle_repo_dir=c.kaggle_repo_dir, kaggle_tasks_dir=c.kaggle_tasks_dir, kaggle_output_root=c.kaggle_output_root, kaggle_memory_dir=c.competition_memory_dir or Path("/mnt/disk1/zengzhitao/rsi-lab/memory/competitions"), gen2_state_dir=c.gen2_state_dir or (Path.home() / ".local/state/gen2-host"), darvin_repo_dir=c.darvin_repo_dir or Path("/mnt/disk1/zengzhitao/darvin-rsi"), darvin_targets_manifest=c.darvin_targets_manifest, darvin_output_root=c.darvin_output_root, dr_health_url=c.dr_health_url, clock=clock)
        self._mlebench, self._bench_ledger, self._gen1_archive = MleBenchCatalog(source_dir=c.mlebench_source_dir, data_dir=c.mlebench_data_dir), BenchLedgerStore(ledger_path=c.bench_ledger_path), open_gen1_archive(c.gen1_archive_path)
        self._gen1_archive_meta, self._frozen_gen1_runs = dict(self._gen1_archive.meta), (list(self._gen1_archive.runs) if self._gen1_archive.frozen else None)
        self._discovered_by_id: Dict[str, DiscoveredRun] = dict(self._gen1_archive.discovered_by_id) if self._gen1_archive.frozen else {}
        self._sig_cache: Dict[str, Tuple[Tuple[Any, ...], Dict[str, Any]]] = {}
        self._last_systemd_at = self._last_disk_at = self._last_cockpit_at = self._last_gen2_at = self._last_lines_at = 0.0
        self._systemd_units, self._disk_run_dirs, self._cockpit_available, self._cockpit_machines, self._cockpit_gpu_lookup = [], [], False, [], {}
        self._gen2_generation, self._gen2_runs, self._darvin_line, self._rsi_research_line = 0, [], {}, {}

    def _effective_gen2_roots(self) -> List[str]:
        return list(dict.fromkeys([*(self.config.gen2_roots or ()), *self.config.roots]))

    def _refresh_gen2_locked(self, now: float) -> List[Dict[str, Any]]:
        if not self._gen2_runs or (now - self._last_gen2_at) >= self.config.disk_ttl_seconds:
            self._gen2_runs = load_gen2_runs(self._effective_gen2_roots(), state_dir=self.config.gen2_state_dir, now=now)
            self._last_gen2_at, self._gen2_generation = now, self._gen2_generation + 1
        return list(self._gen2_runs)

    def get_gen2_generation(self) -> int:
        with self._lock:
            self._refresh_gen2_locked(self._clock())
            return self._gen2_generation

    def get_gen2_runs_snapshot(self) -> List[Dict[str, Any]]:
        with self._lock:
            return self._refresh_gen2_locked(self._clock())

    def get_gen1_runs_for_experiments(self) -> Tuple[List[Dict[str, Any]], Dict[str, DiscoveredRun], Gen1ArchiveReader]:
        if self._gen1_archive.frozen:
            return [dict(r) for r in self._gen1_archive.runs], dict(self._gen1_archive.discovered_by_id), self._gen1_archive
        runs = self._build_all_summaries(self._clock(), include_cockpit=False)
        with self._lock:
            return runs, dict(self._discovered_by_id), self._gen1_archive

    def _refresh_lines_locked(self, now: float, gen2_runs: List[Dict[str, Any]]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        if not self._darvin_line or not self._rsi_research_line or (now - self._last_lines_at) >= self.config.disk_ttl_seconds:
            self._darvin_line = load_darvin_line(repo_dir=self.config.darvin_repo_dir, run_dirs=self.config.darvin_runs_dirs, gen2_runs=gen2_runs, now=now)
            self._rsi_research_line = load_rsi_research_line(research_dir=self.config.rsi_research_dir, now=now)
            self._last_lines_at = now
        return self._darvin_line, self._rsi_research_line

    def _refresh_discovery_locked(self, now: float) -> List[DiscoveredRun]:
        if self._frozen_gen1_runs is not None:
            return list(self._discovered_by_id.values())
        if not self._systemd_units or (now - self._last_systemd_at) >= self.config.systemd_ttl_seconds:
            self._systemd_units, self._last_systemd_at = self._systemd_discoverer(), now
        if not self._disk_run_dirs or (now - self._last_disk_at) >= self.config.disk_ttl_seconds:
            self._disk_run_dirs, self._last_disk_at = self._disk_discoverer(self.config.roots), now
        disc = discover_runs(self.config.roots, systemd_units=self._systemd_units, disk_run_dirs=self._disk_run_dirs)
        self._discovered_by_id = {d.run_id: d for d in disc}
        return disc

    def _refresh_cockpit_locked(self, now: float) -> None:
        if self._last_cockpit_at == 0.0 or (now - self._last_cockpit_at) >= self.config.cockpit_ttl_seconds:
            raw = self._cockpit_fetcher(self.config.cockpit_url, self.config.cockpit_timeout_seconds)
            self._cockpit_available, self._cockpit_machines, self._cockpit_gpu_lookup = _parse_cockpit_machines(raw)
            self._last_cockpit_at = now

    def _build_all_summaries(self, now: float, include_cockpit: bool = True) -> List[Dict[str, Any]]:
        with self._lock:
            if include_cockpit:
                self._refresh_cockpit_locked(now)
            if self._frozen_gen1_runs is not None:
                return [dict(r) for r in self._frozen_gen1_runs]
            disc, g_lkp = self._refresh_discovery_locked(now), dict(self._cockpit_gpu_lookup)
        out = []
        for d in disc:
            mtime = os.path.getmtime(d.run_dir) if os.path.exists(d.run_dir) else 0
            sig = (d.systemd_active, d.systemd_sub, d.systemd_pid, mtime)
            with self._lock:
                cached = self._sig_cache.get(d.run_id)
            if cached and cached[0] == sig and (now - float(cached[1].get("_parsed_at") or 0.0)) < 10.0:
                s = dict(cached[1])
            else:
                s = {**parse_run_summary(d, now=now), "_parsed_at": now}
                with self._lock:
                    self._sig_cache[d.run_id] = (sig, dict(s))
            s.pop("_parsed_at", None)
            if include_cockpit and isinstance(s.get("gpu_binding"), dict):
                for sl in s["gpu_binding"].get("slots") or ():
                    if g := g_lkp.get((str(sl.get("host") or "").lower(), int(sl.get("index", -1)))):
                        sl.update({k: g.get(k) for k in _GPU_STAT_KEYS})
            out.append(s)
        return out

    @staticmethod
    def _filter_by_window(runs: List[Dict[str, Any]], window: str, now: float, *, keep_active_and_critical: bool) -> List[Dict[str, Any]]:
        if (sec := _WINDOW_SECONDS.get(window)) is None:
            return list(runs)
        cutoff = now - sec
        return [r for r in runs if float(r.get("last_activity_epoch") or r.get("started_epoch") or 0.0) >= cutoff or (keep_active_and_critical and (r.get("effective_status") in _ACTIVE_STATUSES or any(a.get("severity") == "critical" for a in (r.get("anomalies") or ()))))]

    def get_health(self) -> Dict[str, Any]:
        now = self._clock()
        sums = self._build_all_summaries(now, include_cockpit=True)
        return {"ok": True, "generated_at": now, "run_count": len(sums), "active_count": sum(1 for r in sums if r.get("effective_status") in _ACTIVE_STATUSES), "cockpit_gpu_available": self._cockpit_available, "gen1_archive": dict(self._gen1_archive_meta)}

    def get_overview(self, window: str = "7d") -> Dict[str, Any]:
        now, nw = self._clock(), window if window in _WINDOW_SECONDS else "7d"
        all_runs = self._build_all_summaries(now, include_cockpit=True)
        vis = sorted(self._filter_by_window(all_runs, nw, now, keep_active_and_critical=True), key=lambda r: (0 if r.get("effective_status") in _ACTIVE_STATUSES else 1, -sum(1 for a in (r.get("anomalies") or ()) if a.get("severity") == "critical"), -sum(1 for a in (r.get("anomalies") or ()) if a.get("severity") == "warning"), -float(r.get("last_activity_epoch") or r.get("started_epoch") or 0.0), str(r.get("run_id") or "")))
        alerts = [{"run_id": r["run_id"], "run_name": r["name"], "batch": r["batch"], "competition": r["competition"], "effective_status": r["effective_status"], "last_activity_epoch": r.get("last_activity_epoch"), **a} for r in vis for a in (r.get("anomalies") or ())]
        active, gpu_alloc, waiters = [r for r in all_runs if r.get("effective_status") in _ACTIVE_STATUSES], set(), {}
        for r in active:
            gpu_alloc.update(f"{sl['host']}:{sl['index']}" for sl in ((r.get("gpu_binding") or {}).get("slots") or ()) if sl.get("host") is not None and sl.get("index") is not None)
            for w in r.get("gpu_waiters") or ():
                if jid := str(w.get("job_id") or ""):
                    waiters.setdefault(jid, {**w, "run_id": r.get("run_id"), "run_name": r.get("name"), "competition": r.get("competition")})
        if self.config.shared_gpu_sched_path and self.config.shared_gpu_sched_path.is_file():
            for w in parse_shared_gpu_waiters(str(self.config.shared_gpu_sched_path), now=now):
                if jid := str(w.get("job_id") or ""):
                    waiters.setdefault(jid, dict(w))
        gpu_waiters = sorted(waiters.values(), key=lambda x: (x.get("queued_epoch") or 0.0, str(x.get("job_id") or "")))
        with self._lock:
            gen2 = self._refresh_gen2_locked(now)
            dline, rline = self._refresh_lines_locked(now, gen2)
            raw_m, rdir_map = list(self._cockpit_machines), {rid: d.run_dir for rid, d in self._discovered_by_id.items()}
        leases = load_authoritative_gpu_leases(self.config.shared_gpu_sched_path, gen2_runs=gen2, now=now)
        hjobs, kact = self._harvest.list_jobs(limit=None), aggregate_kaggle_competition_activity(all_runs, gen2)
        bms, stands, ssync = self._benchmarks.build_benchmarks(all_runs, _ACTIVE_STATUSES, harvest_jobs=hjobs, gen2_runs=gen2, kaggle_activity=kact)
        alerts.extend(detect_deadline_selection_anomalies(bms, now=now))
        alerts.sort(key=lambda al: (0 if al.get("severity") == "critical" else 1, 0 if al.get("effective_status") in _ACTIVE_STATUSES or al.get("effective_status") == "deadline_alert" else 1, -float(al.get("last_activity_epoch") or 0.0), str(al.get("run_id") or "")))
        live_al = [a for a in alerts if a.get("effective_status") in _ACTIVE_STATUSES or a.get("code") != "RUN_FAILED"]
        csums, sstat = self._summaries.get_snapshot(stands, all_runs, rdir_map)
        cgroups = self._benchmarks.build_curated_groups(bms, all_runs, now=now, competition_memory_dir=self.config.competition_memory_dir, gen2_runs=gen2, kaggle_activity=kact)
        return {"generated_at": now, "window": nw, "cockpit_gpu_available": self._cockpit_available, "gen1_archive": dict(self._gen1_archive_meta), "summary": {"active_count": len(active), "gen1_running_count": sum(1 for r in all_runs if r.get("effective_status") in GEN1_LIVE_RUNNING_STATUSES), "gen1_crashed_count": sum(1 for r in all_runs if r.get("effective_status") == "crashed"), "gen2_active_count": sum(1 for r in gen2 if r.get("effective_status") == "running"), "gen2_crashed_count": sum(1 for r in gen2 if r.get("effective_status") == "crashed"), **compute_unified_running_summary(all_runs, gen2, kaggle_activity=kact), "gen2_total_count": len(gen2), "critical_count": sum(1 for a in alerts if a.get("severity") == "critical"), "warning_count": sum(1 for a in alerts if a.get("severity") == "warning"), "live_critical_count": sum(1 for a in live_al if a.get("severity") == "critical"), "live_warning_count": sum(1 for a in live_al if a.get("severity") == "warning"), "historical_failed_count": len(alerts) - len(live_al), "total_discovered": len(all_runs), "visible_count": len(vis), "active_requests": sum(int(r.get("model_requests") or 0) for r in active), "active_cost_usd": round(sum(float(r.get("cost_usd") or 0.0) for r in active if r.get("cost_usd") is not None), 4), "gpu_allocations": sorted(gpu_alloc), "gpu_waiters_count": len(gpu_waiters), "gpu_leases_count": leases.get("active_count", 0)}, "alerts": alerts, "runs": vis, "gen2_runs": gen2, "gpu_machines": enrich_gpu_machines_with_leases(raw_m, leases, gen2), "gpu_waiters": gpu_waiters, "gpu_leases": leases, "benchmarks": bms, "standings": stands, "curated_groups": cgroups, "standings_history": self._benchmarks.get_standings_history(limit_days=60), "harvest_queue": self._benchmarks.build_harvest_queue(bms, all_runs, now, harvest_jobs=hjobs), "harvest_submit_enabled": self._harvest.is_enabled(), "harvest_jobs": hjobs[:30], "benchmark_sync": ssync, "delivery_guard": build_unified_delivery_guard(bms, gen2, now=now), "lines": {"darvin": dline, "rsi_research": rline}, "summaries": csums, "summary_status": sstat}

    def get_lines(self) -> Dict[str, Any]:
        now = self._clock()
        all_runs = self._build_all_summaries(now, include_cockpit=False)
        with self._lock:
            gen2 = self._refresh_gen2_locked(now)
            dline, rline = self._refresh_lines_locked(now, gen2)
        bms, _, _ = self._benchmarks.build_benchmarks(all_runs, _ACTIVE_STATUSES, gen2_runs=gen2)
        leases = load_authoritative_gpu_leases(self.config.shared_gpu_sched_path, gen2_runs=gen2, now=now)
        return {"generated_at": now, "gen2_runs": gen2, "darvin": dline, "rsi_research": rline, "delivery_guard": build_unified_delivery_guard(bms, gen2, now=now), "gpu_leases": leases}

    def _cached_gen2_run_dir(self, run_id: str) -> Optional[Path]:
        if not run_id:
            return None
        with self._lock:
            return next((Path(str(r["run_dir"])) for r in self._refresh_gen2_locked(self._clock()) if r.get("run_id") == run_id and r.get("run_dir")), None)

    def get_gen2_notes(self, run_id: str) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
        return read_gen2_notes(run_id, self._effective_gen2_roots(), state_dir=self.config.gen2_state_dir, known_run_dir=self._cached_gen2_run_dir(run_id))

    def get_gen2_bundle(self, run_id: str) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
        return inspect_gen2_run_bundle(run_id, self._effective_gen2_roots(), state_dir=self.config.gen2_state_dir, known_run_dir=self._cached_gen2_run_dir(run_id))

    def get_gen2_bundle_file(self, run_id: str, section_id: str, rel_path: str) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
        return read_gen2_run_bundle_file(run_id, section_id, rel_path, self._effective_gen2_roots(), state_dir=self.config.gen2_state_dir, known_run_dir=self._cached_gen2_run_dir(run_id))

    def _allowed_summary_roots(self) -> List[Path]:
        out: List[Path] = []
        for p in (*self._effective_gen2_roots(), self.config.darvin_output_root, self.config.kaggle_output_root):
            if p:
                with contextlib.suppress(OSError):
                    if (rp := Path(str(p)).resolve()) not in out:
                        out.append(rp)
        return out

    def _resolve_ai_run_dir(self, run_id: str) -> Tuple[Optional[Path], Optional[Dict[str, Any]]]:
        if not validate_run_id(run_id):
            return None, None
        roots = self._allowed_summary_roots()
        for r in self.get_gen2_runs_snapshot():
            if r.get("run_id") == run_id and r.get("run_dir") and (p := Path(str(r["run_dir"])).resolve()).is_dir() and any(p == rt or p.is_relative_to(rt) for rt in roots):
                return p, r
        return next(((cand.resolve(), None) for rt in roots if (cand := rt / run_id).is_dir() and not cand.is_symlink()), (None, None))

    def get_run_ai_summary(self, run_id: str) -> Tuple[Optional[Dict[str, Any]], Optional[str], int]:
        if not validate_run_id(run_id):
            return None, "invalid_run_id", 400
        rdir, _ = self._resolve_ai_run_dir(run_id)
        return (self._run_summaries.get_cached_run_summary(run_id, rdir), None, 200) if rdir else (None, "run_not_found", 404)

    def generate_run_ai_summary(self, run_id: str, *, refresh: bool = False) -> Tuple[Optional[Dict[str, Any]], Optional[str], int]:
        if not validate_run_id(run_id):
            return None, "invalid_run_id", 400
        rdir, meta = self._resolve_ai_run_dir(run_id)
        return self._run_summaries.generate_run_summary(run_id, rdir, run_meta=meta, refresh=refresh) if rdir else (None, "run_not_found", 404)

    def generate_overview_running_ai_summary(self, *, refresh: bool = False) -> Tuple[Optional[Dict[str, Any]], Optional[str], int]:
        roots = self._allowed_summary_roots()
        active = [(r, p) for r in self.get_gen2_runs_snapshot() if r.get("effective_status") == "running" and r.get("run_id") and r.get("run_dir") and (p := Path(str(r["run_dir"])).resolve()).is_dir() and any(p.is_relative_to(rt) for rt in roots)]
        return self._run_summaries.generate_overview_running_summary(active, refresh=refresh)

    def get_competition_summary(self, competition: str, refresh: bool = False) -> Optional[Dict[str, Any]]:
        now = self._clock()
        all_runs = self._build_all_summaries(now, include_cockpit=False)
        with self._lock:
            gen2, rmap = self._refresh_gen2_locked(now), {rid: d.run_dir for rid, d in self._discovered_by_id.items()}
        kact = aggregate_kaggle_competition_activity(all_runs, gen2)
        bms, stands, _ = self._benchmarks.build_benchmarks(all_runs, _ACTIVE_STATUSES, gen2_runs=gen2, kaggle_activity=kact)
        cgroups = self._benchmarks.build_curated_groups(bms, all_runs, now=now, competition_memory_dir=self.config.competition_memory_dir, gen2_runs=gen2, kaggle_activity=kact)
        known, merged = {s["competition"] for s in stands if isinstance(s, dict) and s.get("competition")}, list(stands)
        for cg in cgroups:
            for it in cg.get("items") or ():
                if (c := it.get("competition")) and c not in known:
                    known.add(c)
                    merged.append(it)
        return self._summaries.request_summary(competition, standings=merged, all_runs=all_runs, run_dir_map=rmap, force=refresh)

    def get_run_detail(self, run_id: str) -> Optional[Dict[str, Any]]:
        now = self._clock()
        sums = self._build_all_summaries(now, include_cockpit=True)
        if (summary := next((r for r in sums if r.get("run_id") == run_id), None)) is None:
            return None
        with self._lock:
            disc = self._discovered_by_id.get(run_id)
        det, arch_err = self._gen1_archive.get_run_detail(run_id, summary) if self._gen1_archive.frozen else (None, None)
        if det is None:
            if disc is not None and os.path.isdir(disc.run_dir):
                det = parse_run_detail(disc, summary=summary, cost_tail_bytes=self.config.cost_tail_bytes, native_tail_bytes=self.config.native_events_tail_bytes)
                if arch_err:
                    det.update({"archive_fallback": True, "archive_warning": f"一代归档详情不可用（{arch_err}），已按需回退原始目录"})
            elif self._gen1_archive.frozen:
                det = {"run": dict(summary), "config_meta": {k: summary.get(k) for k in ("profile", "condition", "u_enabled", "metric_name", "metric_mode", "chosen_candidate_id")}, "shared_board": None, "exploration_health": summary.get("exploration_health"), "research_reports": list(summary.get("research_reports") or []), "routing_summary": summary.get("routing_tail"), "tasks": [], "candidates": [], "score_series": [], "public_submissions": [], "decisions": [], "recent_http_errors": [], "available_logs": [], "archive_fallback": True, "archive_warning": f"一代归档详情不可用（{arch_err or 'detail_missing'}）且原始目录不可达，仅展示归档摘要"}
            else:
                return None
        gen2 = self.get_gen2_runs_snapshot()
        bms, _, _ = self._benchmarks.build_benchmarks(sums, _ACTIVE_STATUSES, gen2_runs=gen2, kaggle_activity=aggregate_kaggle_competition_activity(sums, gen2))
        comp = str(summary.get("competition") or "")
        det.update({"benchmark": bms.get(comp), "generated_at": now})
        if summary.get("is_mlebench") or self._mlebench.get_task_meta(comp) is not None:
            det["mlebench_meta"] = self._mlebench.get_task_meta(comp)
        return det

    def _lookup_gen1_disc(self, run_id: str) -> Optional[DiscoveredRun]:
        with self._lock:
            if not self._discovered_by_id:
                self._refresh_discovery_locked(self._clock())
            return self._discovered_by_id.get(run_id)

    def get_run_logs(self, run_id: str, source: str = "events", tail: int = 120) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
        if self._gen1_archive.frozen:
            if not any(r.get("run_id") == run_id for r in (self._frozen_gen1_runs or ())):
                return None, "run_not_found"
            archived, arch_err = self._gen1_archive.get_run_logs(run_id, source=source, tail=tail)
            if arch_err == "invalid_log_source" or archived is not None:
                return archived, arch_err
            if (disc := self._discovered_by_id.get(run_id)) and os.path.isdir(disc.run_dir):
                data, err = read_log_tail(disc, source=source, tail=tail)
                return ({**data, "archive_fallback": True, "archive_warning": f"一代归档日志不可用（{arch_err}），已按需回退原始目录"}, err) if (data and not err) else (data, err)
            return {"run_id": run_id, "source": source, "path_label": "", "total_bytes": 0, "lines": [], "archive_fallback": True, "archive_warning": f"一代归档日志不可用（{arch_err}）且原始目录不可达"}, None
        return (None, "run_not_found") if (disc := self._lookup_gen1_disc(run_id)) is None else read_log_tail(disc, source=source, tail=tail)

    def get_run_research_report(self, run_id: str, filename: str) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
        if self._gen1_archive.frozen:
            if not any(r.get("run_id") == run_id for r in (self._frozen_gen1_runs or ())):
                return None, "run_not_found"
            archived, arch_err = self._gen1_archive.get_run_research_report(run_id, filename)
            if arch_err == "invalid_research_filename" or archived is not None:
                return archived, arch_err
            disc = self._discovered_by_id.get(run_id)
            return read_research_report(disc, filename) if (disc and os.path.isdir(disc.run_dir)) else (None, arch_err or "report_not_found")
        return (None, "run_not_found") if (disc := self._lookup_gen1_disc(run_id)) is None else read_research_report(disc, filename)

    def get_harvest_jobs(self) -> Dict[str, Any]:
        return {"generated_at": self._clock(), "submit_enabled": self._harvest.is_enabled(), "jobs": self._harvest.list_jobs()}

    def _launcher_ctx(self, refresh_machines: bool = False) -> Tuple[List[Dict[str, Any]], bool, List[Dict[str, Any]]]:
        now = self._clock()
        with self._lock:
            if refresh_machines:
                self._last_cockpit_at = 0.0
            self._refresh_cockpit_locked(now)
            return list(self._cockpit_machines), bool(self._cockpit_available), self._refresh_gen2_locked(now)

    def get_launcher_catalog(self, refresh_machines: bool = False) -> Dict[str, Any]:
        m, cok, g2 = self._launcher_ctx(refresh_machines=refresh_machines)
        return self._launcher.get_catalog(machines=m, cockpit_available=cok, gen2_runs=g2, probe_dr=refresh_machines)

    def preflight_launcher(self, payload: Dict[str, Any]) -> Tuple[Optional[Dict[str, Any]], Optional[str], int]:
        m, cok, g2 = self._launcher_ctx()
        return self._launcher.preflight(payload, machines=m, cockpit_available=cok, gen2_runs=g2)

    def start_launcher(self, payload: Dict[str, Any]) -> Tuple[Optional[Dict[str, Any]], Optional[str], int]:
        m, cok, g2 = self._launcher_ctx()
        return self._launcher.start_run(payload, machines=m, cockpit_available=cok, gen2_runs=g2)

    def get_launcher_jobs(self) -> Dict[str, Any]:
        return self._launcher.get_jobs(gen2_runs=self.get_gen2_runs_snapshot())

    def send_launcher_note(self, *, run_id: str, text: str, sender: str = "owner") -> Tuple[Optional[Dict[str, Any]], Optional[str], int]:
        return self._launcher.send_note(run_id=run_id, text=text, sender=sender, gen2_runs=self.get_gen2_runs_snapshot())

    def stop_launcher_run(self, *, run_id: str, confirm: bool, reason: str = "owner_board_stop") -> Tuple[Optional[Dict[str, Any]], Optional[str], int]:
        return self._launcher.stop_run(run_id=run_id, confirm=confirm, reason=reason, gen2_runs=self.get_gen2_runs_snapshot())

    def submit_harvest(self, *, competition: str, run_id: str, candidate_id: Optional[str] = None, retry: bool = False) -> Tuple[Optional[Dict[str, Any]], Optional[str], int]:
        now = self._clock()
        all_runs, gen2 = self._build_all_summaries(now, include_cockpit=False), self.get_gen2_runs_snapshot()
        bms, _, _ = self._benchmarks.build_benchmarks(all_runs, _ACTIVE_STATUSES, gen2_runs=gen2)
        hq = self._benchmarks.build_harvest_queue(bms, all_runs, now, harvest_jobs=self._harvest.list_jobs(limit=None))
        tpath = os.path.join(str(self.config.competition_memory_dir or "/mnt/disk1/zengzhitao/rsi-lab/memory/competitions"), competition, "TREE.md") if competition else None
        return self._harvest.enqueue_from_harvest(competition=competition, run_id=run_id, candidate_id=candidate_id, harvest_queue=hq, benchmarks=bms, retry=retry, tree_path=tpath)

    def get_evolution(self, window: str = "all") -> Dict[str, Any]:
        now, nw = self._clock(), window if window in _WINDOW_SECONDS else "all"
        all_runs = self._build_all_summaries(now, include_cockpit=False)
        with self._lock:
            gen2 = self._refresh_gen2_locked(now)
            dline, rline = self._refresh_lines_locked(now, gen2)
        bms, _, _ = self._benchmarks.build_benchmarks(all_runs, _ACTIVE_STATUSES, gen2_runs=gen2)
        rep, dboards = build_evolution_report(self._filter_by_window(all_runs, nw, now, keep_active_and_critical=False), bms, window=nw), (dline.get("boards") or ())
        return {**rep, "gen2_runs": gen2, "generated_at": now, "lines_summary": {"kaggle_board_count": sum(1 for b in bms.values() if isinstance(b, dict) and b.get("group") == "board"), "kaggle_gen1_runs": len(all_runs), "gen2_runs_total": len(gen2), "gen2_runs_active": sum(1 for r in gen2 if r.get("effective_status") == "running"), "darvin_boards": dline.get("board_count", 0), "darvin_jobs": sum(int(b.get("job_count") or 0) for b in dboards), "darvin_succeeded": sum(int(b.get("succeeded_jobs") or 0) for b in dboards), "rsi_research_campaigns": rline.get("campaign_count", 0), "rsi_firewall": rline.get("firewall")}}

    def get_mlebench(self) -> Dict[str, Any]:
        now, (recs, meta) = self._clock(), self._bench_ledger.load()
        return build_mlebench_report(all_runs=self._build_all_summaries(now, include_cockpit=True), catalog=self._mlebench, roots=self.config.roots, now=now, ledger_records=recs, ledger_meta=meta)

    def get_bench_ledger(self, *, benchmark: Optional[str] = None, purity: Optional[str] = None, campaign: Optional[str] = None, q: Optional[str] = None) -> Dict[str, Any]:
        now, (recs, meta) = self._clock(), self._bench_ledger.load()
        return build_bench_ledger_report(ledger_records=recs, ledger_meta=meta, all_runs=self._build_all_summaries(now, include_cockpit=False), known_mle_slugs=self._mlebench.all_known_slugs(), now=now, benchmark=benchmark, purity=purity, campaign=campaign, q=q)

    def get_compare(self, window: str = "all") -> Dict[str, Any]:
        now, nw = self._clock(), window if window in _WINDOW_SECONDS else "all"
        all_runs, gen2 = self._build_all_summaries(now, include_cockpit=False), self.get_gen2_runs_snapshot()
        comps, kact = group_runs_by_competition(self._filter_by_window(all_runs, nw, now, keep_active_and_critical=False)), aggregate_kaggle_competition_activity(all_runs, gen2)
        bms, stands, ssync = self._benchmarks.build_benchmarks(all_runs, _ACTIVE_STATUSES, gen2_runs=gen2, kaggle_activity=kact)
        for c in comps:
            c["benchmark"] = bms.get(str(c.get("competition") or ""))
        cgroups = self._benchmarks.build_curated_groups(bms, all_runs, now=now, competition_memory_dir=self.config.competition_memory_dir, gen2_runs=gen2, kaggle_activity=kact)
        return {"generated_at": now, "window": nw, "competitions": comps, "standings": stands, "benchmark_sync": ssync, "curated_groups": cgroups}
