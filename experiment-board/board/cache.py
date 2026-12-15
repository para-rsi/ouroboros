"""In-memory mtime/size-cached store with TTL refresh for discovery and Cockpit GPU."""

from __future__ import annotations

import json
import os
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from board.anomalies import detect_anomalies, detect_deadline_selection_anomalies
from board.bench_ledger import BenchLedgerStore, build_bench_ledger_report
from board.benchmarks import (
    BenchmarkStore,
    aggregate_kaggle_competition_activity,
    compute_unified_running_summary,
)
from board.bundle_inspector import (
    inspect_gen2_run_bundle,
    inspect_launcher_bundle,
    read_gen2_run_bundle_file,
    read_launcher_bundle_file,
)
from board.config import BoardConfig
from board.evolution import build_evolution_report
from board.gen1_archive import Gen1ArchiveReader, open_gen1_archive
from board.gen2 import load_gen2_runs, read_gen2_notes
from board.harvest import HarvestSubmitManager
from board.launcher import LauncherManager
from board.late_writeback import reconcile_lb_refresh
from board.lines import (
    build_unified_delivery_guard,
    enrich_gpu_machines_with_leases,
    load_authoritative_gpu_leases,
    load_darvin_line,
    load_rsi_research_line,
)
from board.mlebench import MleBenchCatalog, build_mlebench_report
from board.run_summaries import RunSummaryStore, validate_run_id
from board.summaries import SummaryStore
from board.discovery import (
    DiscoveredRun,
    SystemdUnitInfo,
    discover_disk_runs,
    discover_runs,
    discover_systemd_runs,
)
from board.grouping import group_runs_by_competition
from board.parser import (
    compute_effective_status,
    compute_last_activity_epoch,
    compute_summary_signature,
    parse_run_detail,
    parse_run_summary,
    parse_shared_gpu_waiters,
    read_json_safe,
    read_log_tail,
    read_research_report,
)

GEN1_ACTIVE_OR_CRASHED_STATUSES = frozenset({"running", "closeout", "crashed"})
GEN1_LIVE_RUNNING_STATUSES = frozenset({"running", "closeout"})
_ACTIVE_STATUSES = set(GEN1_ACTIVE_OR_CRASHED_STATUSES)
_WINDOW_SECONDS = {
    "7d": 7 * 86400,
    "30d": 30 * 86400,
    "all": None,
}


def _default_cockpit_fetcher(cockpit_url: str, timeout: float) -> Optional[Dict[str, Any]]:
    url = f"{cockpit_url.rstrip('/')}/api/simple/machines"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    req = urllib.request.Request(url, method="GET", headers={"Accept": "application/json"})
    try:
        with opener.open(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError, ValueError):
        return None


def _host_aliases(label: str) -> List[str]:
    low = (label or "").strip().lower()
    if low in {"gpu16", "local"}:
        return ["gpu16", "local"]
    return [low] if low else []


def _parse_cockpit_machines(
    payload: Optional[Dict[str, Any]],
) -> Tuple[bool, List[Dict[str, Any]], Dict[Tuple[str, int], Dict[str, Any]]]:
    if not isinstance(payload, dict) or not isinstance(payload.get("machines"), list):
        return False, [], {}

    machines_out: List[Dict[str, Any]] = []
    gpu_lookup: Dict[Tuple[str, int], Dict[str, Any]] = {}

    for m in payload["machines"]:
        if not isinstance(m, dict):
            continue
        mid = str(m.get("machine_id") or "").strip().lower()
        name = str(m.get("name") or mid or "?").strip()
        probe = m.get("last_probe") if isinstance(m.get("last_probe"), dict) else {}
        gpus = probe.get("gpus") if isinstance(probe.get("gpus"), list) else []

        total_used_mb = 0.0
        total_mem_mb = 0.0
        busy_count = 0
        util_sum = 0.0
        gpu_items: List[Dict[str, Any]] = []

        for pos, g in enumerate(gpus):
            if not isinstance(g, dict):
                continue
            idx = g.get("index")
            g_idx = int(idx) if isinstance(idx, int) else pos
            used_mb = float(g.get("memory_used_mb") or 0.0)
            total_mb = float(g.get("memory_total_mb") or 0.0)
            util_pct = float(g.get("utilization_pct") or 0.0)
            procs = g.get("processes") or []
            is_busy = bool(procs) or used_mb >= 2048.0
            if is_busy:
                busy_count += 1
            total_used_mb += used_mb
            total_mem_mb += total_mb
            util_sum += util_pct

            g_entry = {
                "index": g_idx,
                "name": g.get("name"),
                "memory_used_mb": round(used_mb, 1),
                "memory_total_mb": round(total_mb, 1),
                "utilization_pct": round(util_pct, 1),
                "temperature_c": g.get("temperature_c"),
                "busy": is_busy,
            }
            gpu_items.append(g_entry)

            for alias in set(_host_aliases(mid) + _host_aliases(name)):
                gpu_lookup[(alias, g_idx)] = g_entry

        machines_out.append(
            {
                "machine_id": mid,
                "name": name,
                "current": bool(m.get("current")),
                "status": probe.get("status") or "unknown",
                "checked_at": probe.get("checked_at"),
                "gpu_total": len(gpu_items),
                "gpu_busy": busy_count,
                "memory_used_gb": round(total_used_mb / 1024.0, 1),
                "memory_total_gb": round(total_mem_mb / 1024.0, 1),
                "avg_utilization_pct": round(util_sum / len(gpu_items), 1) if gpu_items else 0.0,
                "gpus": gpu_items,
            }
        )

    return True, machines_out, gpu_lookup


class BoardStateStore:
    """Thread-safe cache over discovered RSI runs and optional Cockpit GPU status."""

    def __init__(
        self,
        config: BoardConfig,
        systemd_discoverer: Callable[[], List[SystemdUnitInfo]] = discover_systemd_runs,
        disk_discoverer: Callable[[List[str]], List[str]] = discover_disk_runs,
        cockpit_fetcher: Callable[[str, float], Optional[Dict[str, Any]]] = _default_cockpit_fetcher,
        benchmark_store: Optional[BenchmarkStore] = None,
        summary_store: Optional[SummaryStore] = None,
        run_summary_store: Optional[RunSummaryStore] = None,
        harvest_manager: Optional[HarvestSubmitManager] = None,
        launcher_manager: Optional[LauncherManager] = None,
        clock: Callable[[], float] = time.time, late_receipts_fetcher: Optional[Callable[[str, str], List[Dict[str, Any]]]] = None,
    ) -> None:
        self.config = config
        self._late_receipts_fetcher = late_receipts_fetcher
        self._systemd_discoverer = systemd_discoverer
        self._disk_discoverer = disk_discoverer
        self._cockpit_fetcher = cockpit_fetcher
        self._clock = clock
        self._lock = threading.RLock()
        self._benchmarks = benchmark_store or BenchmarkStore(
            portfolio_dir=config.portfolio_dir,
            egguo_registry_path=config.egguo_registry_path,
            roots=self._benchmark_roots(),
            cache_path=config.benchmark_cache_path,
            history_path=config.standings_history_path,
            proxy_url=config.kaggle_proxy_url,
            live_ttl_seconds=config.live_kaggle_ttl_seconds,
            active_ttl_seconds=config.active_kaggle_ttl_seconds,
            enable_live_kaggle=config.enable_live_kaggle,
            on_lb_refresh=lambda s, d, r: reconcile_lb_refresh(s, d, r, self),
            competition_memory_dir=config.competition_memory_dir,
            kaggle_owner=config.kaggle_owner,
            kaggle_pool_path=getattr(config, "kaggle_pool_path", None),
            gen2_state_dir=getattr(config, "gen2_state_dir", None),
            harvest_jobs_path=config.harvest_jobs_path,
            clock=clock,
        )
        self._summaries = summary_store or SummaryStore(
            portfolio_dir=config.portfolio_dir,
            cache_path=config.summary_cache_path,
            proxy_url=config.kaggle_proxy_url,
            phanthy_api_url=config.phanthy_api_url,
            phanthy_api_key_path=config.phanthy_api_key_path,
            primary_model=config.summary_primary_model,
            fallback_model=config.summary_fallback_model,
            enable_auto=config.enable_auto_summary,
            clock=clock,
        )
        self._run_summaries = run_summary_store or RunSummaryStore(
            cache_path=getattr(config, "run_summary_cache_path", None),
            primary_url=getattr(config, "run_summary_api_url", None),
            primary_model=getattr(config, "run_summary_model", None),
            primary_env_path=getattr(config, "run_summary_env_path", None),
            phanthy_api_url=config.phanthy_api_url,
            phanthy_api_key_path=config.phanthy_api_key_path,
            fallback_primary_model=config.summary_primary_model,
            fallback_secondary_model=config.summary_fallback_model,
            timeout_seconds=getattr(config, "run_summary_timeout_seconds", 25.0),
            clock=clock,
        )
        self._harvest = harvest_manager or HarvestSubmitManager(
            jobs_path=config.harvest_jobs_path,
            staging_root=config.harvest_staging_dir,
            kaggle_python=config.kaggle_python,
            host_src_path=config.host_src_path,
            kaggle_owner=config.kaggle_owner,
            proxy_url=config.kaggle_proxy_url,
            on_job_scored=self._benchmarks.invalidate_live_competition,
            clock=clock,
            start_background=bool(config.harvest_jobs_path is not None),
            account_state_dir=(
                (Path(config.gen2_state_dir) / "_kaggle-accounts")
                if getattr(config, "gen2_state_dir", None)
                else None
            ),
        )
        self._launcher = launcher_manager or LauncherManager(
            jobs_path=getattr(config, "launcher_jobs_path", None),
            plans_path=getattr(config, "launcher_plans_path", None),
            views_path=getattr(config, "launcher_views_path", None),
            templates_path=getattr(config, "launcher_templates_path", None),
            alerts_path=getattr(config, "launcher_alerts_path", None),
            kaggle_pool_path=getattr(config, "kaggle_pool_path", None),
            kaggle_repo_dir=getattr(config, "kaggle_repo_dir", Path("/mnt/disk1/zengzhitao/rsi-lab/rsi-system-agent")),
            kaggle_tasks_dir=getattr(config, "kaggle_tasks_dir", Path.home() / ".local/state/gen2-tasks"),
            kaggle_output_root=getattr(config, "kaggle_output_root", Path("/mnt/zt/disk4/rsi-competition-20261126")),
            kaggle_memory_dir=getattr(config, "competition_memory_dir", None) or Path("/mnt/disk1/zengzhitao/rsi-lab/memory/competitions"),
            gen2_state_dir=getattr(config, "gen2_state_dir", None) or (Path.home() / ".local/state/gen2-host"),
            darvin_repo_dir=getattr(config, "darvin_repo_dir", None) or Path("/mnt/disk1/zengzhitao/darvin-rsi"),
            darvin_targets_manifest=getattr(config, "darvin_targets_manifest", None),
            darvin_output_root=getattr(config, "darvin_output_root", Path("/mnt/zt/disk4/darvin-rsi")),
            dr_health_url=getattr(config, "dr_health_url", "http://127.0.0.1:18795/health"),
            clock=clock,
        )
        self._mlebench = MleBenchCatalog(
            source_dir=config.mlebench_source_dir,
            data_dir=config.mlebench_data_dir,
        )
        self._bench_ledger = BenchLedgerStore(ledger_path=config.bench_ledger_path)

        self._last_systemd_at: float = 0.0
        self._systemd_units: List[SystemdUnitInfo] = []

        self._last_disk_at: float = 0.0
        self._disk_run_dirs: List[str] = []

        self._gen1_archive: Gen1ArchiveReader = open_gen1_archive(
            getattr(config, "gen1_archive_path", None)
        )
        self._gen1_archive_meta: Dict[str, Any] = dict(self._gen1_archive.meta)
        if self._gen1_archive.frozen:
            self._frozen_gen1_runs: Optional[List[Dict[str, Any]]] = list(self._gen1_archive.runs)
            self._discovered_by_id: Dict[str, DiscoveredRun] = dict(self._gen1_archive.discovered_by_id)
        else:
            self._frozen_gen1_runs = None
            self._discovered_by_id = {}
        self._sig_cache: Dict[str, Tuple[Tuple[Any, ...], Dict[str, Any]]] = {}

        self._last_cockpit_at: float = 0.0
        self._cockpit_available: bool = False
        self._cockpit_machines: List[Dict[str, Any]] = []
        self._cockpit_gpu_lookup: Dict[Tuple[str, int], Dict[str, Any]] = {}

        self._last_gen2_at: float = 0.0
        self._gen2_generation: int = 0
        self._gen2_runs: List[Dict[str, Any]] = []
        self._last_lines_at: float = 0.0
        self._darvin_line: Dict[str, Any] = {}
        self._rsi_research_line: Dict[str, Any] = {}

    def _benchmark_roots(self) -> List[str]:
        out: List[str] = []
        for r in list(self.config.roots or []) + list(getattr(self.config, "gen2_roots", []) or []):
            if r and r not in out:
                out.append(r)
        return out

    def _effective_gen2_roots(self) -> List[str]:
        gen2_only = [r for r in (getattr(self.config, "gen2_roots", []) or []) if r]
        raw = gen2_only if gen2_only else list(self.config.roots or [])
        out: List[str] = []
        for r in raw:
            if r and r not in out:
                out.append(r)
        return out

    def _refresh_gen2_locked(self, now: float) -> List[Dict[str, Any]]:
        if (now - self._last_gen2_at) >= self.config.disk_ttl_seconds or self._last_gen2_at == 0.0:
            self._gen2_runs = load_gen2_runs(
                self._effective_gen2_roots(),
                state_dir=getattr(self.config, "gen2_state_dir", None),
                now=now,
            )
            self._last_gen2_at = now
            self._gen2_generation += 1
        return list(self._gen2_runs)

    def get_gen2_generation(self) -> int:
        with self._lock:
            return self._gen2_generation

    def get_gen2_runs_snapshot(self) -> List[Dict[str, Any]]:
        """Return cached canonical Gen 2 run records shared across Overview/Lines/Experiments."""
        now = self._clock()
        with self._lock:
            return self._refresh_gen2_locked(now)

    def get_gen1_runs_for_experiments(
        self,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, DiscoveredRun], Gen1ArchiveReader]:
        """Return canonical Gen 1 runs, discovered map, and archive reader for Experiments."""
        if self._gen1_archive.frozen:
            return (
                [dict(r) for r in self._gen1_archive.runs],
                dict(self._gen1_archive.discovered_by_id),
                self._gen1_archive,
            )
        now = self._clock()
        all_runs = self._build_all_summaries(now, include_cockpit=False)
        with self._lock:
            disc_map = dict(self._discovered_by_id)
        return all_runs, disc_map, self._gen1_archive

    def _refresh_lines_locked(self, now: float, gen2_runs: List[Dict[str, Any]]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        if (now - self._last_lines_at) >= self.config.disk_ttl_seconds or self._last_lines_at == 0.0:
            self._darvin_line = load_darvin_line(
                repo_dir=getattr(self.config, "darvin_repo_dir", None),
                run_dirs=list(getattr(self.config, "darvin_runs_dirs", []) or []),
                gen2_runs=gen2_runs,
                now=now,
            )
            self._rsi_research_line = load_rsi_research_line(
                research_dir=getattr(self.config, "rsi_research_dir", None),
                now=now,
            )
            self._last_lines_at = now
        return dict(self._darvin_line), dict(self._rsi_research_line)

    def _refresh_discovery_locked(self, now: float) -> List[DiscoveredRun]:
        if self._frozen_gen1_runs is not None:
            return list(self._discovered_by_id.values())
        changed = False
        if (now - self._last_systemd_at) >= self.config.systemd_ttl_seconds or self._last_systemd_at == 0.0:
            self._systemd_units = self._systemd_discoverer()
            self._last_systemd_at = now
            changed = True

        if (now - self._last_disk_at) >= self.config.disk_ttl_seconds or self._last_disk_at == 0.0:
            self._disk_run_dirs = self._disk_discoverer(self.config.roots)
            self._last_disk_at = now
            changed = True

        if changed or not self._discovered_by_id:
            runs = discover_runs(
                self.config.roots,
                systemd_units=self._systemd_units,
                disk_run_dirs=self._disk_run_dirs,
            )
            self._discovered_by_id = {r.run_id: r for r in runs}
            # Prune removed runs from signature cache
            live_real_dirs = {r.run_dir for r in runs}
            for real_dir in list(self._sig_cache.keys()):
                if real_dir not in live_real_dirs:
                    del self._sig_cache[real_dir]

        return list(self._discovered_by_id.values())

    def _refresh_cockpit_locked(self, now: float) -> None:
        if (now - self._last_cockpit_at) < self.config.cockpit_ttl_seconds and self._last_cockpit_at > 0.0:
            return
        payload = self._cockpit_fetcher(
            self.config.cockpit_url,
            self.config.cockpit_timeout_seconds,
        )
        ok, machines, lookup = _parse_cockpit_machines(payload)
        self._cockpit_available = ok
        self._cockpit_machines = machines
        self._cockpit_gpu_lookup = lookup
        self._last_cockpit_at = now

    def _build_all_summaries(self, now: float, include_cockpit: bool = True) -> List[Dict[str, Any]]:
        if self._frozen_gen1_runs is not None:
            with self._lock:
                if include_cockpit:
                    self._refresh_cockpit_locked(now)
            return [dict(r) for r in self._frozen_gen1_runs]

        with self._lock:
            discovered_list = self._refresh_discovery_locked(now)
            if include_cockpit:
                self._refresh_cockpit_locked(now)
            gpu_lookup = dict(self._cockpit_gpu_lookup)

            summaries: List[Dict[str, Any]] = []
            for d in discovered_list:
                sig = compute_summary_signature(d)
                cached = self._sig_cache.get(d.run_dir)
                prev_summary = cached[1] if cached is not None else None
                if cached is not None and cached[0] == sig:
                    summary = dict(cached[1])
                    # Re-check dynamic timestamps & process liveness for active/crashed runs
                    if summary.get("effective_status") in _ACTIVE_STATUSES or summary.get("raw_status") == "running":
                        st_data, _ = read_json_safe(os.path.join(d.run_dir, "STATE.json"))
                        st_dict = st_data if isinstance(st_data, dict) else {}
                        last_act = compute_last_activity_epoch(d.run_dir, d.exp_dir, st_dict)
                        if last_act is not None:
                            summary["last_activity_epoch"] = last_act
                        eff = compute_effective_status(st_dict, d, summary.get("last_activity_epoch"), now)
                        summary["effective_status"] = eff
                        if eff in _ACTIVE_STATUSES:
                            if summary.get("started_epoch") is not None:
                                summary["elapsed_seconds"] = max(0.0, now - float(summary["started_epoch"]))
                            if summary.get("deadline_epoch") is not None:
                                summary["remaining_seconds"] = float(summary["deadline_epoch"]) - now
                else:
                    summary = parse_run_summary(
                        d,
                        now=now,
                        cost_tail_bytes=self.config.cost_tail_bytes,
                        prev_summary=prev_summary,
                    )
                    self._sig_cache[d.run_dir] = (sig, dict(summary))

                # Always evaluate anomalies with current wall clock
                summary["anomalies"] = detect_anomalies(
                    summary,
                    now=now,
                    stall_threshold_seconds=self.config.stall_threshold_seconds,
                    deadline_warning_seconds=self.config.deadline_warning_seconds,
                )

                # Enrich GPU slots with Cockpit telemetry (if available)
                gpu_binding = dict(summary.get("gpu_binding") or {})
                slots = []
                for slot in gpu_binding.get("slots") or []:
                    s_copy = dict(slot)
                    host = str(s_copy.get("host") or "").lower()
                    idx = s_copy.get("index")
                    if idx is not None:
                        for alias in _host_aliases(host):
                            live_gpu = gpu_lookup.get((alias, int(idx)))
                            if live_gpu is not None:
                                s_copy["live"] = live_gpu
                                break
                    slots.append(s_copy)
                gpu_binding["slots"] = slots
                summary["gpu_binding"] = gpu_binding
                summaries.append(summary)

        return summaries

    @staticmethod
    def _filter_by_window(
        runs: List[Dict[str, Any]],
        window: str,
        now: float,
        keep_active_and_critical: bool,
    ) -> List[Dict[str, Any]]:
        win_sec = _WINDOW_SECONDS.get(window, _WINDOW_SECONDS["7d"])
        if win_sec is None:
            return list(runs)
        cutoff = now - win_sec
        out: List[Dict[str, Any]] = []
        for r in runs:
            is_active = r.get("effective_status") in _ACTIVE_STATUSES
            has_live_crit = any(
                a.get("severity") == "critical" and a.get("code") != "RUN_FAILED"
                for a in (r.get("anomalies") or [])
            )
            if keep_active_and_critical and (is_active or has_live_crit):
                out.append(r)
                continue
            ref_ts = r.get("last_activity_epoch") or r.get("started_epoch") or 0.0
            if float(ref_ts) >= cutoff:
                out.append(r)
        return out

    def get_health(self) -> Dict[str, Any]:
        now = self._clock()
        summaries = self._build_all_summaries(now, include_cockpit=True)
        active_count = sum(1 for r in summaries if r.get("effective_status") in _ACTIVE_STATUSES)
        return {
            "ok": True,
            "generated_at": now,
            "run_count": len(summaries),
            "active_count": active_count,
            "cockpit_gpu_available": self._cockpit_available,
            "gen1_archive": dict(self._gen1_archive_meta),
        }

    def get_overview(self, window: str = "7d") -> Dict[str, Any]:
        now = self._clock()
        norm_window = window if window in _WINDOW_SECONDS else "7d"
        all_runs = self._build_all_summaries(now, include_cockpit=True)
        visible = self._filter_by_window(all_runs, norm_window, now, keep_active_and_critical=True)

        def _sort_key(r: Dict[str, Any]) -> Tuple[int, int, int, float, str]:
            is_active = 0 if r.get("effective_status") in _ACTIVE_STATUSES else 1
            anoms = r.get("anomalies") or []
            crit = sum(1 for a in anoms if a.get("severity") == "critical")
            warn = sum(1 for a in anoms if a.get("severity") == "warning")
            act = float(r.get("last_activity_epoch") or r.get("started_epoch") or 0.0)
            return (is_active, -crit, -warn, -act, str(r.get("run_id") or ""))

        visible.sort(key=_sort_key)

        # Global alerts sorted critical first, then active runs, then latest activity
        alerts: List[Dict[str, Any]] = []
        for r in visible:
            for a in r.get("anomalies") or []:
                alerts.append(
                    {
                        "run_id": r["run_id"],
                        "run_name": r["name"],
                        "batch": r["batch"],
                        "competition": r["competition"],
                        "effective_status": r["effective_status"],
                        "last_activity_epoch": r.get("last_activity_epoch"),
                        **a,
                    }
                )
        alerts.sort(
            key=lambda al: (
                0 if al.get("severity") == "critical" else 1,
                0 if al.get("effective_status") in _ACTIVE_STATUSES else 1,
                -(float(al.get("last_activity_epoch") or 0.0)),
                str(al.get("run_id") or ""),
            )
        )

        active_runs = [r for r in all_runs if r.get("effective_status") in _ACTIVE_STATUSES]
        active_requests = sum(int(r.get("model_requests") or 0) for r in active_runs)
        active_cost_usd = round(
            sum(float(r.get("cost_usd") or 0.0) for r in active_runs if r.get("cost_usd") is not None),
            4,
        )
        gpu_alloc_set = set()
        waiter_by_job: Dict[str, Dict[str, Any]] = {}
        for r in active_runs:
            for slot in (r.get("gpu_binding") or {}).get("slots") or []:
                if slot.get("host") is not None and slot.get("index") is not None:
                    gpu_alloc_set.add(f"{slot['host']}:{slot['index']}")
            for w in r.get("gpu_waiters") or []:
                jid = str(w.get("job_id") or "")
                if jid and jid not in waiter_by_job:
                    waiter_by_job[jid] = {
                        **w,
                        "run_id": r.get("run_id"),
                        "run_name": r.get("name"),
                        "competition": r.get("competition"),
                    }
        # Authoritative GPU scheduler: read global shared_gpu_sched_path when present
        primary_sched = self.config.shared_gpu_sched_path
        if primary_sched and primary_sched.is_file():
            for w in parse_shared_gpu_waiters(str(primary_sched), now=now):
                jid = str(w.get("job_id") or "")
                if jid and jid not in waiter_by_job:
                    waiter_by_job[jid] = dict(w)
        gpu_waiters = sorted(
            waiter_by_job.values(),
            key=lambda x: (x.get("queued_epoch") or 0.0, str(x.get("job_id") or "")),
        )

        with self._lock:
            gen2_runs = self._refresh_gen2_locked(now)
            darvin_line, rsi_research_line = self._refresh_lines_locked(now, gen2_runs)
            raw_machines = list(self._cockpit_machines)

        gpu_leases = load_authoritative_gpu_leases(
            self.config.shared_gpu_sched_path,
            gen2_runs=gen2_runs,
            now=now,
        )
        enriched_machines = enrich_gpu_machines_with_leases(raw_machines, gpu_leases, gen2_runs)

        all_harvest_jobs = self._harvest.list_jobs(limit=None)
        kaggle_activity = aggregate_kaggle_competition_activity(all_runs, gen2_runs)
        benchmarks, standings, sync_status = self._benchmarks.build_benchmarks(
            all_runs,
            _ACTIVE_STATUSES,
            harvest_jobs=all_harvest_jobs,
            gen2_runs=gen2_runs,
            kaggle_activity=kaggle_activity,
        )
        deadline_alerts = detect_deadline_selection_anomalies(benchmarks, now=now)
        if deadline_alerts:
            alerts.extend(deadline_alerts)
            alerts.sort(
                key=lambda al: (
                    0 if al.get("severity") == "critical" else 1,
                    0 if al.get("effective_status") in _ACTIVE_STATUSES or al.get("effective_status") == "deadline_alert" else 1,
                    -(float(al.get("last_activity_epoch") or 0.0)),
                    str(al.get("run_id") or ""),
                )
            )
        live_alerts = [
            a
            for a in alerts
            if a.get("effective_status") in _ACTIVE_STATUSES or a.get("code") != "RUN_FAILED"
        ]
        curated_groups = self._benchmarks.build_curated_groups(
            benchmarks,
            all_runs,
            now=now,
            competition_memory_dir=self.config.competition_memory_dir,
            gen2_runs=gen2_runs,
            kaggle_activity=kaggle_activity,
        )
        standings_history = self._benchmarks.get_standings_history(limit_days=60)
        harvest_queue = self._benchmarks.build_harvest_queue(
            benchmarks,
            all_runs,
            now,
            harvest_jobs=all_harvest_jobs,
        )
        with self._lock:
            run_dir_map = {rid: d.run_dir for rid, d in self._discovered_by_id.items()}
        comp_summaries, summary_status = self._summaries.get_snapshot(standings, all_runs, run_dir_map)
        delivery_guard = build_unified_delivery_guard(benchmarks, gen2_runs, now=now)
        gen1_running_count = sum(1 for r in all_runs if r.get("effective_status") in GEN1_LIVE_RUNNING_STATUSES)
        gen1_crashed_count = sum(1 for r in all_runs if r.get("effective_status") == "crashed")
        gen2_active_count = sum(1 for r in gen2_runs if r.get("effective_status") == "running")
        gen2_crashed_count = sum(1 for r in gen2_runs if r.get("effective_status") == "crashed")
        unified_running = compute_unified_running_summary(
            all_runs, gen2_runs, kaggle_activity=kaggle_activity
        )
        return {
            "generated_at": now,
            "window": norm_window,
            "cockpit_gpu_available": self._cockpit_available,
            "gen1_archive": dict(self._gen1_archive_meta),
            "summary": {
                "active_count": len(active_runs),
                "gen1_running_count": gen1_running_count,
                "gen1_crashed_count": gen1_crashed_count,
                "gen2_active_count": gen2_active_count,
                "gen2_crashed_count": gen2_crashed_count,
                "kaggle_running_count": unified_running["kaggle_running_count"],
                "non_kaggle_running_count": unified_running["non_kaggle_running_count"],
                "total_running_count": unified_running["total_running_count"],
                "gen2_total_count": len(gen2_runs),
                "critical_count": sum(1 for a in alerts if a.get("severity") == "critical"),
                "warning_count": sum(1 for a in alerts if a.get("severity") == "warning"),
                "live_critical_count": sum(1 for a in live_alerts if a.get("severity") == "critical"),
                "live_warning_count": sum(1 for a in live_alerts if a.get("severity") == "warning"),
                "historical_failed_count": len(alerts) - len(live_alerts),
                "total_discovered": len(all_runs),
                "visible_count": len(visible),
                "active_requests": active_requests,
                "active_cost_usd": active_cost_usd,
                "gpu_allocations": sorted(gpu_alloc_set),
                "gpu_waiters_count": len(gpu_waiters),
                "gpu_leases_count": gpu_leases.get("active_count", 0),
            },
            "alerts": alerts,
            "runs": visible,
            "gen2_runs": gen2_runs,
            "gpu_machines": enriched_machines,
            "gpu_waiters": gpu_waiters,
            "gpu_leases": gpu_leases,
            "benchmarks": benchmarks,
            "standings": standings,
            "curated_groups": curated_groups,
            "standings_history": standings_history,
            "harvest_queue": harvest_queue,
            "harvest_submit_enabled": self._harvest.is_enabled(),
            "harvest_jobs": all_harvest_jobs[:30],
            "benchmark_sync": sync_status,
            "delivery_guard": delivery_guard,
            "lines": {
                "darvin": darvin_line,
                "rsi_research": rsi_research_line,
            },
            "summaries": comp_summaries,
            "summary_status": summary_status,
        }

    def get_lines(self) -> Dict[str, Any]:
        now = self._clock()
        all_runs = self._build_all_summaries(now, include_cockpit=False)
        with self._lock:
            gen2_runs = self._refresh_gen2_locked(now)
            darvin_line, rsi_research_line = self._refresh_lines_locked(now, gen2_runs)
        benchmarks, _, _ = self._benchmarks.build_benchmarks(all_runs, _ACTIVE_STATUSES, gen2_runs=gen2_runs)
        gpu_leases = load_authoritative_gpu_leases(
            self.config.shared_gpu_sched_path,
            gen2_runs=gen2_runs,
            now=now,
        )
        delivery_guard = build_unified_delivery_guard(benchmarks, gen2_runs, now=now)
        return {
            "generated_at": now,
            "gen2_runs": gen2_runs,
            "darvin": darvin_line,
            "rsi_research": rsi_research_line,
            "delivery_guard": delivery_guard,
            "gpu_leases": gpu_leases,
        }

    def _cached_gen2_run_dir(self, run_id: str) -> Optional[Path]:
        rid = (run_id or "").strip()
        if not rid:
            return None
        with self._lock:
            for item in self._gen2_runs:
                if not isinstance(item, dict):
                    continue
                if rid in {str(item.get("run_id") or ""), str(item.get("name") or "")}:
                    raw_dir = item.get("run_dir")
                    if isinstance(raw_dir, str) and raw_dir:
                        return Path(raw_dir)
        return None

    def get_gen2_notes(self, run_id: str) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
        return read_gen2_notes(
            run_id,
            self._effective_gen2_roots(),
            state_dir=getattr(self.config, "gen2_state_dir", None),
            known_run_dir=self._cached_gen2_run_dir(run_id),
        )

    def get_gen2_bundle(self, run_id: str) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
        return inspect_gen2_run_bundle(
            run_id,
            self._effective_gen2_roots(),
            state_dir=getattr(self.config, "gen2_state_dir", None),
            known_run_dir=self._cached_gen2_run_dir(run_id),
        )

    def get_gen2_bundle_file(
        self,
        run_id: str,
        section_id: str,
        rel_path: str,
    ) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
        return read_gen2_run_bundle_file(
            run_id,
            section_id,
            rel_path,
            self._effective_gen2_roots(),
            state_dir=getattr(self.config, "gen2_state_dir", None),
            known_run_dir=self._cached_gen2_run_dir(run_id),
        )

    def _allowed_run_summary_roots(self) -> List[Path]:
        raw_roots: List[str] = []
        for group in (
            self._effective_gen2_roots(),
            list(getattr(self.config, "darvin_runs_dirs", []) or []),
            list(self.config.roots or []),
        ):
            for r in group:
                if r and r not in raw_roots:
                    raw_roots.append(r)
        out: List[Path] = []
        for r in raw_roots:
            p = Path(r)
            if p.exists():
                try:
                    out.append(p.resolve())
                except OSError:
                    continue
        st_dir = getattr(self.config, "gen2_state_dir", None)
        if st_dir is not None and Path(st_dir).exists():
            try:
                out.append(Path(st_dir).resolve())
            except OSError:
                pass
        return out

    @staticmethod
    def _is_path_within_any(target: Path, roots: List[Path]) -> bool:
        for root in roots:
            try:
                target.relative_to(root)
                return True
            except ValueError:
                continue
        return False

    def _resolve_run_dir_for_ai_summary(
        self,
        run_id: str,
    ) -> Tuple[Optional[Path], Optional[Dict[str, Any]], Optional[str]]:
        clean_id = validate_run_id(run_id)
        if clean_id is None:
            return None, None, "invalid_run_id"

        now = self._clock()
        allowed_roots = self._allowed_run_summary_roots()

        with self._lock:
            gen2_runs = self._refresh_gen2_locked(now)

        gen2_matches = [
            item
            for item in gen2_runs
            if isinstance(item, dict)
            and clean_id in {str(item.get("run_id") or ""), str(item.get("name") or "")}
            and isinstance(item.get("run_dir"), str)
            and item.get("run_dir")
        ]
        if gen2_matches:
            gen2_matches.sort(
                key=lambda r: (
                    1 if str(r.get("name") or "").startswith("_aborted") else 0,
                    0 if r.get("effective_status") == "running" else 1,
                    0 if str(r.get("name") or "") == clean_id else 1,
                    -(float(r.get("updated_at") or 0.0)),
                )
            )
            for item in gen2_matches:
                try:
                    cand = Path(str(item["run_dir"])).resolve(strict=True)
                except OSError:
                    continue
                if cand.is_dir() and self._is_path_within_any(cand, allowed_roots):
                    return cand, dict(item), None

        # Check darvin_runs_dirs direct child in case it sits outside gen2_roots
        for droot in list(getattr(self.config, "darvin_runs_dirs", []) or []):
            if not droot:
                continue
            cand_raw = Path(droot) / clean_id
            try:
                cand = cand_raw.resolve(strict=True)
            except OSError:
                continue
            if cand.is_dir() and self._is_path_within_any(cand, allowed_roots):
                return cand, {"run_id": clean_id, "line": "darvin"}, None

        # Fallback to discovered Gen 1 runs
        with self._lock:
            if not self._discovered_by_id:
                self._refresh_discovery_locked(now)
            discovered = self._discovered_by_id.get(clean_id)
        if discovered is not None:
            try:
                cand = Path(discovered.run_dir).resolve(strict=True)
            except OSError:
                cand = None
            if cand is not None and cand.is_dir() and self._is_path_within_any(cand, allowed_roots):
                summary_meta: Dict[str, Any] = {
                    "run_id": discovered.run_id,
                    "name": discovered.name,
                    "competition": discovered.competition,
                    "line": "kaggle",
                }
                cached_sig = self._sig_cache.get(discovered.run_dir)
                if cached_sig is not None and isinstance(cached_sig[1], dict):
                    summary_meta.update(cached_sig[1])
                return cand, summary_meta, None

        return None, None, "run_not_found"

    def get_run_ai_summary(self, run_id: str) -> Tuple[Optional[Dict[str, Any]], Optional[str], int]:
        run_dir, _, err = self._resolve_run_dir_for_ai_summary(run_id)
        if err == "invalid_run_id":
            return None, err, 400
        if err or run_dir is None:
            return None, err or "run_not_found", 404
        return self._run_summaries.get_cached_run_summary(run_id.strip(), run_dir), None, 200

    def generate_run_ai_summary(
        self,
        run_id: str,
        *,
        refresh: bool = False,
    ) -> Tuple[Optional[Dict[str, Any]], Optional[str], int]:
        run_dir, run_meta, err = self._resolve_run_dir_for_ai_summary(run_id)
        if err == "invalid_run_id":
            return None, err, 400
        if err or run_dir is None:
            return None, err or "run_not_found", 404
        return self._run_summaries.generate_run_summary(
            run_id.strip(),
            run_dir,
            run_meta=run_meta,
            refresh=refresh,
        )

    def _discover_extra_darvin_gen2_runs(self, now: float) -> List[Dict[str, Any]]:
        """Discover Gen 2 runs under configured darvin_runs_dirs that sit outside gen2_roots."""
        gen2_root_paths: List[Path] = []
        for r in self._effective_gen2_roots():
            p = Path(r)
            if p.exists():
                try:
                    gen2_root_paths.append(p.resolve())
                except OSError:
                    continue
        extra_dirs: List[str] = []
        for droot in list(getattr(self.config, "darvin_runs_dirs", []) or []):
            if not droot:
                continue
            dp = Path(droot)
            if not dp.is_dir():
                continue
            try:
                dp_res = dp.resolve()
            except OSError:
                continue
            if not self._is_path_within_any(dp_res, gen2_root_paths):
                extra_dirs.append(str(dp_res))
        if not extra_dirs:
            return []
        runs = load_gen2_runs(
            extra_dirs,
            state_dir=getattr(self.config, "gen2_state_dir", None),
            now=now,
        )
        for item in runs:
            if isinstance(item, dict) and not item.get("line"):
                item["line"] = "darvin"
        return runs

    def generate_overview_running_ai_summary(
        self,
        *,
        refresh: bool = False,
    ) -> Tuple[Optional[Dict[str, Any]], Optional[str], int]:
        now = self._clock()
        allowed_roots = self._allowed_run_summary_roots()
        with self._lock:
            gen2_runs = self._refresh_gen2_locked(now)

        extra_darvin_runs = self._discover_extra_darvin_gen2_runs(now)
        combined_runs = list(gen2_runs) + list(extra_darvin_runs)
        combined_runs.sort(
            key=lambda r: (
                -(float(r.get("updated_at") or 0.0)),
                str(r.get("run_id") or ""),
            )
        )

        seen_ids: set[str] = set()
        active_pairs: List[Tuple[Dict[str, Any], Path]] = []
        for item in combined_runs:
            if not isinstance(item, dict):
                continue
            if item.get("effective_status") != "running":
                continue
            name = str(item.get("name") or "")
            if name.startswith("_aborted"):
                continue
            rid = str(item.get("run_id") or name).strip()
            if not rid or rid in seen_ids:
                continue
            raw_dir = item.get("run_dir")
            if not isinstance(raw_dir, str) or not raw_dir:
                continue
            try:
                rdir = Path(raw_dir).resolve(strict=True)
            except OSError:
                continue
            if not rdir.is_dir() or not self._is_path_within_any(rdir, allowed_roots):
                continue
            seen_ids.add(rid)
            active_pairs.append((dict(item), rdir))

        return self._run_summaries.generate_overview_running_summary(active_pairs, refresh=refresh)

    def get_competition_summary(self, competition: str, refresh: bool = False) -> Optional[Dict[str, Any]]:
        now = self._clock()
        all_runs = self._build_all_summaries(now, include_cockpit=False)
        with self._lock:
            gen2_runs = self._refresh_gen2_locked(now)
        kaggle_activity = aggregate_kaggle_competition_activity(all_runs, gen2_runs)
        benchmarks, standings, _ = self._benchmarks.build_benchmarks(
            all_runs, _ACTIVE_STATUSES, gen2_runs=gen2_runs, kaggle_activity=kaggle_activity
        )
        curated_groups = self._benchmarks.build_curated_groups(
            benchmarks,
            all_runs,
            now=now,
            competition_memory_dir=self.config.competition_memory_dir,
            gen2_runs=gen2_runs,
            kaggle_activity=kaggle_activity,
        )
        known_slugs = {s["competition"] for s in standings if isinstance(s, dict) and s.get("competition")}
        merged_standings = list(standings)
        for cg in curated_groups:
            for item in cg.get("items") or []:
                slug = item.get("competition")
                if slug and slug not in known_slugs:
                    merged_standings.append(item)
                    known_slugs.add(slug)
        with self._lock:
            run_dir_map = {rid: d.run_dir for rid, d in self._discovered_by_id.items()}
        return self._summaries.request_summary(
            competition,
            standings=merged_standings,
            all_runs=all_runs,
            run_dir_map=run_dir_map,
            force=refresh,
        )

    def _frozen_gen1_lookup(self, run_id: str) -> Tuple[bool, Optional[DiscoveredRun]]:
        known = run_id in self._discovered_by_id or any(
            r.get("run_id") == run_id for r in self._gen1_archive.runs
        )
        return known, self._discovered_by_id.get(run_id)

    def get_run_detail(self, run_id: str) -> Optional[Dict[str, Any]]:
        now = self._clock()
        summaries = self._build_all_summaries(now, include_cockpit=True)
        summary = next((r for r in summaries if r.get("run_id") == run_id), None)
        with self._lock:
            discovered = self._discovered_by_id.get(run_id)
        if summary is None:
            return None

        detail, arch_err = (
            self._gen1_archive.get_run_detail(run_id, summary)
            if self._gen1_archive.frozen
            else (None, None)
        )
        if detail is None:
            if discovered is not None and os.path.isdir(discovered.run_dir):
                detail = parse_run_detail(
                    discovered,
                    summary=summary,
                    cost_tail_bytes=self.config.cost_tail_bytes,
                    native_tail_bytes=self.config.native_events_tail_bytes,
                )
                if arch_err is not None:
                    detail["archive_fallback"] = True
                    detail["archive_warning"] = f"一代归档详情不可用（{arch_err}），已按需回退原始目录"
            elif self._gen1_archive.frozen:
                detail = {
                    "run": dict(summary),
                    "config_meta": {
                        k: summary.get(k)
                        for k in ("profile", "condition", "u_enabled", "metric_name", "metric_mode", "chosen_candidate_id")
                    },
                    "shared_board": None,
                    "exploration_health": summary.get("exploration_health"),
                    "research_reports": list(summary.get("research_reports") or []),
                    "routing_summary": summary.get("routing_tail"),
                    "tasks": [], "candidates": [], "score_series": [], "public_submissions": [],
                    "decisions": [], "recent_http_errors": [], "available_logs": [],
                    "archive_fallback": True,
                    "archive_warning": f"一代归档详情不可用（{arch_err or 'detail_missing'}）且原始目录不可达，仅展示归档摘要",
                }
            else:
                return None

        with self._lock:
            gen2_runs = self._refresh_gen2_locked(now)
        kaggle_activity = aggregate_kaggle_competition_activity(summaries, gen2_runs)
        benchmarks, _, _ = self._benchmarks.build_benchmarks(
            summaries, _ACTIVE_STATUSES, gen2_runs=gen2_runs, kaggle_activity=kaggle_activity
        )
        comp = str(summary.get("competition") or "")
        detail["benchmark"] = benchmarks.get(comp)
        if summary.get("is_mlebench") or self._mlebench.get_task_meta(comp) is not None:
            detail["mlebench_meta"] = self._mlebench.get_task_meta(comp)
        detail["generated_at"] = now
        return detail

    def get_run_logs(
        self,
        run_id: str,
        source: str = "events",
        tail: int = 120,
    ) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
        if self._gen1_archive.frozen:
            known, discovered = self._frozen_gen1_lookup(run_id)
            if not known:
                return None, "run_not_found"
            archived, arch_err = self._gen1_archive.get_run_logs(run_id, source=source, tail=tail)
            if arch_err == "invalid_log_source" or archived is not None:
                return archived, arch_err
            if discovered is not None and os.path.isdir(discovered.run_dir):
                data, err = read_log_tail(discovered, source=source, tail=tail)
                if data is not None and err is None:
                    data = {**data, "archive_fallback": True, "archive_warning": f"一代归档日志不可用（{arch_err}），已按需回退原始目录"}
                return data, err
            return {
                "run_id": run_id, "source": source, "path_label": "", "total_bytes": 0, "lines": [],
                "archive_fallback": True, "archive_warning": f"一代归档日志不可用（{arch_err}）且原始目录不可达",
            }, None

        now = self._clock()
        with self._lock:
            if not self._discovered_by_id:
                self._refresh_discovery_locked(now)
            discovered = self._discovered_by_id.get(run_id)
        return (None, "run_not_found") if discovered is None else read_log_tail(discovered, source=source, tail=tail)

    def get_run_research_report(
        self,
        run_id: str,
        filename: str,
    ) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
        if self._gen1_archive.frozen:
            known, discovered = self._frozen_gen1_lookup(run_id)
            if not known:
                return None, "run_not_found"
            rep, arch_err = self._gen1_archive.get_run_research_report(run_id, filename)
            if rep is not None or arch_err in ("invalid_research_filename", "report_not_found"):
                return rep, arch_err
            if discovered is not None and os.path.isdir(discovered.run_dir):
                return read_research_report(discovered, filename)
            return None, "report_not_found"

        now = self._clock()
        with self._lock:
            if not self._discovered_by_id:
                self._refresh_discovery_locked(now)
            discovered = self._discovered_by_id.get(run_id)
        return (None, "run_not_found") if discovered is None else read_research_report(discovered, filename)

    def get_harvest_jobs(self) -> Dict[str, Any]:
        return {
            "generated_at": self._clock(),
            "submit_enabled": self._harvest.is_enabled(),
            "jobs": self._harvest.list_jobs(),
        }

    def _launcher_context(self, refresh_machines: bool = False) -> Tuple[List[Dict[str, Any]], bool, List[Dict[str, Any]]]:
        now = self._clock()
        with self._lock:
            if refresh_machines:
                self._last_cockpit_at = 0.0
            self._refresh_cockpit_locked(now)
            gen2_runs = self._refresh_gen2_locked(now)
            machines = list(self._cockpit_machines)
            cockpit_ok = bool(self._cockpit_available)
        return machines, cockpit_ok, gen2_runs

    def get_launcher_catalog(self, refresh_machines: bool = False) -> Dict[str, Any]:
        machines, cockpit_ok, gen2_runs = self._launcher_context(refresh_machines=refresh_machines)
        return self._launcher.get_catalog(
            machines=machines,
            cockpit_available=cockpit_ok,
            gen2_runs=gen2_runs,
            probe_dr=refresh_machines,
        )

    def get_launcher_bundle(
        self,
        *,
        target_id: str,
        startpoint_id: Optional[str] = None,
        default_skills: Optional[bool] = None,
        tree_enabled: Optional[bool] = None,
        dev_brief_id: Optional[str] = None,
        tree_source_id: Optional[str] = None,
        isolate_cache: Optional[bool] = None,
    ) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
        now = self._clock()
        with self._lock:
            gen2_runs = self._refresh_gen2_locked(now)
        return inspect_launcher_bundle(
            self._launcher,
            gen2_runs=gen2_runs,
            default_skills_dir=getattr(self.config, "default_skills_dir", None),
            target_id=target_id,
            startpoint_id=startpoint_id,
            default_skills=default_skills,
            tree_enabled=tree_enabled,
            dev_brief_id=dev_brief_id,
            tree_source_id=tree_source_id,
            isolate_cache=isolate_cache,
        )

    def get_launcher_bundle_file(
        self,
        *,
        target_id: str,
        section_id: str,
        rel_path: str,
        startpoint_id: Optional[str] = None,
        default_skills: Optional[bool] = None,
        tree_enabled: Optional[bool] = None,
        dev_brief_id: Optional[str] = None,
        tree_source_id: Optional[str] = None,
        isolate_cache: Optional[bool] = None,
    ) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
        now = self._clock()
        with self._lock:
            gen2_runs = self._refresh_gen2_locked(now)
        return read_launcher_bundle_file(
            self._launcher,
            gen2_runs=gen2_runs,
            default_skills_dir=getattr(self.config, "default_skills_dir", None),
            target_id=target_id,
            section_id=section_id,
            rel_path=rel_path,
            startpoint_id=startpoint_id,
            default_skills=default_skills,
            tree_enabled=tree_enabled,
            dev_brief_id=dev_brief_id,
            tree_source_id=tree_source_id,
            isolate_cache=isolate_cache,
        )

    def preflight_launcher(self, payload: Dict[str, Any]) -> Tuple[Optional[Dict[str, Any]], Optional[str], int]:
        machines, cockpit_ok, gen2_runs = self._launcher_context(refresh_machines=False)
        return self._launcher.preflight(
            payload,
            machines=machines,
            cockpit_available=cockpit_ok,
            gen2_runs=gen2_runs,
        )

    def start_launcher(self, payload: Dict[str, Any]) -> Tuple[Optional[Dict[str, Any]], Optional[str], int]:
        machines, cockpit_ok, gen2_runs = self._launcher_context(refresh_machines=False)
        return self._launcher.start_run(
            payload,
            machines=machines,
            cockpit_available=cockpit_ok,
            gen2_runs=gen2_runs,
        )

    def get_launcher_jobs(self) -> Dict[str, Any]:
        now = self._clock()
        with self._lock:
            gen2_runs = self._refresh_gen2_locked(now)
        return self._launcher.get_jobs(gen2_runs=gen2_runs)

    def get_launcher_plans(self) -> Dict[str, Any]:
        return self._launcher.get_plans()

    def send_launcher_note(
        self,
        *,
        run_id: str,
        text: str,
        sender: str = "owner",
    ) -> Tuple[Optional[Dict[str, Any]], Optional[str], int]:
        now = self._clock()
        with self._lock:
            gen2_runs = self._refresh_gen2_locked(now)
        return self._launcher.send_note(run_id=run_id, text=text, sender=sender, gen2_runs=gen2_runs)

    def stop_launcher_run(
        self,
        *,
        run_id: str,
        confirm: bool,
        reason: str = "owner_board_stop",
    ) -> Tuple[Optional[Dict[str, Any]], Optional[str], int]:
        now = self._clock()
        with self._lock:
            gen2_runs = self._refresh_gen2_locked(now)
        return self._launcher.stop_run(run_id=run_id, confirm=confirm, reason=reason, gen2_runs=gen2_runs)

    def get_launcher_views(self) -> Dict[str, Any]:
        return self._launcher.get_views()

    def save_launcher_view(self, payload: Dict[str, Any]) -> Tuple[Optional[Dict[str, Any]], Optional[str], int]:
        return self._launcher.save_view(payload)

    def delete_launcher_view(self, payload: Dict[str, Any]) -> Tuple[Optional[Dict[str, Any]], Optional[str], int]:
        return self._launcher.delete_view(payload)

    def get_launcher_templates(self) -> Dict[str, Any]:
        return self._launcher.get_templates()

    def save_launcher_template(self, payload: Dict[str, Any]) -> Tuple[Optional[Dict[str, Any]], Optional[str], int]:
        return self._launcher.save_template(payload)

    def delete_launcher_template(self, payload: Dict[str, Any]) -> Tuple[Optional[Dict[str, Any]], Optional[str], int]:
        return self._launcher.delete_template(payload)

    def get_launcher_alerts(self) -> Dict[str, Any]:
        return self._launcher.get_alerts()

    def mark_launcher_alerts_read(self, payload: Dict[str, Any]) -> Tuple[Optional[Dict[str, Any]], Optional[str], int]:
        return self._launcher.mark_alerts_read(payload)

    def submit_harvest(
        self,
        *,
        competition: str,
        run_id: str,
        candidate_id: Optional[str] = None,
        retry: bool = False,
    ) -> Tuple[Optional[Dict[str, Any]], Optional[str], int]:
        now = self._clock()
        all_runs = self._build_all_summaries(now, include_cockpit=False)
        with self._lock:
            gen2_runs = self._refresh_gen2_locked(now)
        benchmarks, _, _ = self._benchmarks.build_benchmarks(all_runs, _ACTIVE_STATUSES, gen2_runs=gen2_runs)
        harvest_queue = self._benchmarks.build_harvest_queue(
            benchmarks,
            all_runs,
            now,
            harvest_jobs=self._harvest.list_jobs(limit=None),
        )
        return self._harvest.enqueue_from_harvest(
            competition=competition,
            run_id=run_id,
            candidate_id=candidate_id,
            harvest_queue=harvest_queue,
            benchmarks=benchmarks, retry=retry, tree_path=os.path.join(str(getattr(self.config, "competition_memory_dir", "/mnt/disk1/zengzhitao/rsi-lab/memory/competitions")), competition, "TREE.md") if competition else None,
        )

    def get_evolution(self, window: str = "all") -> Dict[str, Any]:
        now = self._clock()
        norm_window = window if window in _WINDOW_SECONDS else "all"
        all_runs = self._build_all_summaries(now, include_cockpit=False)
        filtered = self._filter_by_window(all_runs, norm_window, now, keep_active_and_critical=False)
        with self._lock:
            gen2_runs = self._refresh_gen2_locked(now)
            darvin_line, rsi_research_line = self._refresh_lines_locked(now, gen2_runs)
        benchmarks, _, _ = self._benchmarks.build_benchmarks(all_runs, _ACTIVE_STATUSES, gen2_runs=gen2_runs)
        report = build_evolution_report(filtered, benchmarks, window=norm_window)
        report["gen2_runs"] = gen2_runs
        report["lines_summary"] = {
            "kaggle_board_count": sum(1 for b in benchmarks.values() if isinstance(b, dict) and b.get("group") == "board"),
            "kaggle_gen1_runs": len(all_runs),
            "gen2_runs_total": len(gen2_runs),
            "gen2_runs_active": sum(1 for r in gen2_runs if r.get("effective_status") == "running"),
            "darvin_boards": darvin_line.get("board_count", 0),
            "darvin_jobs": sum(int(b.get("job_count") or 0) for b in (darvin_line.get("boards") or [])),
            "darvin_succeeded": sum(int(b.get("succeeded_jobs") or 0) for b in (darvin_line.get("boards") or [])),
            "rsi_research_campaigns": rsi_research_line.get("campaign_count", 0),
            "rsi_firewall": rsi_research_line.get("firewall"),
        }
        report["generated_at"] = now
        return report

    def get_mlebench(self) -> Dict[str, Any]:
        now = self._clock()
        all_runs = self._build_all_summaries(now, include_cockpit=True)
        ledger_records, ledger_meta = self._bench_ledger.load()
        return build_mlebench_report(
            all_runs=all_runs,
            catalog=self._mlebench,
            roots=self.config.roots,
            now=now,
            ledger_records=ledger_records,
            ledger_meta=ledger_meta,
        )

    def get_bench_ledger(
        self,
        *,
        benchmark: Optional[str] = None,
        purity: Optional[str] = None,
        campaign: Optional[str] = None,
        q: Optional[str] = None,
    ) -> Dict[str, Any]:
        now = self._clock()
        all_runs = self._build_all_summaries(now, include_cockpit=False)
        ledger_records, ledger_meta = self._bench_ledger.load()
        return build_bench_ledger_report(
            ledger_records=ledger_records,
            ledger_meta=ledger_meta,
            all_runs=all_runs,
            known_mle_slugs=self._mlebench.all_known_slugs(),
            now=now,
            benchmark=benchmark,
            purity=purity,
            campaign=campaign,
            q=q,
        )

    def get_compare(self, window: str = "all") -> Dict[str, Any]:
        now = self._clock()
        norm_window = window if window in _WINDOW_SECONDS else "all"
        all_runs = self._build_all_summaries(now, include_cockpit=False)
        filtered = self._filter_by_window(all_runs, norm_window, now, keep_active_and_critical=False)
        competitions = group_runs_by_competition(filtered)
        with self._lock:
            gen2_runs = self._refresh_gen2_locked(now)
        kaggle_activity = aggregate_kaggle_competition_activity(all_runs, gen2_runs)
        benchmarks, standings, sync_status = self._benchmarks.build_benchmarks(
            all_runs, _ACTIVE_STATUSES, gen2_runs=gen2_runs, kaggle_activity=kaggle_activity
        )
        curated_groups = self._benchmarks.build_curated_groups(
            benchmarks,
            all_runs,
            now=now,
            competition_memory_dir=self.config.competition_memory_dir,
            gen2_runs=gen2_runs,
            kaggle_activity=kaggle_activity,
        )
        for comp in competitions:
            comp["benchmark"] = benchmarks.get(str(comp.get("competition") or ""))
        return {
            "generated_at": now,
            "window": norm_window,
            "competitions": competitions,
            "standings": standings,
            "curated_groups": curated_groups,
            "benchmark_sync": sync_status,
        }
