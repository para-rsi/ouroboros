"""4-machine wide-tier dynamic GPU probing, ranking, OOM detection, and fail-closed job runner."""
from contextlib import suppress
from dataclasses import make_dataclass
import os, re, shlex, subprocess, time
from pathlib import Path
from threading import Lock, Thread
from uuid import uuid4
from ._gpu import GpuLedger, SITES, TargetBusy, _row_indices, _row_uuids, current_host
from ._host import identifier, read_object, redact_text, utc_iso, write_object
from .boundary import DISK4, is_gpu16_nfs_path, mount_arg
from .box import Docker, Limits, _normalize_mounts

POOL_80G_HOSTS, TIER_NAMES = ("gpu52", "gpu16", "gpu03", "gpu81"), ("idle_dedicated", "idle_serving", "self_share", "other_share")
EMPTY_USED_THRESHOLD_MIB, IDLE_UTIL_THRESHOLD_PCT, NON_ALLOCATOR_OVERHEAD_MIB = 2048, 5, 1536
TIER_EMPTY, TIER_SELF_SHARED, TIER_OTHER_SHARED = 1, 2, 3
TIER_IDLE_SERVING, TIER_ACTIVE_SHARED, BAD_CARDS, DEFAULT_SELF_USER = TIER_SELF_SHARED, TIER_OTHER_SHARED, {}, os.environ.get("USER", "zengzhitao")
DEFAULT_RESERVE_GIB, MIN_RESERVE_GIB, DEFAULT_PROBE_TIMEOUT_SEC, DEFAULT_MAX_CONCURRENT_JOBS = 4.0, 2.0, 20.0, 1
SHARE_MAX_UTIL_PCT, SHARE_MIN_FREE_LARGE_MIB, SHARE_MIN_FREE_SMALL_MIB, MAX_SHARE_PROCESSES = 30, 12288, 8192, 2
_OOM_RE = re.compile(r"(?i)(cuda out of memory|torch\.cuda\.outofmemoryerror|cublas_status_alloc_failed|out of memory|oom-killer|killed\s+process)")
_SERVING_RE = re.compile(r"(?i)(vllm|sglang|triton|ollama|llama-server|tgi)")
_ProcBase = make_dataclass("_ProcBase", [("pid", int), ("used_mib", int), ("user", str, ""), ("cmd", str, "")], frozen=True)
class GpuProcess(_ProcBase):
    effective_owner = lambda self: (self.user or "").strip().lower()
    is_self_owner = lambda self, self_user=DEFAULT_SELF_USER: self.effective_owner() == str(self_user or "").strip().lower()
    service_tag = lambda self: m.group(1).lower() if (m := _SERVING_RE.search(self.cmd or "")) else None
    is_serving = lambda self: self.service_tag() is not None
RawGpuCard = make_dataclass("RawGpuCard", [("host", str), ("index", int), ("uuid", str), ("name", str), ("total_mib", int), ("used_mib", int), ("free_mib", int), ("util_pct", int, 0), ("processes", tuple, ())], frozen=True)
is_shared_disk_path = lambda path, *, shared_root=None: is_gpu16_nfs_path(path) or (p := str(Path(path).resolve())) == (r := str(Path(shared_root).resolve()) if shared_root else str(DISK4)) or p.startswith(r + "/")
def strict_bool(value, name: str = "flag", *, default: bool = False) -> bool:
    if value is None or isinstance(value, bool):
        return default if value is None else value
    raise ValueError(f"{name} must be a boolean")
is_bad_card = lambda host, index: int(index) in set(BAD_CARDS.get(str(host).lower(), ()))
def parse_exclude_spec(excludes) -> tuple[set[tuple[str, int]], set[str]]:
    hi, uuids = set(), set()
    for raw in (excludes.split(",") if isinstance(excludes, str) else list(excludes or ())):
        if (tok := str(raw or "").strip()).startswith("GPU-"):
            uuids.add(tok)
        elif ":" in tok and tok.split(":", 1)[1].strip().isdigit():
            hi.add((tok.split(":", 1)[0].strip().lower(), int(tok.split(":", 1)[1].strip())))
    return hi, uuids
compute_reserve_mib = lambda tier, reserve_gb=None: int(round((DEFAULT_RESERVE_GIB if reserve_gb is None else max(MIN_RESERVE_GIB, float(reserve_gb))) * 1024))
def compute_budget_and_fraction(usable_mib: int, total_mib: int, *, max_gb: float | None = None) -> tuple[int, float]:
    cap = min(max(0, int(usable_mib)), int(round(float(max_gb) * 1024))) if max_gb is not None else max(0, int(usable_mib))
    return cap, (round(min(0.95, max(0.05, cap / max(1, int(total_mib)))), 4) if cap > 0 else 0.0)
detect_oom_from_log = lambda text: bool(text and _OOM_RE.search(str(text)))
def parse_probe_output(host: str, stdout: str) -> list[RawGpuCard]:
    cards, procs, sec = [], {}, "gpu"
    for line in (ln.strip() for ln in str(stdout or "").splitlines() if ln.strip()):
        if line == "---PROCS---":
            sec = "proc"
            continue
        p = [x.strip() for x in line.split(",")]
        with suppress(ValueError):
            if sec == "gpu" and len(p) >= 7:
                cards.append(RawGpuCard(host, int(p[0]), p[1], p[2], int(p[3]), int(p[4]), int(p[5]), int(p[6])))
            elif sec == "proc" and len(p) >= 3:
                procs.setdefault(p[0], []).append(GpuProcess(int(p[1]), int(p[2]), p[3] if len(p) > 3 else "", p[4] if len(p) > 4 else ""))
    return [RawGpuCard(c.host, c.index, c.uuid, c.name, c.total_mib, c.used_mib, c.free_mib, c.util_pct, tuple(procs.get(c.uuid, ()))) for c in cards]
def probe_host_gpus(host: str, *, local_host: str | None = None, timeout: float = DEFAULT_PROBE_TIMEOUT_SEC, runner=subprocess.run) -> list[RawGpuCard]:
    script = "nvidia-smi --query-gpu=index,uuid,name,memory.total,memory.used,memory.free,utilization.gpu --format=csv,noheader,nounits; echo ---PROCS---; nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader,nounits"
    cmd = ["bash", "-lc", script] if host == (local_host or current_host()) else ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", SITES[host].host if host in SITES else host, script]
    res = runner(cmd, capture_output=True, text=True, timeout=timeout, check=False)
    return parse_probe_output(host, res.stdout) if res.returncode == 0 else []
def classify_card(card: RawGpuCard, *, need_gb: float = 0.0, reserve_gb=None, max_gb=None, allow_idle_serving=True, allow_active_share=False, allow_self_share=None, allow_other_share=None, legacy_idle_serving_only=False, self_user=DEFAULT_SELF_USER, max_share_util_pct=SHARE_MAX_UTIL_PCT, min_share_free_large_mib=SHARE_MIN_FREE_LARGE_MIB, min_share_free_small_mib=SHARE_MIN_FREE_SMALL_MIB, max_share_processes=MAX_SHARE_PROCESSES, excluded_hi=frozenset(), excluded_uuids=frozenset(), leased_hi=frozenset(), leased_uuids=frozenset(), borrow_slots=()) -> dict:
    deny, hi = (lambda r, cap=0: {"card": card, "eligible": False, "tier": None, "reason": r, "budget_mib": cap, "fraction": 0.0}), (card.host.lower(), card.index)
    if is_bad_card(card.host, card.index) or hi in excluded_hi or card.uuid in excluded_uuids:
        return deny("excluded_or_bad_card")
    if hi in leased_hi or card.uuid in leased_uuids:
        return deny("exclusive_lease_active")
    usable = max(0, card.free_mib - compute_reserve_mib(0, reserve_gb=reserve_gb) - GpuLedger.unallocated_borrow_mib(list(borrow_slots or ()), card.host, card.index, card.uuid))
    cap, frac = compute_budget_and_fraction(usable, card.total_mib, max_gb=max_gb)
    if cap < max(1024, int(round(max(0.0, float(need_gb or 0.0)) * 1024))):
        return deny("insufficient_vram", cap)
    base = {"card": card, "eligible": True, "budget_mib": cap, "usable_mib": usable, "fraction": frac}
    if not card.processes and card.used_mib <= 1024:
        return {**base, "tier": 0, "tier_name": "idle_dedicated"}
    if all(p.is_serving() for p in card.processes) and card.util_pct <= 5 and allow_idle_serving:
        return {**base, "tier": 1, "tier_name": "idle_serving"}
    if not legacy_idle_serving_only and card.util_pct <= max_share_util_pct and len(card.processes) <= max_share_processes:
        if card.processes and all(p.is_self_owner(self_user) for p in card.processes) and (allow_active_share if allow_self_share is None else bool(allow_self_share)):
            return {**base, "tier": 2, "tier_name": "self_share"}
        if allow_active_share if allow_other_share is None else bool(allow_other_share):
            return {**base, "tier": 3, "tier_name": "other_share"}
    return deny("busy_card", cap)
rank_eligible_cards = lambda cards, *, host_order=POOL_80G_HOSTS, min_preferred_usable_mib=None, max_tier=None: sorted([r for r in cards if r.get("eligible") and (max_tier is None or r["tier"] <= max_tier)], key=lambda r: (r["tier"], -r["budget_mib"], {h: i for i, h in enumerate(host_order)}.get(r["card"].host, 99), r["card"].util_pct, r["card"].index))
format_probe_table = lambda cards, host_results=(): "\n".join(["HOST   IDX  TIER            BUDGET_MIB  UTIL  REASON"] + [f"{r['card'].host:6s} {r['card'].index:3d}  {str(r.get('tier_name') or '-'):14s}  {int(r.get('budget_mib') or 0):10d}  {r['card'].util_pct:3d}%  {r.get('reason', 'ok')}" for r in cards])
def remove_container_fail_closed(docker: Docker, container_name: str) -> tuple[bool, str | None]:
    if not container_name:
        return True, None
    try:
        if (st := docker.stop(container_name)) == "removed":
            return True, None
        if st == "unknown" or docker.remove(container_name) is False:
            return False, f"cleanup_unverified:state={st}"
        if callable(getattr(docker, "inspect", None)) and docker.inspect(container_name) != "removed":
            return False, "cleanup_unverified:inspect_not_removed"
        return True, None
    except Exception as exc:
        return False, f"cleanup_unverified:{exc}"
class GpuJobRunner:
    def __init__(self, run_dir: Path, private_dir: Path, *, enabled=True, default_allow_idle_serving=False, self_user=DEFAULT_SELF_USER, min_free_gib=None, legacy_idle_serving_only=False, max_concurrent_jobs=DEFAULT_MAX_CONCURRENT_JOBS, image="gen2-dev:full", image_profile="full", public_mounts=None, assets=None, limits=None, ledger=None, deadline=None, clock=time.time, sleep=time.sleep, on_log=None, probe_host_fn=None, docker_factory=None, local_host=None):
        self.run_dir, self.private_dir, self.enabled, self.default_allow_idle_serving, self.self_user, self.legacy_idle_serving_only, self.max_concurrent_jobs, self.image, self.image_profile = Path(run_dir), Path(private_dir), bool(enabled), bool(default_allow_idle_serving), self_user, bool(legacy_idle_serving_only), max(1, int(max_concurrent_jobs)), image, image_profile
        self.public_mounts, self.assets, self.limits, self.ledger, self.deadline, self.clock, self.sleep, self.on_log, self._probe_host_fn, self.docker_factory, self.local_host = public_mounts, assets, limits, ledger, deadline, clock, sleep, on_log, (probe_host_fn or probe_host_gpus), docker_factory, local_host
        self.min_free_gib = min_free_gib
        self.dir, self._lock, self._jobs, self._procs = self.private_dir / "gpu_jobs", Lock(), {}, {}
        self.dir.mkdir(parents=True, mode=0o700, exist_ok=True)
    jobs_root = lambda self: self.dir
    def configure_runtime(self, **kw) -> None:
        for k, v in kw.items():
            if v is not None and k in ("enabled", "default_allow_idle_serving", "min_free_gib", "max_concurrent_jobs", "image", "image_profile", "public_mounts", "assets", "limits", "ledger", "deadline"):
                setattr(self, k, bool(v) if k in ("enabled", "default_allow_idle_serving") else (max(1, int(v)) if k == "max_concurrent_jobs" else v))
    def _make_docker(self, host: str) -> Docker:
        return self.docker_factory(host, self.image, self.image_profile) if self.docker_factory is not None else Docker(self.image, ssh=() if host == (self.local_host or current_host()) else (tuple(SITES[host].ssh) if host in SITES else ("ssh", "-o", "BatchMode=yes", host)), image_profile=self.image_profile)
    def _create_ephemeral_container(self, docker: Docker, *, host: str, container_name: str, command: list[str], scratch: Path, card: dict | None, timeout_sec: int) -> str:
        has_c = isinstance(card, dict) and card.get("uuid")
        asset_mounts = self.assets.mounts() if (self.assets is not None and hasattr(self.assets, "mounts")) else {}
        return docker.create(container_name, command, work=self.run_dir / "work", scratch=scratch, sockets=None, public=dict(self.public_mounts or {}), assets=asset_mounts, limits=self.limits or Limits(), lease={"gpu_uuid": card["uuid"], "gpu_uuids": [card["uuid"]]} if has_c else None, extra_env={"RSI_GPU_MAX_MIB": str(card["budget_mib"]), "RSI_GPU_HOST": str(host), "RSI_GPU_UUID": str(card["uuid"])} if has_c else {})
    def _ledger_busy(self) -> tuple[set[str], set[tuple[str, int]], list[dict]]:
        if not self.ledger:
            return set(), set(), []
        res_rows, slots = self.ledger.snapshot() if hasattr(self.ledger, "snapshot") else (self.ledger.active_leases(), [])
        return {u for r in res_rows for u in _row_uuids(r)}, {(str(r.get("host") or "").lower(), i) for r in res_rows for i in _row_indices(r)}, list(slots)
    def _effective_share_free_floors_mib(self):
        floor = round(float(self.min_free_gib or 0) * 1024)
        return max(SHARE_MIN_FREE_LARGE_MIB, floor), max(SHARE_MIN_FREE_SMALL_MIB, floor)
    def probe(self, *, need_gb=0.0, reserve_gb=None, max_gb=None, allow_idle_serving=None, allow_active_share=False, allow_self_share=None, allow_other_share=None, hosts=None, exclude_gpus=None) -> dict:
        ex_hi, ex_uu = parse_exclude_spec(exclude_gpus)
        l_uu, l_hi, slots = self._ledger_busy()
        ais = self.default_allow_idle_serving if allow_idle_serving is None else bool(allow_idle_serving)
        large, small = self._effective_share_free_floors_mib()
        rows = [classify_card(c, min_share_free_large_mib=large, min_share_free_small_mib=small, need_gb=need_gb, reserve_gb=reserve_gb, max_gb=max_gb, allow_idle_serving=ais, allow_active_share=allow_active_share, allow_self_share=allow_self_share, allow_other_share=allow_other_share, legacy_idle_serving_only=self.legacy_idle_serving_only, self_user=self.self_user, excluded_hi=ex_hi, excluded_uuids=ex_uu, leased_hi=l_hi, leased_uuids=l_uu, borrow_slots=slots) for h in (tuple(hosts) if hosts else POOL_80G_HOSTS) for result in [self._probe_host_fn(h)] for c in (result["cards"] if isinstance(result, dict) else result)]
        ranked = rank_eligible_cards(rows)
        return {"ok": True, "eligible_count": len(ranked), "table": format_probe_table(rows), "candidates": [{"host": r["card"].host, "index": r["card"].index, "uuid": r["card"].uuid, "tier": r["tier_name"], "budget_mib": r["budget_mib"], "usable_mib": r["usable_mib"], "fraction": r["fraction"]} for r in ranked]}
    def submit(self, data: dict) -> dict:
        if not self.enabled:
            raise PermissionError("gpu borrowing is disabled")
        if not (cmd_str := str(data.get("command") or "").strip()):
            raise ValueError("command is required")
        t_sec, need_mib = int(data.get("timeout_sec") or 1800), max(1024, int(round(max(0.0, float(data.get("need_gb") or 0.0)) * 1024)))
        with self._lock:
            if sum(1 for j in self._jobs.values() if j["state"] in ("queued", "running")) >= self.max_concurrent_jobs:
                raise RuntimeError("max concurrent GPU jobs reached")
            cands, pick, slot_id, jid = self.probe(need_gb=data.get("need_gb", 0.0), reserve_gb=data.get("reserve_gb"), max_gb=data.get("max_gb"), hosts=data.get("hosts"), exclude_gpus=data.get("exclude_gpus"))["candidates"], None, None, "gpu-" + uuid4().hex[:10]
            cname = f"gen2-gpu-{jid}"
            for cand in cands:
                if self.ledger is not None and hasattr(self.ledger, "reserve_borrow_slot"):
                    try:
                        slot_id, adm, _ = self.ledger.reserve_borrow_slot(host=cand["host"], gpu_index=cand["index"], gpu_uuid=cand["uuid"], job_id=jid, run_id=self.run_dir.name, container_name=cname, fresh_usable_mib=int(cand.get("usable_mib") or cand["budget_mib"]), requested_budget_mib=int(cand["budget_mib"]), need_mib=need_mib, expires_at=float(self.clock()) + t_sec + 120.0)
                        cand = {**cand, "budget_mib": adm}
                    except TargetBusy:
                        continue
                pick = cand
                break
            if pick is None:
                raise RuntimeError("no eligible GPU available")
            lp = self.dir / f"{jid}.log"
            job = {"id": jid, "state": "running", "host": pick["host"], "gpu_uuid": pick["uuid"], "gpu_index": pick["index"], "budget_mib": pick["budget_mib"], "container_name": cname, "slot_id": slot_id, "command": cmd_str, "log_path": str(lp), "started_at": utc_iso(self.clock()), "exit_code": None, "oom_detected": False}
            self._jobs[jid] = job
            write_object(self.dir / f"{jid}.json", job)
        Thread(target=self._run, args=(jid, pick, cmd_str, lp, t_sec, cname, slot_id), daemon=True).start()
        return {"ok": True, "job_id": jid, "host": pick["host"], "gpu_index": pick["index"], "gpu_uuid": pick["uuid"], "slot_id": slot_id, "state": "running"}
    def _release_slot_after_cleanup(self, host: str, cname: str, slot_id: str | None) -> tuple[bool, str | None]:
        ok, det = remove_container_fail_closed(self._make_docker(host), cname)
        if self.ledger is not None and slot_id:
            self.ledger.release_borrow_slot(slot_id) if ok else self.ledger.mark_borrow_slot_unverified(slot_id, det or "cleanup_unverified")
        return ok, det
    def _run(self, jid: str, pick: dict, cmd_str: str, lp: Path, timeout_sec: int, cname: str, slot_id: str | None) -> None:
        host, rc = pick["host"], -1
        is_local = host == (self.local_host or current_host())
        asset_flags = [tok for src, dst, ro in _normalize_mounts(self.assets.mounts() if (self.assets is not None and hasattr(self.assets, "mounts")) else ()) for tok in ("--mount", mount_arg(src, dst, ro, recursive_readonly=is_local))]
        dcmd = ["docker", "run", "--rm", "--name", cname, "--network=none", "--gpus", f"device={pick['uuid']}", "--mount", mount_arg(self.run_dir / "work", "/workspace", False), *asset_flags, "-w", "/workspace", self.image, "bash", "-lc", cmd_str]
        full = dcmd if is_local else ["ssh", "-o", "BatchMode=yes", SITES[host].host if host in SITES else host, " ".join(shlex.quote(c) for c in dcmd)]
        try:
            with lp.open("wb") as lf:
                proc = subprocess.Popen(full, stdout=lf, stderr=subprocess.STDOUT)
                with self._lock:
                    self._procs[jid] = proc
                try:
                    rc = proc.wait(timeout=timeout_sec)
                except subprocess.TimeoutExpired:
                    proc.terminate()
                    with suppress(Exception):
                        proc.wait(timeout=5)
                    rc = 124
        finally:
            rm_ok, rm_det = self._release_slot_after_cleanup(host, cname, slot_id)
            with self._lock:
                self._procs.pop(jid, None)
                self._jobs[jid].update({"state": "cancelled" if self._jobs[jid].get("state") == "cancelled" else ("completed" if rc == 0 else "failed"), "exit_code": rc, "cleanup_verified": rm_ok, "cleanup_error": rm_det, "oom_detected": detect_oom_from_log(lp.read_text(encoding="utf-8", errors="replace") if lp.is_file() else ""), "finished_at": utc_iso(self.clock())})
                write_object(self.dir / f"{jid}.json", self._jobs[jid])
    def status(self, job_id: str, *, log_offset=None, log_max_bytes: int = 65536) -> dict:
        jid = identifier(str(job_id or ""), "job_id")
        with self._lock:
            job = dict(self._jobs.get(jid) or read_object(self.dir / f"{jid}.json", "gpu job"))
        if (lp := Path(job["log_path"])).is_file():
            raw, off = lp.read_bytes(), int(log_offset or 0)
            job.update({"log_chunk": redact_text(raw[off : off + int(log_max_bytes)].decode("utf-8", "replace")), "log_size": len(raw)})
        return {"ok": True, **job}
    def cancel(self, job_id: str) -> dict:
        jid = identifier(str(job_id or ""), "job_id")
        with self._lock:
            proc, job = self._procs.get(jid), self._jobs.get(jid)
            if proc and proc.poll() is None:
                with suppress(OSError):
                    proc.terminate()
            if job is not None:
                job["state"] = "cancelled"
        rm_ok, rm_det = self._release_slot_after_cleanup(job["host"], job["container_name"], job.get("slot_id")) if (job is not None and job.get("container_name")) else (True, None)
        if job is not None:
            with self._lock:
                job.update(cleanup_verified=rm_ok, cleanup_error=rm_det)
                write_object(self.dir / f"{jid}.json", job)
        return {"ok": True, "job_id": jid, "state": "cancelled", "cleanup_verified": rm_ok, "cleanup_error": rm_det}
    def list_jobs(self) -> dict:
        with self._lock:
            return {"ok": True, "jobs": [dict(j) for j in self._jobs.values()]}
    close = lambda self: [self.cancel(jid) for jid in list(self._procs)] and None
