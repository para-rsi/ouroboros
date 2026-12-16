"""G1 external subagent archive sidecar: strict exit proofs, live Docker checks, atomic publish."""
from __future__ import annotations
from collections import namedtuple
from dataclasses import field, make_dataclass
import json, os, secrets, shlex, shutil, stat, subprocess, tempfile
from pathlib import Path
from typing import Any
from . import common as _c

D = dict[str, Any]
CORE_SUBAGENT_FILES = ("session.jsonl", "events.jsonl", "stderr.log", "meta.json")
ALLOWED_SUBAGENT_FILES = frozenset({*CORE_SUBAGENT_FILES, "summary.json", "system-prompt.md", "INBOX.md", "steering.jsonl"})
EXCLUDED_SUBAGENT_SECRET_FILES, IGNORED_SUBAGENT_CONFIG_DIRS = frozenset({"models.json", "alt-worker-state.json", "alt_worker_state.json"}), frozenset({"agent-dir"})
RESERVED_ARCHIVE_FILENAME, ARCHIVE_SCHEMA_VERSION, RESCUE_MANIFEST_SCHEMA_VERSION = "ARCHIVED.json", "subagent-archive-receipt-v1", "subagent-rescue-manifest-v1"
SEALED_READY_MARKER_FILENAME, SEALED_READY_MARKER_SCHEMA = "SEALED_READY_FOR_RESCUE.json", "sealed-ready-v0.1.2"
TERMINAL_SUBAGENT_STATUSES = frozenset({"completed", "failed", "stopped", "cancelled", "canceled", "timed_out", "timeout", "error"})
_CLOSEOUT_KEYS = frozenset({"refs", "seats", "beats_t0", "dev_score", "winner_id", "final_action", "seal", "closeout", "official_grade", "run_id"})
DEFAULT_ALLOWED_SCRATCH_ROOTS = _c.DEFAULT_ALLOWED_SCRATCH_ROOTS

class SidecarError(RuntimeError): """Sidecar error."""
class TransportError(SidecarError): """Retryable transport error."""
class TransportVerificationError(SidecarError): """Verification/confinement error."""
class ArchiveConflictError(SidecarError): """Archive conflict error."""

SourceFileSpec = namedtuple("SourceFileSpec", ("name", "size", "sha256"))
SourceJobSpec = namedtuple("SourceJobSpec", ("job_id", "files"))
ScratchScanResult = make_dataclass("ScratchScanResult", [("exists", bool), ("has_subagents_dir", bool), ("jobs", dict), ("error", Any, None), ("extra_top_level_entries", tuple, ()), ("extra_subagents_entries", tuple, ()), ("non_regular_job_entries", dict, field(default_factory=dict))], frozen=True)
RunDiscoveryRecord = make_dataclass("RunDiscoveryRecord", [("run_id", str), ("state_dir", Path), ("run_path", Any), ("host", Any), ("lane", str), ("scratch", Any), ("phase", Any), ("box_stopped", Any), ("writer_exited_at", Any), ("container_name", Any), ("container_id", Any), ("status", str), ("exit_proof", Any), ("exit_proof_details", dict, field(default_factory=dict)), ("skip_reason", Any, None), ("strict_exit_proof_status", Any, None), ("preserved_l0_jobs", int, 0)])

class WorkerTransport:
    def list_running_containers(self, host: str) -> set[str] | None: raise TypeError("unimplemented")
    def container_is_running(self, host: str, container_ref: str) -> bool | None: raise TypeError("unimplemented")
    def list_container_mount_sources(self, host: str) -> dict[str, set[str]] | None: return {}
    def inspect_scratch_jobs(self, host: str, scratch_path: str) -> ScratchScanResult: raise TypeError("unimplemented")
    def pull_job_to_staging(self, host: str, scratch_path: str, job_id: str, staging_dir: Path, file_names: list[str]) -> None: raise TypeError("unimplemented")

def _ctr_match(rset: set[str], cids: list[str]) -> bool:
    return any(c == x or c.startswith(x) or x.startswith(c) for c in rset for x in cids)

def _validate_scratch(scratch_path: str, allowed_roots: tuple[Path, ...], *, check_fs: bool = False) -> Path:
    if not isinstance(scratch_path, str) or not scratch_path or not Path(scratch_path).is_absolute() or ".." in Path(scratch_path).parts:
        raise TransportVerificationError(f"Invalid scratch path: {scratch_path!r}")
    norm = Path(os.path.normpath(scratch_path))
    if (matched := next((r for r in (Path(os.path.normpath(str(x))) for x in allowed_roots) if norm.is_relative_to(r) and norm != r), None)) is None:
        raise TransportVerificationError(f"Scratch escapes allowed roots: {scratch_path!r}")
    if not check_fs:
        return norm
    try:
        _c.validate_no_symlink_ancestors(norm)
    except ValueError as exc:
        raise TransportVerificationError(f"Symlink in scratch path: {exc}") from exc
    if not (res := norm.resolve()).is_relative_to(matched.resolve()):
        raise TransportVerificationError(f"Resolved scratch escapes allowed root: {res}")
    return res

def _scan_local_scratch(sr: Path) -> ScratchScanResult:
    if not sr.exists() or not sr.is_dir():
        return ScratchScanResult(False, False, {}, error=None if not sr.exists() else "scratch_not_dir")
    et, sd = tuple(e.name for e in sorted(sr.iterdir(), key=lambda p: p.name) if e.name != "subagents"), sr / "subagents"
    if sd.is_symlink() or not sd.is_dir():
        return ScratchScanResult(True, False, {}, error="subagents_symlink_rejected" if sd.is_symlink() else None, extra_top_level_entries=et)
    jobs, es, nr = {}, [], {}
    for jd in sorted(sd.iterdir(), key=lambda p: p.name):
        if jd.is_symlink() or not jd.is_dir():
            es.append(jd.name)
            continue
        fs, bad = {}, []
        for fp in sorted(jd.iterdir(), key=lambda p: p.name):
            fn = fp.name
            try:
                st = os.lstat(fp)
            except OSError:
                bad.append(fn)
                continue
            if (fn in IGNORED_SUBAGENT_CONFIG_DIRS and stat.S_ISDIR(st.st_mode)) or (fn in EXCLUDED_SUBAGENT_SECRET_FILES and stat.S_ISREG(st.st_mode)):
                continue
            if not stat.S_ISREG(st.st_mode) or (fn != RESERVED_ARCHIVE_FILENAME and fn not in ALLOWED_SUBAGENT_FILES):
                bad.append(fn)
            else:
                fs[fn] = SourceFileSpec(fn, int(st.st_size), _c.sha256_file(fp))
        if bad:
            nr[jd.name] = tuple(bad)
        jobs[jd.name] = SourceJobSpec(jd.name, fs)
    return ScratchScanResult(True, True, jobs, extra_top_level_entries=et, extra_subagents_entries=tuple(es), non_regular_job_entries=nr)

class LocalAndSshTransport(WorkerTransport):
    def __init__(self, *, local_host: str | None = None, sites: dict[str, _c.WorkerSite] | None = None, allowed_scratch_roots: tuple[Path, ...] = DEFAULT_ALLOWED_SCRATCH_ROOTS, bwlimit_kbps: int = 50000, ssh_timeout_sec: int = 15, scan_timeout_sec: int = 300, rsync_timeout_sec: int = 600) -> None:
        self.sites, self.allowed_scratch_roots = (dict(_c.WORKER_SITES) if sites is None else sites), tuple(Path(r) for r in allowed_scratch_roots)
        self.local_host, self.bwlimit_kbps, self.ssh_timeout_sec, self.scan_timeout_sec, self.rsync_timeout_sec = (_c.detect_local_host_key(self.sites) if local_host is None else local_host), int(bwlimit_kbps), int(ssh_timeout_sec), int(scan_timeout_sec), int(rsync_timeout_sec)
    def _is_local(self, host: str) -> bool:
        return bool(self.local_host and host == self.local_host)
    def _run(self, host: str, cmd: list[str], *, timeout: int) -> subprocess.CompletedProcess[str]:
        try:
            return subprocess.run(cmd if self._is_local(host) else [*self.sites[host].ssh_base_cmd(connect_timeout=min(timeout, 15)), shlex.join(cmd)], capture_output=True, text=True, timeout=timeout, check=False)
        except Exception as exc:
            raise TransportError(f"Command failed on {host}: {exc}") from exc
    def _known(self, host: str) -> bool:
        return self._is_local(host) or host in self.sites
    def list_running_containers(self, host: str) -> set[str] | None:
        try:
            cp = self._run(host, ["docker", "ps", "--format", "{{.ID}}\t{{.Names}}"], timeout=self.ssh_timeout_sec) if self._known(host) else None
            return {tok for ln in cp.stdout.splitlines() for tok in ln.strip().split("\t") if tok} if (cp and cp.returncode == 0) else None
        except TransportError:
            return None
    def container_is_running(self, host: str, container_ref: str) -> bool | None:
        return None if (ctrs := self.list_running_containers(host)) is None else _ctr_match(ctrs, [container_ref])
    def list_container_mount_sources(self, host: str) -> dict[str, set[str]] | None:
        try:
            if not self._known(host) or (cp := self._run(host, ["docker", "ps", "-q"], timeout=self.ssh_timeout_sec)).returncode != 0:
                return None
            if not (ids := [x.strip() for x in cp.stdout.splitlines() if x.strip()]):
                return {}
            ins = self._run(host, ["docker", "inspect", *ids], timeout=self.ssh_timeout_sec)
            return {str(it.get("Name") or it.get("Id") or "").lstrip("/"): {str(m["Source"]) for m in (it.get("Mounts") or []) if isinstance(m, dict) and m.get("Source")} for it in json.loads(ins.stdout) if isinstance(it, dict)} if ins.returncode == 0 else None
        except Exception:
            return None
    def inspect_scratch_jobs(self, host: str, scratch_path: str) -> ScratchScanResult:
        try:
            sr = _validate_scratch(scratch_path, self.allowed_scratch_roots, check_fs=self._is_local(host))
        except TransportVerificationError as exc:
            return ScratchScanResult(False, False, {}, error=str(exc))
        if self._is_local(host):
            return _scan_local_scratch(sr)
        if host not in self.sites:
            raise TransportError(f"Unknown worker host: {host}")
        code = "import json,pathlib,sys\nfrom trajectory_ops.sidecar import _scan_local_scratch\nr=_scan_local_scratch(pathlib.Path(sys.argv[1]))\nprint(json.dumps({'exists':r.exists,'has_subagents_dir':r.has_subagents_dir,'error':r.error,'extra_top_level_entries':list(r.extra_top_level_entries),'extra_subagents_entries':list(r.extra_subagents_entries),'non_regular_job_entries':{k:list(v) for k,v in r.non_regular_job_entries.items()},'jobs':{j:{n:{'name':f.name,'size':f.size,'sha256':f.sha256} for n,f in sp.files.items()} for j,sp in r.jobs.items()}}))"
        if (cp := self._run(host, ["python3", "-c", code, str(sr)], timeout=self.scan_timeout_sec)).returncode != 0:
            raise TransportError(f"Remote scan failed on {host}: {cp.stderr.strip()[:200]}")
        d = json.loads(cp.stdout)
        return ScratchScanResult(bool(d.get("exists")), bool(d.get("has_subagents_dir")), {j: SourceJobSpec(j, {n: SourceFileSpec(f["name"], int(f["size"]), str(f["sha256"])) for n, f in fm.items()}) for j, fm in (d.get("jobs") or {}).items()}, error=d.get("error"), extra_top_level_entries=tuple(d.get("extra_top_level_entries") or ()), extra_subagents_entries=tuple(d.get("extra_subagents_entries") or ()), non_regular_job_entries={k: tuple(v) for k, v in (d.get("non_regular_job_entries") or {}).items()})
    def pull_job_to_staging(self, host: str, scratch_path: str, job_id: str, staging_dir: Path, file_names: list[str]) -> None:
        _c.validate_single_segment(job_id, "job_id")
        sr = _validate_scratch(scratch_path, self.allowed_scratch_roots, check_fs=self._is_local(host))
        _c.ensure_private_dir(staging_dir)
        for fn in file_names:
            _c.validate_single_segment(fn, "subagent_file")
            if fn in EXCLUDED_SUBAGENT_SECRET_FILES or fn not in ALLOWED_SUBAGENT_FILES:
                raise TransportVerificationError(f"Refusing non-whitelisted or secret file: {fn}")
        if self._is_local(host):
            _c.assert_confined_to(jdir := sr / "subagents" / job_id, sr, allow_missing_leaf=False)
            for fn in file_names:
                raw, _, err = _c.read_nonblocking_bounded(jdir / fn, 256 * 1024 * 1024)
                if err is not None or raw is None:
                    raise TransportVerificationError(f"Unreadable or non-regular source file {fn}: {err}")
                (dp := staging_dir / fn).write_bytes(raw)
                os.chmod(dp, 0o600)
            return
        site = self.sites[host]
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False) as tf:
            tf.write("\n".join(file_names) + "\n")
            flist = tf.name
        try:
            cp = subprocess.run(["rsync", "-a", "--no-links", "--safe-links", f"--bwlimit={self.bwlimit_kbps}", f"--files-from={flist}", "-e", shlex.join(site.ssh_options_cmd(connect_timeout=min(self.ssh_timeout_sec, 15))), f"{site.user}@{site.ip}:{sr}/subagents/{job_id}/", f"{staging_dir}/"], capture_output=True, text=True, timeout=self.rsync_timeout_sec, check=False)
            if cp.returncode != 0:
                raise TransportError(f"rsync failed from {host}: {cp.stderr.strip()[:200]}")
        finally:
            Path(flist).unlink(missing_ok=True)

def validate_jsonl_file(path: Path) -> D:
    raws = Path(path).read_bytes().splitlines(keepends=True)
    valid, off, trunc, corrupt, non_empty = 0, 0, None, [], 0
    last_ne = max((i for i, r in enumerate(raws) if r.strip()), default=-1)
    for i, raw in enumerate(raws):
        if raw.strip():
            non_empty += 1
            try:
                json.loads(raw.decode("utf-8"))
                valid += 1
            except (UnicodeDecodeError, ValueError) as exc:
                info = {"line_number": i + 1, "byte_offset": off, "byte_length": len(raw), "has_trailing_newline": (has_nl := raw.endswith((b"\n", b"\r"))), "error": str(exc)[:200]}
                if i == last_ne and i == len(raws) - 1 and not has_nl:
                    trunc = info
                else:
                    corrupt.append(info)
        off += len(raw)
    return {"total_lines": len(raws), "non_empty_lines": non_empty, "valid_lines": valid, "truncated_tail_line": trunc, "corrupt_middle_lines": corrupt}

def index_parent_session_links(run_path: Path | None) -> D:
    from .session_reader import DEFAULT_CHUNK_SIZE, inspect_parent_session, iter_parent_session_chunks
    plan = inspect_parent_session(run_path)
    if not plan.files:
        return {"session_files": [], "starts": {}, "dones": {}, "incomplete": plan.incomplete}
    tcalls, starts, dones, stats, rp = {}, {}, {}, {}, (Path(run_path) if run_path else None)
    for chunk, _ in iter_parent_session_chunks(run_path, chunk_size=DEFAULT_CHUNK_SIZE, plan_out=stats):
        for it in chunk:
            rec, sf = it.record, (str(rp / it.source_relpath) if rp else it.source_relpath)
            if rec.get("type") == "custom_message" and rec.get("customType") == "subagent_done" and isinstance(det := rec.get("details"), dict) and isinstance(det.get("job_id"), str):
                dones[det["job_id"]] = {"session_file": sf, "line_number": it.global_line_no, "generation": it.generation, "session_id": it.session_id, "status": det.get("status"), "exit_code": det.get("exit_code")}
            elif isinstance(msg := rec.get("message"), dict):
                if msg.get("role") == "assistant" and isinstance(msg.get("content"), list):
                    tcalls.update({x["id"]: {"session_file": sf, "line_number": it.global_line_no, "generation": it.generation, "toolCallId": x["id"]} for x in msg["content"] if isinstance(x, dict) and x.get("type") == "toolCall" and x.get("name") == "subagent_start" and isinstance(x.get("id"), str)})
                elif msg.get("role") == "toolResult" and isinstance(det := msg.get("details"), dict) and isinstance(det.get("job_id"), str) and (msg.get("toolName") == "subagent_start" or (isinstance(msg.get("toolCallId"), str) and msg["toolCallId"] in tcalls)):
                    tcid = msg.get("toolCallId")
                    hit = tcalls.get(tcid) if isinstance(tcid, str) else None
                    starts[det["job_id"]] = {"session_file": sf, "result_line_number": it.global_line_no, "generation": it.generation, "session_id": it.session_id, "toolCallId": tcid, "call_found": hit is not None, "call_line_number": hit["line_number"] if hit else None}
    return {"session_files": [str(p) for p in plan.files], "starts": starts, "dones": dones, "incomplete": bool(stats.get("incomplete", plan.incomplete))}

def discover_runs(state_root: Path = _c.DEFAULT_STATE_ROOT, *, transport: WorkerTransport | None = None, protected_run_ids: set[str] | frozenset[str] = frozenset(), lane_filter: str | None = None, live_lake_root: Path = _c.DEFAULT_LIVE_LAKE_ROOT, research_lake_root: Path = _c.DEFAULT_RESEARCH_LAKE_ROOT) -> list[RunDiscoveryRecord]:
    if lane_filter is not None:
        _c.validate_lane(lane_filter)
    out, raw_entries, superseded_by = [], [], {}
    for sdir in (sorted(Path(state_root).iterdir(), key=lambda p: p.name) if Path(state_root).is_dir() else ()):
        if not _c.is_regular_dir(sdir):
            continue
        if (rid := sdir.name) in protected_run_ids:
            out.append(RunDiscoveryRecord(rid, sdir, None, None, "live", None, None, None, None, None, None, "skipped_active", None, skip_reason="protected_run_id"))
            continue
        if (rdoc := _c.read_regular_json(sdir / "RUN.json")) is None:
            continue
        jdoc, raw_rid = _c.read_regular_json(sdir / "JUDGE.json") or {}, str(rdoc.get("run_id") or rid)
        rp = Path(rdoc["run_path"]) if isinstance(rdoc.get("run_path"), str) and rdoc["run_path"] else None
        if rp and isinstance(man := _c.read_regular_json(rp / "RUN_MANIFEST.json"), dict) and isinstance(rf := man.get("resumed_from"), dict) and isinstance(pr := rf.get("prior_run_id"), str) and pr:
            superseded_by[pr] = raw_rid
        raw_entries.append((raw_rid, sdir, rdoc, jdoc, rp))
    for rid, sdir, rdoc, jdoc, rp in raw_entries:
        lane = _c.infer_lane(rid, jdoc, rdoc)
        if lane_filter and lane != lane_filter:
            continue
        host, scratch, phase = (str(rdoc.get("host") or rdoc.get("worker_host") or "") or None), (str(rdoc.get("scratch") or rdoc.get("scratch_dir") or "") or None), (str(rdoc.get("phase") or "") or None)
        bstop, wexit = (rdoc["box_stopped"] if isinstance(rdoc.get("box_stopped"), bool) else None), (float(rdoc["writer_exited_at"]) if _c.is_finite_number(rdoc.get("writer_exited_at"), positive=True) else None)
        cname, cid = (str(rdoc.get("container_name") or "") or None), (str(rdoc.get("container_id") or "") or None)
        rec = RunDiscoveryRecord(rid, sdir, rp, host, lane, scratch, phase, bstop, wexit, cname, cid, "pending_verification", None)
        try:
            _c.validate_single_segment(rid, "run_id")
        except ValueError:
            rec.skip_reason = "invalid_run_id"
            out.append(rec)
            continue
        lake, cids, running = (Path(research_lake_root) if lane == "research_dev" else Path(live_lake_root)), [x for x in (cid, cname) if x], None
        if transport is not None and host:
            rset = transport.list_running_containers(host)
            running = (None if rset is None else _ctr_match(rset, cids)) if cids else None
        if running is True or (running is None and transport is not None and host and cids):
            rec.status, rec.skip_reason = "skipped_active", ("container_still_running" if running is True else "docker_status_indeterminate")
        else:
            closeouts = [str(d / fn) for d in ([sdir / "host", rp] if rp else [sdir / "host"]) for fn in ("SEAL.json", "FINAL_CLOSEOUT.json", "DELIVERY.json", "RESULT.json") if isinstance(doc := _c.read_regular_json(d / fn), dict) and any(k in doc for k in _CLOSEOUT_KEYS)]
            mk = _c.read_regular_json(sdir / "host" / SEALED_READY_MARKER_FILENAME)
            if isinstance(mk, dict) and mk.get("schema") == SEALED_READY_MARKER_SCHEMA and mk.get("run_id") == rid and (bstop is True or running is False):
                rec.status, rec.exit_proof, rec.exit_proof_details = "verified_exited", "sealed_ready_for_rescue", {"marker_schema": SEALED_READY_MARKER_SCHEMA}
            elif bstop is True and wexit is not None and (phase == "sealed" or closeouts):
                rec.status, rec.exit_proof, rec.exit_proof_details = "verified_exited", "sealed_closeout", {"closeouts": closeouts}
            elif rid in superseded_by or rdoc.get("superseded") is True:
                if not cids:
                    rec.skip_reason = "superseded_but_missing_locatable_container_identity"
                elif running is False or bstop is True:
                    rec.status, rec.exit_proof = "verified_exited", "superseded_and_container_absent"
                else:
                    rec.skip_reason = "superseded_container_status_unverified"
            else:
                rd = lake / "l0/subagents" / lane / rid
                if (prev_l0 := sum(1 for p in rd.iterdir() if _c.is_regular_dir(p) and _c.is_regular_file(p / RESERVED_ARCHIVE_FILENAME)) if _c.is_regular_dir(rd) else 0) > 0:
                    rec.strict_exit_proof_status, rec.preserved_l0_jobs = "weak_exit_legacy_preserved", prev_l0
                rec.skip_reason = "unsealed_or_missing_exit_proof"
        out.append(rec)
    return out

def _empty_totals() -> dict[str, int]:
    return dict.fromkeys(("archived_ok", "skipped_already_archived", "failed_retryable", "conflict_preserved_existing", "tier_A", "tier_B", "tier_incomplete", "sha_verified_jobs", "total_bytes", "missing_parent_done_jobs", "corroborated_terminal_jobs", "uncorroborated_missing_parent_done_jobs"), 0)

def _build_receipt(rec: RunDiscoveryRecord, jid: str, fspecs: dict[str, SourceFileSpec], stg: Path, p_idx: D) -> D:
    jint = {fn: validate_jsonl_file(stg / fn) for fn in sorted(fspecs) if fn.endswith(".jsonl")}
    meta_obj, sum_obj = (_c.read_regular_json(stg / "meta.json") if "meta.json" in fspecs else None), (_c.read_regular_json(stg / "summary.json") if "summary.json" in fspecs else None)
    tier = "incomplete" if (any(f not in fspecs for f in CORE_SUBAGENT_FILES) or meta_obj is None or any(v["corrupt_middle_lines"] for v in jint.values())) else ("B" if any(v["truncated_tail_line"] is not None for v in jint.values()) else "A")
    s_bound, s_mis, m_bound = isinstance(sum_obj, dict) and sum_obj.get("job_id") == jid, isinstance(sum_obj, dict) and sum_obj.get("job_id") != jid, isinstance(meta_obj, dict) and meta_obj.get("job_id") == jid
    c_name, c_src, c_bound = ("summary.json", sum_obj, True) if s_bound else (("meta.json", meta_obj, True) if (not s_mis and m_bound) else (None, {}, False))
    cst, cec, d_info = c_src.get("status"), c_src.get("exit_code"), p_idx["dones"].get(jid)
    c_term, miss_done = bool(c_bound and ((isinstance(cst, str) and cst.lower() in TERMINAL_SUBAGENT_STATUSES) or cec is not None)), d_info is None
    return {"schema": ARCHIVE_SCHEMA_VERSION, "archived_at_utc": _c.utc_now(), "lane": rec.lane, "run_id": rec.run_id, "job_id": jid, "source_host": rec.host, "source_scratch": rec.scratch, "exit_proof": rec.exit_proof, "tier": tier, "jsonl_integrity": jint, "files": [{"name": n, "size": fspecs[n].size, "sha256": fspecs[n].sha256} for n in sorted(fspecs)], "parent_link": {"parent_session_files": p_idx["session_files"], "found_start": jid in p_idx["starts"], "start_info": p_idx["starts"].get(jid), "found_done": not miss_done, "done_info": d_info, "missing_parent_done": miss_done, "child_terminal_corroborated": c_term if miss_done else None, "child_terminal_proof": {"source": c_name, "job_id_bound": c_bound, "summary_job_id_mismatch": s_mis, "status": cst, "exit_code": cec, "finished_at": c_src.get("finished_at")}}}

def run_sidecar_archive(*, state_root: Path = _c.DEFAULT_STATE_ROOT, live_lake_root: Path = _c.DEFAULT_LIVE_LAKE_ROOT, research_lake_root: Path = _c.DEFAULT_RESEARCH_LAKE_ROOT, transport: WorkerTransport, protected_run_ids: set[str] | frozenset[str] = frozenset(), lane_filter: str | None = None, dry_run: bool = False, write_manifest: bool = True) -> D:
    recs = discover_runs(state_root, transport=transport, protected_run_ids=protected_run_ids, lane_filter=lane_filter, live_lake_root=live_lake_root, research_lake_root=research_lake_root)
    _im = lambda: {"schema": RESCUE_MANIFEST_SCHEMA_VERSION, "generated_at_utc": _c.utc_now(), "dry_run": dry_run, "totals": _empty_totals(), "by_host": {}, "jobs": [], "skipped_active": [], "pending_verification": [], "errors": []}
    overall, by_lane = _im(), {"live": _im(), "research_dev": _im()}
    def _push(tgts: tuple[D, ...], bucket: str, item: D) -> None:
        for m in tgts:
            m[bucket].append(item)
    def _stat(tgts: tuple[D, ...], host: str | None, key: str, rcpt: D | None = None, err: D | None = None) -> None:
        for m in tgts:
            for b in (m["totals"], m["by_host"].setdefault(host or "unknown", _empty_totals())):
                b[key] += 1
                if rcpt is not None:
                    if (t := rcpt.get("tier")) in ("A", "B", "incomplete"):
                        b[f"tier_{t}"] += 1
                    b["sha_verified_jobs"] += 1
                    b["total_bytes"] += sum(int(f.get("size") or 0) for f in (rcpt.get("files") or []) if isinstance(f, dict))
                    if (pl := rcpt.get("parent_link") or {}).get("missing_parent_done"):
                        b["missing_parent_done_jobs"] += 1
                        b["corroborated_terminal_jobs" if pl.get("child_terminal_corroborated") else "uncorroborated_missing_parent_done_jobs"] += 1
            if err is not None:
                m["errors"].append(err)
    for rec in recs:
        tgts = (overall, by_lane[rec.lane])
        if rec.status == "skipped_active":
            _push(tgts, "skipped_active", {"run_id": rec.run_id, "host": rec.host, "lane": rec.lane, "skip_reason": rec.skip_reason})
            continue
        if rec.status != "verified_exited" or not rec.host or not rec.scratch:
            _push(tgts, "pending_verification", {"run_id": rec.run_id, "host": rec.host, "lane": rec.lane, "skip_reason": rec.skip_reason or "missing_host_or_scratch", "strict_exit_proof_status": rec.strict_exit_proof_status, "preserved_l0_jobs": rec.preserved_l0_jobs})
            continue
        if (cids := [x for x in (rec.container_id, rec.container_name) if x]) and ((rset := transport.list_running_containers(rec.host)) is None or _ctr_match(rset, cids) or any(transport.container_is_running(rec.host, x) is not False for x in cids)):
            _push(tgts, "skipped_active", {"run_id": rec.run_id, "host": rec.host, "lane": rec.lane, "skip_reason": "container_reappeared_on_pre_pull_recheck"})
            continue
        lake = Path(research_lake_root) if rec.lane == "research_dev" else Path(live_lake_root)
        stg_root = lake / ".staging"
        for stale in (stg_root.iterdir() if (not dry_run and _c.is_regular_dir(stg_root)) else ()):
            if stale.name.startswith(f"{rec.run_id}__"):
                shutil.rmtree(stale, ignore_errors=True)
        try:
            scan = transport.inspect_scratch_jobs(rec.host, rec.scratch)
        except TransportError as exc:
            _stat(tgts, rec.host, "failed_retryable", err={"run_id": rec.run_id, "host": rec.host, "lane": rec.lane, "retryable": True, "error": f"transport_error_during_scan:{exc}"})
            continue
        if scan.error or not scan.exists or not scan.has_subagents_dir:
            if scan.error:
                _stat(tgts, rec.host, "failed_retryable", err={"run_id": rec.run_id, "host": rec.host, "lane": rec.lane, "retryable": True, "error": scan.error})
            continue
        p_idx = index_parent_session_links(rec.run_path)
        for jid, jspec in sorted(scan.jobs.items()):
            pub_dir = lake / "l0/subagents" / rec.lane / rec.run_id / jid
            if RESERVED_ARCHIVE_FILENAME in jspec.files:
                _stat(tgts, rec.host, "failed_retryable", err={"run_id": rec.run_id, "job_id": jid, "host": rec.host, "retryable": True, "error": f"source_contains_reserved_filename:{RESERVED_ARCHIVE_FILENAME}"})
                continue
            if not (fnames := sorted(n for n in jspec.files if n in ALLOWED_SUBAGENT_FILES)) or dry_run:
                continue
            _c.ensure_private_dir(pub_dir.parent, confined_root=lake)
            with _c.file_lock(pub_dir.parent / f".{jid}.archive.lock", confined_root=lake):
                if _c.is_regular_file(pub_dir / RESERVED_ARCHIVE_FILENAME):
                    ex = _c.read_regular_json(pub_dir / RESERVED_ARCHIVE_FILENAME) or {}
                    ex_shas = {f["name"]: f["sha256"] for f in (ex.get("files") or []) if isinstance(f, dict)}
                    if ex_shas == {n: jspec.files[n].sha256 for n in fnames}:
                        _stat(tgts, rec.host, "skipped_already_archived", rcpt=ex)
                    else:
                        _c.atomic_write_json(lake / ".conflicts" / f"{rec.run_id}__{jid}__{secrets.token_hex(4)}.json", {"run_id": rec.run_id, "job_id": jid, "existing_shas": ex_shas, "incoming_shas": {n: jspec.files[n].sha256 for n in fnames}}, confined_root=lake)
                        _stat(tgts, rec.host, "conflict_preserved_existing")
                    continue
                stg = _c.ensure_private_dir(stg_root / f"{rec.run_id}__{jid}__{os.getpid()}_{secrets.token_hex(4)}", confined_root=lake)
                try:
                    transport.pull_job_to_staging(rec.host, rec.scratch, jid, stg, fnames)
                    if (got := {p.name for p in stg.iterdir()}) != set(fnames):
                        raise TransportVerificationError(f"Exact file set mismatch: got={sorted(got)} expected={fnames}")
                    if any(not _c.is_regular_file(fp := stg / fn) or _c.sha256_file(fp) != jspec.files[fn].sha256 or fp.stat().st_size != jspec.files[fn].size for fn in fnames):
                        raise TransportVerificationError(f"SHA/size mismatch on {jid}")
                    receipt = _build_receipt(rec, jid, {n: jspec.files[n] for n in fnames}, stg, p_idx)
                    _c.atomic_write_json(stg / RESERVED_ARCHIVE_FILENAME, receipt, mode=0o600, confined_root=stg)
                    _c.chmod_tree_private(stg)
                    os.rename(stg, pub_dir)
                    _stat(tgts, rec.host, "archived_ok", rcpt=receipt)
                    _push(tgts, "jobs", {"run_id": rec.run_id, "job_id": jid, "host": rec.host, "tier": receipt["tier"]})
                except (TransportError, TransportVerificationError, OSError) as exc:
                    shutil.rmtree(stg, ignore_errors=True)
                    _stat(tgts, rec.host, "failed_retryable", err={"run_id": rec.run_id, "job_id": jid, "host": rec.host, "retryable": True, "error": str(exc)})
    if not dry_run and write_manifest:
        for lname, lake in (("live", Path(live_lake_root)), ("research_dev", Path(research_lake_root))):
            if lane_filter is None or lane_filter == lname:
                _c.atomic_write_json(lake / "l0/subagents/RESCUE_MANIFEST.json", by_lane[lname], mode=0o600, confined_root=lake)
    return overall
