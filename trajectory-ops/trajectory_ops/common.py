"""Shared low-level helpers: 0700/0600 atomic I/O, flock, path confinement, SHA256, v2 contracts."""
from __future__ import annotations
from contextlib import contextmanager, nullcontext
import ctypes, ctypes.util, fcntl, hashlib, json, math, os, re, shutil, socket, stat, tempfile, time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Sequence

D = dict[str, Any]
_SAFE_SEG_RE, _HEX64_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$"), re.compile(r"^[0-9a-f]{64}$")
VALID_LANES, VALID_GENERATION_PROTOCOLS = frozenset({"live", "research_dev"}), frozenset({"shared_v2", "legacy", "unknown"})
U_LOCAL_LAUNCH_SCHEMA, U_LOCAL_EXIT_SCHEMA = "u-local-launch-context-v1", "u-local-exit-fact-v1"
VALID_LAUNCH_STATUSES, AUTHORIZED_LAUNCH_STATUSES = frozenset({"pending_start", "launched", "exited", "failed", "start_unknown"}), frozenset({"launched", "exited"})
LAUNCH_CFG_DIGEST_KEYS = ("schema", "run_id", "attempt_id", "lane", "line", "task", "target_id", "target_slug", "tech_memory_mode", "explicit_prior_mode", "prior_u_local_dirs", "prior_sources", "frozen_tree_path", "frozen_tree_sha256", "frozen_memory_manifest_path", "frozen_memory_manifest_sha256", "auto_u_local", "save_assets", "update_tree_if_uncontested", "tree_writeback_reserved")
DEFAULT_STATE_ROOT, DEFAULT_LIVE_LAKE_ROOT = Path.home() / ".local/state/gen2-host", Path("/mnt/zt/disk4/trajectory-lake")
DEFAULT_RESEARCH_LAKE_ROOT, DEFAULT_ALLOWED_SCRATCH_ROOTS = Path("/mnt/disk3/zengzhitao/rsi-research/trajectory-lake"), (Path("/mnt/zt/local"),)
_LIBC_RENAMEAT2 = None

@dataclass(frozen=True)
class WorkerSite:
    hostname: str
    ip: str
    user: str = "zengzhitao"
    def ssh_options_cmd(self, *, connect_timeout: int = 10) -> list[str]:
        return ["ssh", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes", "-o", f"ConnectTimeout={connect_timeout}"]
    def ssh_base_cmd(self, *, connect_timeout: int = 10) -> list[str]:
        return [*self.ssh_options_cmd(connect_timeout=connect_timeout), f"{self.user}@{self.ip}"]

WORKER_SITES = {k: WorkerSite(k, ip) for k, ip in (("gpu16", "172.28.4.16"), ("gpu03", "172.28.4.3"), ("gpu52", "172.28.4.52"), ("gpu81", "172.28.4.81"), ("gpu224", "172.27.128.224"))}
def utc_now() -> str: return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
utc_now_iso = utc_now
def is_finite_number(v: Any, *, positive: bool = False) -> bool: return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)) and (not positive or float(v) > 0)
def is_regular_file(p: Path) -> bool: return Path(p).is_file() and not Path(p).is_symlink()
def is_regular_dir(p: Path) -> bool: return Path(p).is_dir() and not Path(p).is_symlink()
def norm_abs_path_str(v: Path | str) -> str: return os.path.normpath(os.path.abspath(str(v)))
def sha256_bytes(b: bytes) -> str: return hashlib.sha256(b).hexdigest()
def canonical_json_bytes(o: Any) -> bytes: return json.dumps(o, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
def publish_lock_path(d: Path) -> Path: return Path(d).parent / f".{Path(d).name}.publish.lock"
def infer_lane(rid: str, jdoc: D | None = None, rdoc: D | None = None) -> str: return "research_dev" if ((isinstance(jdoc, dict) and jdoc.get("task") == "rsi_research") or rid.startswith("rsi-research-") or "/rsi-research/" in str((rdoc or {}).get("run_path") or "")) else "live"
def strict_json_loads(raw: str) -> Any: return json.loads(raw, parse_constant=lambda t: (_ for _ in ()).throw(ValueError(f"Non-standard JSON constant forbidden: {t!r}")))
def read_json_object(p: Path) -> D:
    if not isinstance(o := strict_json_loads(Path(p).read_text(encoding="utf-8")), dict):
        raise ValueError(f"Expected JSON object in {p}")
    return o
def read_regular_json(p: Path) -> D | None:
    try: return read_json_object(p) if is_regular_file(p) else None
    except Exception: return None
def sha256_file(p: Path, *, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with Path(p).open("rb") as fh:
        for ch in iter(lambda: fh.read(chunk_size), b""):
            h.update(ch)
    return h.hexdigest()

def read_nonblocking_bounded(path: Path, max_bytes: int) -> tuple[bytes | None, int, str | None]:
    try: st = os.lstat(path)
    except OSError: return None, 0, "read_error"
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
        return None, 0, "symlink_rejected" if stat.S_ISLNK(st.st_mode) else "non_regular_rejected"
    fd = -1
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        if not stat.S_ISREG((fst := os.fstat(fd)).st_mode):
            return None, 0, "non_regular_rejected"
        chunks, rem = [], max_bytes
        while rem > 0 and (buf := os.read(fd, min(65536, rem))):
            chunks.append(buf)
            rem -= len(buf)
        return b"".join(chunks), int(fst.st_size), None
    except OSError: return None, 0, "read_error"
    finally:
        if fd >= 0: os.close(fd)

def validate_single_segment(value: str, label: str = "identifier") -> str:
    if not isinstance(value, str) or not value or ".." in value or not _SAFE_SEG_RE.fullmatch(value):
        raise ValueError(f"Invalid single-segment {label}: {value!r}")
    return value
def validate_lane(lane: str) -> str:
    if lane not in VALID_LANES:
        raise ValueError(f"Unsupported lane: {lane!r}")
    return lane
def detect_local_host_key(sites: dict[str, WorkerSite] | None = None) -> str | None:
    smap, raw = (WORKER_SITES if sites is None else sites), set()
    for c in (socket.gethostname(), socket.getfqdn()):
        if isinstance(c, str) and (low := c.strip().lower()):
            raw.update((low, low.split(".", 1)[0], *(f"gpu{int(m.group(1)):0{w}d}" for m in re.finditer(r"(?:^|[^a-z0-9])gpu-?0*(\d+)(?:$|[^a-z0-9])", low) for w in (1, 2))))
    return next((k for k in smap if k.lower() in raw), None)

def validate_no_symlink_ancestors(path: Path, *, stop_at: Path | None = None) -> None:
    if not (p := Path(path)).is_absolute() or ".." in p.parts:
        raise ValueError(f"Refusing parent-traversal or non-absolute path: {p}")
    stop, walk = (Path(os.path.normpath(str(stop_at))) if stop_at is not None else None), Path("/")
    for part in p.parts[1:]:
        walk = walk / part
        if (stop is None or walk.is_relative_to(stop) or walk == stop) and walk.is_symlink():
            raise ValueError(f"Symlink component rejected at: {walk}")

def assert_confined_to(target: Path, root: Path, *, allow_missing_leaf: bool = True) -> Path:
    rr, tp = Path(root).resolve(), Path(target)
    if ".." in tp.parts or tp.is_symlink():
        raise ValueError(f"Refusing parent-traversal or symlink target: {tp}")
    if allow_missing_leaf:
        cur, rel = tp, []
        while not cur.exists():
            if cur.is_symlink() or cur.name in ("", ".", ".."):
                raise ValueError(f"Refusing unsafe/symlink missing component: {cur}")
            rel.append(cur.name)
            if cur.parent == cur: break
            cur = cur.parent
        if cur.is_symlink():
            raise ValueError(f"Refusing symlink ancestor: {cur}")
        cand = Path(os.path.normpath(str(cur.resolve(strict=True).joinpath(*reversed(rel)))))
    else:
        cand = tp.resolve(strict=True)
    if not cand.is_relative_to(rr):
        raise ValueError(f"Path escapes confined root {rr}: {tp}")
    validate_no_symlink_ancestors(cand, stop_at=rr)
    return cand

def confined_in_any(target: Path, roots: Sequence[Path], *, allow_missing_leaf: bool = False) -> bool:
    for r in roots:
        try:
            assert_confined_to(target, Path(r), allow_missing_leaf=allow_missing_leaf)
            return True
        except ValueError: continue
    return False
def paths_overlap(a: Path, b: Path) -> bool:
    ra, rb = Path(norm_abs_path_str(Path(a).resolve())), Path(norm_abs_path_str(Path(b).resolve()))
    return ra == rb or ra.is_relative_to(rb) or rb.is_relative_to(ra)

def _prepare_dir(parent: Path, *, confined_root: Path | None = None, chmod_parent: bool = True) -> Path:
    t = Path(parent)
    if confined_root is not None: assert_confined_to(t, confined_root, allow_missing_leaf=True)
    if not chmod_parent and t.exists():
        if t.is_symlink() or not t.is_dir(): raise ValueError(f"Invalid lock parent directory: {t}")
        return t
    miss, cur, stop = [], t, (Path(confined_root).resolve() if confined_root else None)
    while not cur.exists():
        if cur.is_symlink(): raise ValueError(f"Refusing symlink ancestor: {cur}")
        miss.append(cur)
        if cur.parent == cur or (stop is not None and cur.parent.resolve() == stop): break
        cur = cur.parent
    t.mkdir(mode=0o700, parents=True, exist_ok=True)
    for d in [*reversed(miss), *([t] if chmod_parent else [])]: os.chmod(d, 0o700)
    return t
_prepare_lock_parent = _prepare_dir
def ensure_private_dir(p: Path, *, confined_root: Path | None = None) -> Path:
    return _prepare_dir(p, confined_root=confined_root, chmod_parent=True)

@contextmanager
def _flock(lock_path: Path, op: int, *, timeout_sec: float | None = None, confined_root: Path | None = None, chmod_parent: bool = True) -> Iterator[bool]:
    _prepare_dir((lp := Path(lock_path)).parent, confined_root=confined_root, chmod_parent=chmod_parent)
    if confined_root is not None: assert_confined_to(lp, confined_root, allow_missing_leaf=True)
    fd, acq = os.open(lp, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600), False
    os.fchmod(fd, 0o600)
    try:
        if timeout_sec is None:
            fcntl.flock(fd, op)
            acq = True
        else:
            dl = time.monotonic() + max(0.0, float(timeout_sec))
            while True:
                try:
                    fcntl.flock(fd, op | fcntl.LOCK_NB)
                    acq = True
                    break
                except BlockingIOError:
                    if (rem := dl - time.monotonic()) <= 0.0: break
                    time.sleep(min(0.05, rem))
        yield acq
    finally:
        if acq: fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)

def file_lock(p: Path, *, confined_root: Path | None = None, chmod_parent: bool = True):
    return _flock(p, fcntl.LOCK_EX, confined_root=confined_root, chmod_parent=chmod_parent)
def shared_file_lock(p: Path, *, confined_root: Path | None = None, chmod_parent: bool = True):
    return _flock(p, fcntl.LOCK_SH, confined_root=confined_root, chmod_parent=chmod_parent)
def bounded_file_lock(p: Path, *, timeout_sec: float, confined_root: Path | None = None, chmod_parent: bool = False):
    return _flock(p, fcntl.LOCK_EX, timeout_sec=timeout_sec, confined_root=confined_root, chmod_parent=chmod_parent)
def nonblocking_file_lock(p: Path, *, confined_root: Path | None = None, chmod_parent: bool = False):
    return _flock(p, fcntl.LOCK_EX, timeout_sec=0.0, confined_root=confined_root, chmod_parent=chmod_parent)

def chmod_tree_private(root: Path) -> None:
    if (r := Path(root)).is_symlink(): raise ValueError(f"Refusing to chmod symlink: {r}")
    if r.is_dir():
        os.chmod(r, 0o700)
        for dp, dns, fns in os.walk(r, followlinks=False):
            os.chmod(dp, 0o700)
            for name, mode in (*((d, 0o700) for d in dns), *((f, 0o600) for f in fns)):
                if (p := Path(dp) / name).is_symlink(): raise ValueError(f"Unexpected symlink: {p}")
                os.chmod(p, mode)
    elif r.is_file(): os.chmod(r, 0o600)

def publish_directory_generation(staging_dir: Path, target_dir: Path, *, confined_root: Path | None = None, required_existing_marker: str | None = None, expected_marker_identity: D | None = None, already_locked: bool = False, chmod_parent: bool = True) -> Path:
    global _LIBC_RENAMEAT2
    stg, tgt = Path(staging_dir), Path(target_dir)
    if confined_root is not None:
        assert_confined_to(stg, confined_root, allow_missing_leaf=False)
        assert_confined_to(tgt, confined_root, allow_missing_leaf=True)
    _prepare_dir(tgt.parent, confined_root=confined_root, chmod_parent=chmod_parent)
    chmod_tree_private(stg)
    with (nullcontext() if already_locked else file_lock(publish_lock_path(tgt), confined_root=confined_root, chmod_parent=chmod_parent)):
        if tgt.is_symlink() or (tgt.exists() and not tgt.is_dir()):
            raise ValueError(f"Refusing to replace symlink or non-directory target: {tgt}")
        if tgt.exists():
            if required_existing_marker is not None and (not is_regular_file(mp := tgt / required_existing_marker) or (expected_marker_identity and any(read_json_object(mp).get(k) != v for k, v in expected_marker_identity.items()))):
                raise ValueError(f"Refusing to overwrite without matching marker {required_existing_marker!r}")
            if _LIBC_RENAMEAT2 is None:
                fn = ctypes.CDLL(ctypes.util.find_library("c") or "libc.so.6", use_errno=True).renameat2
                fn.argtypes, fn.restype = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint], ctypes.c_int
                _LIBC_RENAMEAT2 = fn
            if _LIBC_RENAMEAT2(-100, os.fsencode(stg), -100, os.fsencode(tgt), 2) != 0:
                err = ctypes.get_errno()
                raise OSError(err, os.strerror(err), str(stg), None, str(tgt))
            shutil.rmtree(stg, ignore_errors=True)
        else: os.rename(stg, tgt)
    return tgt

def verify_run_sealed_exit(state_dir: Path, run_doc: D, judge_doc: D | None = None) -> tuple[bool, str | None]:
    rp, task, phase = run_doc.get("run_path"), str((judge_doc or {}).get("task") or ""), str(run_doc.get("phase") or "")
    req = {"kaggle": ("SEAL.json", "FINAL_CLOSEOUT.json", "DELIVERY.json"), "darvin": ("RESULT.json",), "rsi_research": ("SEAL.json", "RESULT.json")}.get(task, ("SEAL.json",))
    checks = ((run_doc.get("box_stopped") is True, "run_box_not_stopped"), (is_finite_number(run_doc.get("writer_exited_at"), positive=True), "missing_valid_writer_exited_at"), (isinstance(rp, str) and bool(rp), "missing_run_path"), (isinstance(rp, str) and bool(rp) and all(is_regular_file(d / f) for f in req for d in (Path(state_dir) / "host", Path(rp))), f"missing_required_sealed_receipts:{','.join(req)}"), (phase == "sealed" or task == "darvin", f"run_phase_not_sealed:{phase or 'empty'}"))
    return next(((False, err) for ok, err in checks if not ok), (True, None))

def extract_darvin_judge_config(judge_doc: D) -> D:
    if isinstance(judge_doc.get("darvin"), dict): return judge_doc["darvin"]
    secs = [v for k, v in judge_doc.items() if k not in ("task", "platform") and isinstance(v, dict)]
    return secs[0] if len(secs) == 1 else {}

def atomic_write_text(path: Path, content: str, *, mode: int = 0o600, confined_root: Path | None = None) -> None:
    ensure_private_dir((tgt := Path(path)).parent, confined_root=confined_root)
    if confined_root is not None: assert_confined_to(tgt, confined_root, allow_missing_leaf=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{tgt.name}.", suffix=".tmp", dir=str(tgt.parent))
    tmp = Path(tmp_name)
    try:
        os.fchmod(fd, mode)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, tgt)
        os.chmod(tgt, mode)
    finally: tmp.unlink(missing_ok=True)
def atomic_write_json(p: Path, payload: Any, *, mode: int = 0o600, confined_root: Path | None = None) -> None:
    atomic_write_text(p, json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n", mode=mode, confined_root=confined_root)
def atomic_write_jsonl(p: Path, recs: list[Any], *, mode: int = 0o600, confined_root: Path | None = None) -> None:
    atomic_write_text(p, ("\n".join(json.dumps(r, ensure_ascii=False, sort_keys=True, allow_nan=False) for r in recs) + "\n") if recs else "", mode=mode, confined_root=confined_root)
def append_private_jsonl(path: Path, rec: D, *, confined_root: Path | None = None, sort_keys: bool = True) -> None:
    if (p := Path(path)).is_symlink(): raise ValueError(f"Refusing symlink append target: {p}")
    validate_no_symlink_ancestors(p)
    if confined_root is not None: assert_confined_to(p, Path(confined_root), allow_missing_leaf=True)
    ensure_private_dir(p.parent, confined_root=confined_root)
    fd = os.open(str(p), os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_NOFOLLOW, 0o600)
    os.fchmod(fd, 0o600)
    with os.fdopen(fd, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False, sort_keys=sort_keys) + "\n")
        fh.flush()
        os.fsync(fh.fileno())

def normalize_launch_context_subset(doc: D) -> D:
    if not isinstance(doc, dict) or doc.get("schema") != U_LOCAL_LAUNCH_SCHEMA: raise ValueError("invalid_launch_context_schema")
    if miss := [k for k in LAUNCH_CFG_DIGEST_KEYS if k not in doc]: raise ValueError(f"missing_required_launch_key:{miss[0]}")
    rid, aid, lane = validate_single_segment(doc["run_id"], "run_id"), validate_single_segment(doc["attempt_id"], "attempt_id"), validate_lane(doc["lane"])
    if doc["line"] not in ("kaggle", "darvin", "research") or doc["task"] not in ("kaggle", "darvin", "rsi_research"): raise ValueError("invalid_launch_line_or_task")
    if any(not isinstance(doc[k], str) or not doc[k].strip() for k in ("target_id", "target_slug", "tech_memory_mode")) or any(not isinstance(doc[k], bool) for k in ("explicit_prior_mode", "auto_u_local", "save_assets", "update_tree_if_uncontested", "tree_writeback_reserved")): raise ValueError("invalid_launch_field_types")
    if not isinstance(doc["prior_u_local_dirs"], list) or not all(isinstance(x, str) and x.strip() for x in doc["prior_u_local_dirs"]): raise ValueError("invalid_launch_prior_u_local_dirs")
    norm_ps = None
    if (rps := doc["prior_sources"]) is not None:
        if not isinstance(rps, list) or any(not isinstance(e, dict) or not isinstance(e.get("source_id"), str) or not e["source_id"].strip() or not isinstance(e.get("parts"), list) or not all(isinstance(p, str) and p.strip() for p in e["parts"]) or (e.get("u_local_dir") is not None and (not isinstance(e["u_local_dir"], str) or not e["u_local_dir"].strip())) for e in rps): raise ValueError("invalid_launch_prior_sources")
        norm_ps = [{"source_id": e["source_id"], "parts": list(e["parts"]), "u_local_dir": norm_abs_path_str(e["u_local_dir"]) if isinstance(e.get("u_local_dir"), str) else None} for e in rps]
    out = {**{k: doc[k] for k in LAUNCH_CFG_DIGEST_KEYS}, "run_id": rid, "attempt_id": aid, "lane": lane, "prior_u_local_dirs": [norm_abs_path_str(x) for x in doc["prior_u_local_dirs"]], "prior_sources": norm_ps}
    for k in ("frozen_tree_path", "frozen_memory_manifest_path"):
        if out[k] is not None:
            if not isinstance(out[k], str) or not out[k].strip(): raise ValueError(f"invalid_launch_opt_path:{k}")
            out[k] = norm_abs_path_str(out[k])
    for k in ("frozen_tree_sha256", "frozen_memory_manifest_sha256"):
        if out[k] is not None and (not isinstance(out[k], str) or not _HEX64_RE.fullmatch(out[k])): raise ValueError(f"invalid_launch_opt_sha:{k}")
    return out
def compute_launch_cfg_digest(doc: D) -> str: return sha256_bytes(canonical_json_bytes(normalize_launch_context_subset(doc)))

def validate_launch_context(doc: D, *, expected_run_id: str | None = None, expected_lane: str | None = None, expected_task: str | None = None, expected_run_dir: Path | None = None, require_authorized_status: bool = True, verify_frozen_files: bool = True) -> tuple[bool, str | None, str | None]:
    try: sub = normalize_launch_context_subset(doc)
    except ValueError as exc: return False, str(exc), None
    dig, st, rd = sha256_bytes(canonical_json_bytes(sub)), doc.get("launch_status"), doc.get("run_dir")
    if err := next((e for ok, e in ((doc.get("launch_cfg_digest") == dig, "launch_cfg_digest_mismatch"), (isinstance(st, str) and st in VALID_LAUNCH_STATUSES, "invalid_launch_status"), (not require_authorized_status or st in AUTHORIZED_LAUNCH_STATUSES, f"unauthorized_launch_status:{st}"), (expected_run_id is None or sub["run_id"] == expected_run_id, "launch_run_id_mismatch"), (expected_lane is None or sub["lane"] == expected_lane, "launch_lane_mismatch"), (expected_task is None or sub["task"] == expected_task, "launch_task_mismatch"), (expected_run_dir is None or (isinstance(rd, str) and bool(rd.strip()) and norm_abs_path_str(rd) == norm_abs_path_str(expected_run_dir)), "launch_run_dir_mismatch")) if not ok), None):
        return False, err, dig
    if verify_frozen_files:
        for pk, sk, nm in (("frozen_tree_path", "frozen_tree_sha256", "frozen_tree"), ("frozen_memory_manifest_path", "frozen_memory_manifest_sha256", "frozen_memory_manifest")):
            if sub[pk] is not None and (not is_regular_file(Path(sub[pk])) or sub[sk] is None or sha256_file(Path(sub[pk])) != sub[sk]):
                return False, f"{nm}_missing" if not is_regular_file(Path(sub[pk])) else f"{nm}_sha256_mismatch", dig
            if sub[pk] is None and sub[sk] is not None: return False, f"{nm}_sha_without_path", dig
    return True, None, dig

def parse_exit_fact_protocol(doc: D) -> str:
    return raw if isinstance(doc, dict) and isinstance(raw := doc.get("generation_protocol"), str) and raw in VALID_GENERATION_PROTOCOLS else "unknown"

def validate_exit_fact(doc: D, *, expected_run_id: str | None = None, expected_attempt_id: str | None = None, expected_launch_cfg_digest: str | None = None, expected_run_dir: Path | None = None, expected_writer_exited_at: float | None = None, allowed_protocols: frozenset[str] | None = frozenset({"shared_v2"})) -> tuple[bool, str | None]:
    if not isinstance(doc, dict) or doc.get("schema") != U_LOCAL_EXIT_SCHEMA:
        return False, "exit_fact_not_object" if not isinstance(doc, dict) else "invalid_exit_fact_schema"
    try: rid, aid = validate_single_segment(doc.get("run_id"), "run_id"), validate_single_segment(doc.get("attempt_id"), "attempt_id")
    except ValueError: return False, "invalid_exit_fact_identity"
    raw_p, proto, wexit = doc.get("generation_protocol"), parse_exit_fact_protocol(doc), doc.get("writer_exited_at")
    sok = str(doc.get("service_result") or "") == "success" and str(doc.get("exit_status") or "") in ("", "0") and str(doc.get("exit_code") or "") in ("", "exited")
    checks = ((expected_run_id is None or rid == expected_run_id, "exit_fact_run_id_mismatch"), (expected_attempt_id is None or aid == expected_attempt_id, "exit_fact_attempt_id_mismatch"), (expected_launch_cfg_digest is None or doc.get("launch_cfg_digest") == expected_launch_cfg_digest, "exit_fact_launch_cfg_digest_mismatch"), (expected_run_dir is None or (isinstance(doc.get("run_dir"), str) and norm_abs_path_str(doc["run_dir"]) == norm_abs_path_str(expected_run_dir)), "exit_fact_run_dir_mismatch"), (raw_p is None or (isinstance(raw_p, str) and raw_p in VALID_GENERATION_PROTOCOLS), "exit_fact_invalid_generation_protocol"), (allowed_protocols is None or proto in allowed_protocols, f"exit_fact_generation_protocol_rejected:{proto}"), (doc.get("status") == "completed" and doc.get("exit_ok") is True and sok, f"exit_fact_not_completed:{doc.get('status') or 'unknown'}"), (doc.get("verified_sealed") is True, "exit_fact_not_verified_sealed"), (is_finite_number(wexit, positive=True), "exit_fact_invalid_writer_exited_at"), (expected_writer_exited_at is None or abs(float(wexit) - float(expected_writer_exited_at)) <= 1e-3, "exit_fact_writer_exited_at_mismatch"))
    return next(((False, err) for ok, err in checks if not ok), (True, None))
