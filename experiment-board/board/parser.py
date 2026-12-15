"""Read-only parsers for RSI Director state, configs, costs, public feedback, and logs."""

from __future__ import annotations

import json
import math
import os
import re
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from board.discovery import DiscoveredRun
from board.mlebench import load_mlebench_grade_for_run

_REQUEST_OBJ_RE = re.compile(r'\{\s*"index"\s*:')
_HEAD_NUM_FIELDS = (
    "model_requests",
    "request_bytes",
    "input_tokens",
    "output_tokens",
    "cost_usd",
    "gpu_job_wall_seconds",
    "gpu_job_reserved_seconds",
    "wall_seconds",
)
_COMPETITION_PREFIXES: Tuple[Tuple[str, str], ...] = (
    ("ob_", "obscura"),
    ("obscura", "obscura"),
    ("climx", "climx-main-track"),
    ("eeg", "low-cost-motor-imagery-decoding-for-rehab-cross-subject"),
    ("gemma4", "gemma-4-developer-agent"),
    ("memecoins", "memecoins-pump-or-dump"),
    ("smart_buildings", "neurips-2026-smart-buildings"),
    ("smart-buildings", "neurips-2026-smart-buildings"),
    ("sc_", "sharechat"),
    ("sharechat", "sharechat"),
    ("santa", "santa-2026"),
    ("quantum", "quantum"),
    ("qc_", "quantum"),
    ("qc-", "quantum"),
    ("squares", "squares"),
    ("rsi-3lc", "the-3lc-low-light-detection-challenge"),
    ("3lc", "the-3lc-low-light-detection-challenge"),
    ("rsi-enveda", "enveda-CASMI26-molecule-id-mass-spectra"),
    ("enveda", "enveda-CASMI26-molecule-id-mass-spectra"),
    ("name_that_llm", "name-that-llm"),
    ("name-that-llm", "name-that-llm"),
    ("ntl_", "name-that-llm"),
    ("ntl-", "name-that-llm"),
    ("soil", "soil-grain-size-from-photos"),
    ("rogii2", "rogii-2-wellbore-curve-tracing"),
    ("rogii-2", "rogii-2-wellbore-curve-tracing"),
    ("rogii_", "rogii-2-wellbore-curve-tracing"),
)
_TASK_STATUS_ORDER = {
    "running": 0,
    "pending": 1,
    "evaluating": 2,
    "blocked": 3,
    "failed": 4,
    "completed": 5,
}
_ACTIVE_TASK_STATUSES = {"running", "pending", "evaluating"}


def _safe_stat(path: str) -> Optional[os.stat_result]:
    try:
        return os.stat(path)
    except OSError:
        return None


def _file_sig(path: str) -> Tuple[int, int]:
    st = _safe_stat(path)
    if st is None:
        return (0, -1)
    return (st.st_mtime_ns, st.st_size)


from board.io_utils import finite_float as _finite_float


def _safe_int(val: Any, default: Optional[int] = None) -> Optional[int]:
    if isinstance(val, bool) or val is None:
        return default
    if isinstance(val, int):
        return val
    if isinstance(val, float) and math.isfinite(val):
        return int(val)
    if isinstance(val, str):
        try:
            return int(val.strip())
        except ValueError:
            return default
    return default


def read_json_safe(path: str) -> Tuple[Optional[Any], Optional[str]]:
    """Read and parse JSON without raising on missing/corrupt files."""
    if not os.path.isfile(path):
        return None, None
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            return json.load(fh), None
    except json.JSONDecodeError as exc:
        return None, f"{os.path.basename(path)} JSON decode error: {exc.msg}"
    except OSError as exc:
        return None, f"{os.path.basename(path)} read error: {exc}"


def read_tail_bytes(path: str, max_bytes: int) -> Tuple[bytes, int]:
    """Read up to the last `max_bytes` of `path`, returning `(data, total_size)`."""
    try:
        size = os.path.getsize(path)
        if size <= 0:
            return b"", 0
        with open(path, "rb") as fh:
            if size > max_bytes:
                fh.seek(size - max_bytes)
            return fh.read(), size
    except OSError:
        return b"", 0


def _read_head_bytes(path: str, max_bytes: int) -> bytes:
    try:
        with open(path, "rb") as fh:
            return fh.read(max_bytes)
    except OSError:
        return b""


def _extract_head_cost_stats(head_text: str) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for field in _HEAD_NUM_FIELDS:
        m = re.search(rf'"{re.escape(field)}"\s*:\s*(null|-?\d+(?:\.\d+)?)', head_text)
        if not m:
            continue
        raw = m.group(1)
        if raw == "null":
            out[field] = None
        elif "." in raw:
            out[field] = _finite_float(raw)
        else:
            out[field] = _safe_int(raw)
    return out


def _percentile(sorted_vals: Sequence[float], q: float) -> Optional[float]:
    if not sorted_vals:
        return None
    if len(sorted_vals) == 1:
        return round(sorted_vals[0], 2)
    pos = max(0.0, min(1.0, q)) * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = min(len(sorted_vals) - 1, lo + 1)
    frac = pos - lo
    return round(sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * frac, 2)


def _classify_upstream(req: Dict[str, Any]) -> str:
    up = str(req.get("upstream") or req.get("protocol") or "").strip().lower()
    if up == "fallback" or "fallback" in up:
        return "fallback"
    if "codex_subscription" in up or "chatgpt" in up or up == "subscription":
        return "subscription"
    if up:
        return "gateway"
    return "unknown"


def parse_cost_tail(cost_path: str, tail_bytes: int = 262144) -> Dict[str, Any]:
    """Parse head summary, tail HTTP errors, and model/subscription routing telemetry."""
    result: Dict[str, Any] = {
        "head_stats": {},
        "recent_completed_count": 0,
        "recent_error_count": 0,
        "latest_request_error": False,
        "recent_http_errors": [],
        "last_request_epoch": None,
        "routing_summary": {
            "sample_count": 0,
            "subscription_count": 0,
            "fallback_count": 0,
            "gateway_count": 0,
            "latest_upstream": None,
            "cache_hit_pct": None,
            "reasoning_pct": None,
            "input_tokens_sample": 0,
            "cached_tokens_sample": 0,
            "output_tokens_sample": 0,
            "reasoning_tokens_sample": 0,
            "by_model": [],
        },
    }
    if not os.path.isfile(cost_path):
        return result

    head_raw = _read_head_bytes(cost_path, 8192)
    if head_raw:
        result["head_stats"] = _extract_head_cost_stats(
            head_raw.decode("utf-8", errors="replace")
        )

    tail_raw, _ = read_tail_bytes(cost_path, tail_bytes)
    if not tail_raw:
        return result

    tail_text = tail_raw.decode("utf-8", errors="replace")
    decoder = json.JSONDecoder()
    requests: List[Dict[str, Any]] = []

    for match in _REQUEST_OBJ_RE.finditer(tail_text):
        pos = match.start()
        try:
            obj, _ = decoder.raw_decode(tail_text, pos)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and "index" in obj and "started_epoch" in obj:
            requests.append(obj)

    if not requests:
        return result

    last_epochs = [
        ep
        for req in requests
        for ep in (_finite_float(req.get("ended_epoch")), _finite_float(req.get("started_epoch")))
        if ep is not None
    ]
    if last_epochs:
        result["last_request_epoch"] = max(last_epochs)

    completed = [
        req
        for req in requests
        if req.get("finished") is True and _safe_int(req.get("http_status")) is not None
    ]
    last30 = completed[-30:]
    errors = [
        req for req in last30 if (_safe_int(req.get("http_status"), 0) or 0) >= 400
    ]

    result["recent_completed_count"] = len(last30)
    result["recent_error_count"] = len(errors)
    result["latest_request_error"] = bool(
        last30 and (_safe_int(last30[-1].get("http_status"), 0) or 0) >= 400
    )
    result["recent_http_errors"] = [
        {
            "index": req.get("index"),
            "owner": req.get("owner"),
            "http_status": _safe_int(req.get("http_status")),
            "model": req.get("model"),
            "upstream": req.get("upstream"),
            "started_epoch": _finite_float(req.get("started_epoch")),
            "ended_epoch": _finite_float(req.get("ended_epoch")),
            "error": req.get("error"),
        }
        for req in errors[-20:]
    ]

    # Model / Codex subscription routing, prompt cache hit rate, and latency breakdown
    sub_cnt = 0
    fb_cnt = 0
    gw_cnt = 0
    in_tok_sum = 0
    cached_tok_sum = 0
    out_tok_sum = 0
    reason_tok_sum = 0
    latest_up: Optional[str] = None
    slices: Dict[Tuple[str, str], Dict[str, Any]] = {}

    for req in requests:
        up_kind = _classify_upstream(req)
        if up_kind == "subscription":
            sub_cnt += 1
        elif up_kind == "fallback":
            fb_cnt += 1
        elif up_kind == "gateway":
            gw_cnt += 1
        if up_kind != "unknown":
            latest_up = up_kind

        model_name = str(req.get("model") or "unknown").strip() or "unknown"
        skey = (model_name, up_kind)
        bucket = slices.get(skey)
        if bucket is None:
            bucket = {
                "model": model_name,
                "upstream": up_kind,
                "requests": 0,
                "errors": 0,
                "latencies": [],
            }
            slices[skey] = bucket
        bucket["requests"] += 1
        http_st = _safe_int(req.get("http_status"))
        if http_st is not None and http_st >= 400:
            bucket["errors"] += 1
        st_ep = _finite_float(req.get("started_epoch"))
        en_ep = _finite_float(req.get("ended_epoch"))
        if st_ep is not None and en_ep is not None and en_ep >= st_ep:
            bucket["latencies"].append(en_ep - st_ep)

        usage = req.get("usage") if isinstance(req.get("usage"), dict) else {}
        inp = _safe_int(usage.get("input_tokens"))
        outp = _safe_int(usage.get("output_tokens"))
        if inp is not None and inp > 0:
            in_tok_sum += inp
            in_det = usage.get("input_tokens_details")
            if isinstance(in_det, dict):
                ct = _safe_int(in_det.get("cached_tokens"))
                if ct is not None and ct >= 0:
                    cached_tok_sum += ct
        if outp is not None and outp > 0:
            out_tok_sum += outp
            out_det = usage.get("output_tokens_details")
            if isinstance(out_det, dict):
                rt = _safe_int(out_det.get("reasoning_tokens"))
                if rt is not None and rt >= 0:
                    reason_tok_sum += rt

    by_model = []
    for bucket in sorted(slices.values(), key=lambda x: (-x["requests"], x["model"]))[:6]:
        lats = sorted(bucket["latencies"])
        by_model.append(
            {
                "model": bucket["model"],
                "upstream": bucket["upstream"],
                "requests": bucket["requests"],
                "errors": bucket["errors"],
                "p50_s": _percentile(lats, 0.50),
                "p95_s": _percentile(lats, 0.95),
            }
        )

    cache_hit_pct = round(min(100.0, (cached_tok_sum / in_tok_sum) * 100.0), 1) if in_tok_sum > 0 else None
    reasoning_pct = round(min(100.0, (reason_tok_sum / out_tok_sum) * 100.0), 1) if out_tok_sum > 0 else None
    result["routing_summary"] = {
        "sample_count": len(requests),
        "subscription_count": sub_cnt,
        "fallback_count": fb_cnt,
        "gateway_count": gw_cnt,
        "latest_upstream": latest_up,
        "cache_hit_pct": cache_hit_pct,
        "reasoning_pct": reasoning_pct,
        "input_tokens_sample": in_tok_sum,
        "cached_tokens_sample": cached_tok_sum,
        "output_tokens_sample": out_tok_sum,
        "reasoning_tokens_sample": reason_tok_sum,
        "by_model": by_model,
    }
    return result


def _parse_indices_value(raw: Any) -> List[int]:
    if raw is None or isinstance(raw, bool):
        return []
    if isinstance(raw, int):
        return [raw]
    if isinstance(raw, list):
        out: List[int] = []
        for item in raw:
            iv = _safe_int(item)
            if iv is not None:
                out.append(iv)
        return out
    if isinstance(raw, str):
        out = []
        for part in raw.split(","):
            iv = _safe_int(part)
            if iv is not None:
                out.append(iv)
        return out
    return []


def parse_service_env(exp_dir: str) -> Dict[str, Any]:
    """Extract only allowlisted GPU placement metadata from `SERVICE_ENV.json`."""
    path = os.path.join(exp_dir, "SERVICE_ENV.json")
    data, _ = read_json_safe(path)
    if not isinstance(data, dict):
        return {
            "remote_label": None,
            "allowed_indices": [],
            "remote_pools": {},
            "dynamic_gpu_pool": False,
        }

    label = data.get("RSI_GPU_REMOTE_LABEL")
    remote_label = str(label).strip() if isinstance(label, str) and label.strip() else None
    allowed_indices = _parse_indices_value(data.get("RSI_GPU_ALLOWED_INDICES"))
    dynamic_gpu_pool = bool(str(data.get("RSI_GPU_POOL_POLICY") or "").strip())

    raw_pools = data.get("RSI_GPU_REMOTE_POOLS")
    if isinstance(raw_pools, str):
        try:
            raw_pools = json.loads(raw_pools)
        except json.JSONDecodeError:
            raw_pools = None

    sanitized_pools: Dict[str, Dict[str, Any]] = {}
    if isinstance(raw_pools, dict):
        for pool_label, pool_info in raw_pools.items():
            if not isinstance(pool_info, dict):
                continue
            indices = _parse_indices_value(
                pool_info.get("indices", pool_info.get("allowed_indices"))
            )
            entry: Dict[str, Any] = {"indices": indices}
            if "shared_workspace" in pool_info:
                entry["shared_workspace"] = bool(pool_info["shared_workspace"])
            sanitized_pools[str(pool_label)] = entry

    return {
        "remote_label": remote_label,
        "allowed_indices": allowed_indices,
        "remote_pools": sanitized_pools,
        "dynamic_gpu_pool": dynamic_gpu_pool,
    }


def _extract_waiters_from_sched(
    data: Any,
    now: Optional[float] = None,
    stale_seconds: float = 300.0,
    source_label: Optional[str] = None,
) -> List[Dict[str, Any]]:
    if not isinstance(data, dict):
        return []
    raw_waiters = data.get("waiters")
    iterable = (
        raw_waiters.values()
        if isinstance(raw_waiters, dict)
        else (raw_waiters if isinstance(raw_waiters, list) else [])
    )
    out: List[Dict[str, Any]] = []
    for w in iterable:
        if not isinstance(w, dict):
            continue
        queued_ep = _finite_float(w.get("queued_epoch"))
        hb_ep = _finite_float(w.get("heartbeat_epoch")) or queued_ep
        if now is not None and hb_ep is not None and (now - hb_ep) > stale_seconds:
            continue
        hosts_raw = w.get("hosts")
        hosts = [str(h) for h in hosts_raw if h] if isinstance(hosts_raw, list) else []
        host = str(w.get("host")).strip() if w.get("host") else None
        if host and host not in hosts:
            hosts = [host] + hosts
        wait_sec = max(0.0, now - queued_ep) if (now is not None and queued_ep is not None) else None
        out.append(
            {
                "job_id": str(w.get("job_id") or "?"),
                "cid": w.get("cid"),
                "resource_owner": w.get("resource_owner"),
                "mib": _safe_int(w.get("mib")),
                "host": host,
                "hosts": hosts,
                "avoid_shared": bool(w.get("avoid_shared")),
                "prefer_whole": bool(w.get("prefer_whole")),
                "queued_epoch": queued_ep,
                "heartbeat_epoch": hb_ep,
                "wait_seconds": round(wait_sec, 1) if wait_sec is not None else None,
                "source": source_label,
            }
        )
    out.sort(key=lambda x: (x.get("queued_epoch") or 0.0, x.get("job_id") or ""))
    return out


def parse_gpu_sched(
    exp_dir: str,
    now: Optional[float] = None,
    stale_seconds: float = 300.0,
) -> Dict[str, Any]:
    """Read active/recent GPU reservations and live FIFO waiters from `gpu-sched.json`."""
    path = os.path.join(exp_dir, "gpu-sched.json")
    data, _ = read_json_safe(path)
    if not isinstance(data, dict):
        return {"reservations": [], "waiters": []}

    raw_res = data.get("reservations")
    items: List[Dict[str, Any]] = []
    iterable = raw_res.values() if isinstance(raw_res, dict) else (raw_res if isinstance(raw_res, list) else [])
    for res in iterable:
        if not isinstance(res, dict):
            continue
        items.append(
            {
                "job_id": res.get("job_id"),
                "status": res.get("status"),
                "host": res.get("host"),
                "index": _safe_int(res.get("index")),
                "mib": _safe_int(res.get("mib")),
                "active": bool(res.get("active")),
                "cid": res.get("cid"),
                "allocated_epoch": _finite_float(res.get("allocated_epoch")),
                "deadline_epoch": _finite_float(res.get("deadline_epoch")),
            }
        )
    waiters = _extract_waiters_from_sched(data, now=now, stale_seconds=stale_seconds)
    return {"reservations": items, "waiters": waiters}


def parse_shared_gpu_waiters(
    sched_path: Optional[str],
    now: Optional[float] = None,
    stale_seconds: float = 300.0,
) -> List[Dict[str, Any]]:
    """Read live FIFO waiters from the shared dynamic GPU pool state file."""
    if not sched_path or not os.path.isfile(sched_path):
        return []
    data, _ = read_json_safe(sched_path)
    return _extract_waiters_from_sched(
        data,
        now=now,
        stale_seconds=stale_seconds,
        source_label="dynamic_pool",
    )


def normalize_competition(name: str, config: Optional[Dict[str, Any]]) -> str:
    """Derive canonical competition slug from config or directory name prefixes."""
    cfg = config or {}
    mid_comp = (cfg.get("mid_submissions") or {}).get("competition")
    if isinstance(mid_comp, str) and mid_comp.strip():
        return mid_comp.strip()
    task_comp = (cfg.get("task") or {}).get("competition")
    if isinstance(task_comp, str) and task_comp.strip():
        return task_comp.strip()
    mcp_comp = ((cfg.get("mcp") or {}).get("binding") or {}).get("competition")
    if isinstance(mcp_comp, str) and mcp_comp.strip():
        return mcp_comp.strip()
    eval_cmd = (cfg.get("evaluation") or {}).get("command")
    if isinstance(eval_cmd, list):
        for idx, tok in enumerate(eval_cmd):
            if str(tok) == "--slug" and idx + 1 < len(eval_cmd):
                slug_val = str(eval_cmd[idx + 1] or "").strip()
                if slug_val:
                    return slug_val

    leaf = (name or "").split("/")[-1].strip().lower()
    for prefix, slug in _COMPETITION_PREFIXES:
        if leaf.startswith(prefix):
            return slug

    seg = re.split(r"[_-]+", leaf, maxsplit=1)[0]
    return seg or "unknown"


def _is_better_score(candidate: float, current: Optional[float], mode: str) -> bool:
    if current is None:
        return True
    if mode == "min":
        return candidate < current
    return candidate > current


def _score_delta(best: Optional[float], baseline: Optional[float], mode: str) -> Optional[float]:
    if best is None or baseline is None:
        return None
    return (baseline - best) if mode == "min" else (best - baseline)


def _find_native_event_files(run_dir: str, task_id: str) -> List[str]:
    task_dir = os.path.join(run_dir, "native", task_id)
    if not os.path.isdir(task_dir):
        return []
    files: List[str] = []
    direct = os.path.join(task_dir, "events.jsonl")
    if os.path.isfile(direct):
        files.append(direct)
    try:
        for entry in os.scandir(task_dir):
            if entry.is_dir(follow_symlinks=False) and entry.name.startswith("round-"):
                cand = os.path.join(entry.path, "events.jsonl")
                if os.path.isfile(cand):
                    files.append(cand)
    except OSError:
        pass
    return files


def compute_last_activity_epoch(
    run_dir: str,
    exp_dir: str,
    state: Optional[Dict[str, Any]],
) -> Optional[float]:
    """Compute latest file modification epoch across state, logs, and active tasks."""
    mtimes: List[float] = []
    probe_paths = [
        os.path.join(run_dir, "STATE.json"),
        os.path.join(run_dir, "events.jsonl"),
        os.path.join(run_dir, "live", "COST.json"),
        os.path.join(exp_dir, "director.stderr.log"),
    ]
    for path in probe_paths:
        st = _safe_stat(path)
        if st is not None:
            mtimes.append(st.st_mtime)

    if isinstance(state, dict):
        tasks = state.get("tasks")
        task_items = tasks.items() if isinstance(tasks, dict) else []
        for task_id, task_obj in task_items:
            if not isinstance(task_obj, dict):
                continue
            if str(task_obj.get("status") or "").lower() not in _ACTIVE_TASK_STATUSES:
                continue
            for ev_path in _find_native_event_files(run_dir, str(task_id)):
                st = _safe_stat(ev_path)
                if st is not None:
                    mtimes.append(st.st_mtime)

    return max(mtimes) if mtimes else None


def _pid_alive(pid: Any) -> bool:
    iv = _safe_int(pid)
    if iv is None or iv <= 1:
        return False
    try:
        os.kill(iv, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def compute_effective_status(
    state: Optional[Dict[str, Any]],
    discovered: DiscoveredRun,
    last_activity_epoch: Optional[float],
    now: float,
    pid_checker: Callable[[Any], bool] = _pid_alive,
) -> str:
    """Resolve effective run lifecycle status from STATE, systemd, PIDs, and mtime."""
    st = state or {}
    raw_status = str(st.get("status") or "unknown").strip().lower() or "unknown"
    phase = str(st.get("phase") or "").strip().lower()
    systemd = discovered.systemd

    if raw_status == "running":
        if systemd is not None and systemd.active_state == "active":
            return "closeout" if phase == "closeout" else "running"

        director_pid = (st.get("director") or {}).get("pid") if isinstance(st.get("director"), dict) else None
        if pid_checker(director_pid):
            return "closeout" if phase == "closeout" else "running"

        tasks = st.get("tasks")
        task_values = tasks.values() if isinstance(tasks, dict) else (tasks if isinstance(tasks, list) else [])
        for task_obj in task_values:
            if not isinstance(task_obj, dict):
                continue
            if str(task_obj.get("status") or "").lower() in _ACTIVE_TASK_STATUSES:
                if pid_checker(task_obj.get("pid")):
                    return "closeout" if phase == "closeout" else "running"

        if last_activity_epoch is not None and (now - last_activity_epoch) <= 120.0:
            return "closeout" if phase == "closeout" else "running"

        return "crashed"

    if systemd is not None and systemd.active_state == "failed" and raw_status == "unknown":
        return "failed"
    return raw_status


def _load_return_event_epochs(run_dir: str) -> Dict[str, float]:
    """Map candidate/task keys to return event epochs from `run/events.jsonl`."""
    path = os.path.join(run_dir, "events.jsonl")
    if not os.path.isfile(path):
        return {}
    mapping: Dict[str, float] = {}
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if '"return"' not in line:
                    continue
                try:
                    ev = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(ev, dict) or ev.get("type") != "return":
                    continue
                ep = _finite_float(ev.get("epoch"))
                if ep is None:
                    continue
                ret = ev.get("return") or {}
                cand_obj = ret.get("candidate") if isinstance(ret, dict) else None
                if isinstance(cand_obj, dict) and cand_obj.get("path"):
                    mapping[f"path:{cand_obj['path']}"] = ep
                task_id = ev.get("task_id")
                if task_id:
                    mapping[f"task:{task_id}"] = ep
    except OSError:
        return {}
    return mapping


def _extract_sub_metrics(results: Dict[str, Any], primary_metric: str) -> Dict[str, float]:
    skip = {"valid", primary_metric}
    out: Dict[str, float] = {}
    for k, v in results.items():
        if k in skip:
            continue
        fv = _finite_float(v)
        if fv is not None:
            out[k] = fv
            if len(out) >= 6:
                break
    return out


_QD_SKIP_SLICE_KEYS = {
    "valid",
    "rows",
    "molecules",
    "samples",
    "delivery_valid",
    "distinct_test_curves",
    "query_rows",
    "competition_rows",
    "unique_prompts",
    "pred_unique_classes",
    "num_samples",
    "n_samples",
    "n_rows",
    "count",
}


def _resolve_candidate_public_score(
    task_id: Optional[str],
    cid: str,
    scores: Dict[str, float],
) -> Optional[float]:
    if not scores:
        return None
    if task_id:
        direct = scores.get(f"{task_id}::{cid}")
        if direct is not None:
            return direct
    if cid in scores:
        return scores[cid]
    suffix = f"::{cid}"
    matches = [v for k, v in scores.items() if k.endswith(suffix)]
    if len(matches) == 1:
        return matches[0]
    return None


def extract_candidates(
    state: Optional[Dict[str, Any]],
    config: Optional[Dict[str, Any]],
    run_dir: str,
    resolve_event_epochs: bool = False,
    public_score_map: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """Extract candidates, QD frontier roles, lineage counts, dual-ruler scores, and series."""
    cfg = config or {}
    st = state or {}
    selection = cfg.get("selection") if isinstance(cfg.get("selection"), dict) else {}
    metric_name = str(selection.get("metric") or "").strip()
    metric_mode = str(selection.get("mode") or "max").strip().lower()
    if metric_mode not in ("min", "max"):
        metric_mode = "max"

    merged_pub_scores: Dict[str, float] = {}
    state_pub = st.get("mid_public_scores")
    if isinstance(state_pub, dict):
        for k, v in state_pub.items():
            fv = _finite_float(v)
            if fv is not None:
                merged_pub_scores[str(k)] = fv
    if isinstance(public_score_map, dict):
        for k, v in public_score_map.items():
            fv = _finite_float(v)
            if fv is not None:
                merged_pub_scores[str(k)] = fv

    raw_cands = st.get("candidates")
    cand_list = raw_cands if isinstance(raw_cands, list) else []
    event_epochs: Optional[Dict[str, float]] = None

    parsed_cands: List[Dict[str, Any]] = []
    baseline_score: Optional[float] = None
    best_local_score: Optional[float] = None
    best_local_candidate_id: Optional[str] = None
    best_deliverable_score: Optional[float] = None
    best_deliverable_candidate_id: Optional[str] = None
    has_non_baseline_deliverable_gain = False

    # Track QD frontier roles (mirroring archive_lineage.py)
    overall_best: Optional[Tuple[float, str]] = None
    best_by_family: Dict[str, Tuple[float, str]] = {}
    best_by_slice: Dict[str, Tuple[float, str]] = {}
    children_counts: Dict[str, int] = {}

    for idx, cand in enumerate(cand_list):
        if not isinstance(cand, dict):
            continue
        cid = str(cand.get("id") or f"cand-{idx}")
        task_id = cand.get("task_id")
        ret = cand.get("return") if isinstance(cand.get("return"), dict) else {}
        ev = ret.get("evaluation") if isinstance(ret.get("evaluation"), dict) else {}
        res = ev.get("results") if isinstance(ev.get("results"), dict) else {}
        ev_cfg = ev.get("config") if isinstance(ev.get("config"), dict) else {}

        cand_metric = metric_name or str(res.get("metric") or ev_cfg.get("metric") or "score")
        eval_valid = res.get("valid") is True
        score = _finite_float(res.get(cand_metric))
        if score is None and cand_metric != "score":
            score = _finite_float(res.get("score"))
        if not metric_name and res.get("metric"):
            metric_name = str(res["metric"])

        deliv = ret.get("delivery_validation") if isinstance(ret.get("delivery_validation"), dict) else {}
        deliv_res = deliv.get("results") if isinstance(deliv.get("results"), dict) else {}
        delivery_valid = bool(deliv.get("valid") is True or deliv_res.get("valid") is True)
        delivery_meta: Dict[str, Any] = {}
        for dkey in ("kernel_type", "code_file", "custom_files", "dataset_sources", "model_sources", "kernel_sources"):
            val = deliv_res.get(dkey, deliv.get(dkey))
            if val is not None:
                delivery_meta[dkey] = val

        source = cand.get("source")
        family = cand.get("family") or ret.get("family")
        parent_id = cand.get("code_parent_candidate_id")
        if parent_id:
            children_counts[str(parent_id)] = children_counts.get(str(parent_id), 0) + 1
        is_baseline = (
            source == "host_qualified_startpoint"
            or family == "baseline"
            or cid.startswith("baseline-")
            or cid == "t0-baseline"
        )

        # Timestamp resolution chain:
        # saved_epoch -> host_evaluation / receipt mtime -> events.jsonl -> ordinal
        ts_epoch = _finite_float(ret.get("saved_epoch"))
        ts_source = "saved_epoch" if ts_epoch is not None else ""
        if ts_epoch is None:
            for receipt_cand in (ret.get("host_evaluation"), ev_cfg.get("receipt")):
                if isinstance(receipt_cand, str) and receipt_cand:
                    rst = _safe_stat(receipt_cand)
                    if rst is not None:
                        ts_epoch = rst.st_mtime
                        ts_source = "receipt_mtime"
                        break
        if ts_epoch is None and resolve_event_epochs:
            if event_epochs is None:
                event_epochs = _load_return_event_epochs(run_dir)
            cand_meta = ret.get("candidate") if isinstance(ret.get("candidate"), dict) else {}
            cpath = cand_meta.get("path")
            if cpath and f"path:{cpath}" in event_epochs:
                ts_epoch = event_epochs[f"path:{cpath}"]
                ts_source = "events_jsonl"
            elif task_id and f"task:{task_id}" in event_epochs:
                ts_epoch = event_epochs[f"task:{task_id}"]
                ts_source = "events_jsonl"
        if ts_epoch is None:
            ts_source = "order"

        valid_scored = eval_valid and score is not None
        if valid_scored and score is not None:
            if is_baseline and baseline_score is None:
                baseline_score = score
            if _is_better_score(score, best_local_score, metric_mode):
                best_local_score = score
                best_local_candidate_id = cid
            if delivery_valid and _is_better_score(score, best_deliverable_score, metric_mode):
                best_deliverable_score = score
                best_deliverable_candidate_id = cid
            if overall_best is None or _is_better_score(score, overall_best[0], metric_mode):
                overall_best = (score, cid)
            if family:
                fam_key = str(family)
                prev_f = best_by_family.get(fam_key)
                if prev_f is None or _is_better_score(score, prev_f[0], metric_mode):
                    best_by_family[fam_key] = (score, cid)

        if eval_valid and isinstance(res, dict):
            slices_map: Dict[str, float] = {}
            for k, v in res.items():
                if k == cand_metric or k in _QD_SKIP_SLICE_KEYS or isinstance(v, bool):
                    continue
                fv = _finite_float(v)
                if fv is not None:
                    slices_map[k] = fv
                elif isinstance(v, dict) and k in ("slices", "fold_slices", "source_slices"):
                    for sk, sv in v.items():
                        sfv = _finite_float(sv)
                        if sfv is not None:
                            slices_map[f"{k}.{sk}"] = sfv
            for sk, sv in slices_map.items():
                prev_s = best_by_slice.get(sk)
                if prev_s is None or _is_better_score(sv, prev_s[0], metric_mode):
                    best_by_slice[sk] = (sv, cid)

        pub_score = _resolve_candidate_public_score(
            str(task_id) if task_id else None,
            cid,
            merged_pub_scores,
        )
        cand_meta = ret.get("candidate") if isinstance(ret.get("candidate"), dict) else {}
        artifact_path = str(cand_meta.get("delivery_path") or cand_meta.get("path") or "").strip() or None

        parsed_cands.append(
            {
                "id": cid,
                "order": idx,
                "task_id": task_id,
                "family": family,
                "source": source,
                "is_baseline": is_baseline,
                "deanchored": bool(cand.get("deanchored")),
                "code_parent_candidate_id": parent_id,
                "eval_valid": eval_valid,
                "delivery_valid": delivery_valid,
                "delivery_meta": delivery_meta or None,
                "artifact_path": artifact_path,
                "score": score if valid_scored else None,
                "raw_score": score,
                "public_score": pub_score,
                "timestamp_epoch": ts_epoch,
                "timestamp_source": ts_source,
                "conclusion": ret.get("conclusion"),
                "sub_metrics": _extract_sub_metrics(res, cand_metric) if isinstance(res, dict) else {},
            }
        )

    # Attach QD frontier roles & children_count
    roles_by_id: Dict[str, List[str]] = {}
    if overall_best is not None:
        roles_by_id.setdefault(overall_best[1], []).append("overall_best")
    for fam_key, (_, cid) in best_by_family.items():
        roles_by_id.setdefault(cid, []).append(f"family_best:{fam_key}")
    for sl_key, (_, cid) in best_by_slice.items():
        roles_by_id.setdefault(cid, []).append(f"slice_best:{sl_key}")

    for c in parsed_cands:
        cid = c["id"]
        c["children_count"] = children_counts.get(cid, 0)
        c["qd_roles"] = roles_by_id.get(cid, [])

    # Dual-ruler chosen_candidate_id (mirrors competition/benchmark profile choose_best)
    profile = cfg.get("profile") if cfg.get("profile") in ("competition", "benchmark") else "research"
    chosen_candidate_id: Optional[str] = best_deliverable_candidate_id or best_local_candidate_id
    if profile == "competition":
        eligible = [c for c in parsed_cands if c["delivery_valid"] and (c["public_score"] is not None or c["score"] is not None)]
        if eligible:
            sign = -1.0 if metric_mode == "max" else 1.0
            eligible.sort(
                key=lambda c: (
                    0 if c["public_score"] is not None else 1,
                    sign * c["public_score"] if c["public_score"] is not None else 0.0,
                    sign * c["score"] if c["score"] is not None else 0.0,
                    c["order"],
                )
            )
            chosen_candidate_id = eligible[0]["id"]
    elif profile == "benchmark":
        eligible = [
            c for c in parsed_cands
            if c.get("status") != "refuted" and c["delivery_valid"] and c["score"] is not None
        ]
        if eligible:
            sign = -1.0 if metric_mode == "max" else 1.0
            eligible.sort(key=lambda c: (sign * c["score"], c["order"]))
            chosen_candidate_id = eligible[0]["id"]

    # Determine whether any non-baseline candidate is delivery-valid and beats baseline
    for c in parsed_cands:
        if c["is_baseline"] or not c["delivery_valid"] or c["score"] is None:
            continue
        if baseline_score is None or _is_better_score(c["score"], baseline_score, metric_mode):
            has_non_baseline_deliverable_gain = True
            break

    # Build score series sorted by (timestamp_epoch if present, order)
    scored_points = [c for c in parsed_cands if c["score"] is not None]
    scored_points.sort(
        key=lambda c: (
            0 if c["timestamp_epoch"] is not None else 1,
            c["timestamp_epoch"] or 0.0,
            c["order"],
        )
    )
    running_best: Optional[float] = None
    running_deliv_best: Optional[float] = None
    score_series: List[Dict[str, Any]] = []
    for pt in scored_points:
        sc = pt["score"]
        if _is_better_score(sc, running_best, metric_mode):
            running_best = sc
        if pt["delivery_valid"] and _is_better_score(sc, running_deliv_best, metric_mode):
            running_deliv_best = sc
        score_series.append(
            {
                "id": pt["id"],
                "order": pt["order"],
                "task_id": pt["task_id"],
                "timestamp_epoch": pt["timestamp_epoch"],
                "score": sc,
                "public_score": pt["public_score"],
                "best_so_far": running_best,
                "best_deliverable_so_far": running_deliv_best,
                "delivery_valid": pt["delivery_valid"],
                "is_baseline": pt["is_baseline"],
                "family": pt["family"],
            }
        )

    by_cid = {c["id"]: c for c in parsed_cands}
    best_deliv_artifact = (
        by_cid[best_deliverable_candidate_id].get("artifact_path")
        if best_deliverable_candidate_id and best_deliverable_candidate_id in by_cid
        else None
    )
    best_pub_cid: Optional[str] = None
    best_pub_val: Optional[float] = None
    best_pub_artifact: Optional[str] = None
    for c in parsed_cands:
        ps = c.get("public_score")
        if ps is None:
            continue
        if best_pub_val is None or _is_better_score(ps, best_pub_val, metric_mode):
            best_pub_val = ps
            best_pub_cid = c["id"]
            best_pub_artifact = c.get("artifact_path")

    return {
        "metric_name": metric_name or "score",
        "metric_mode": metric_mode,
        "candidates": parsed_cands,
        "candidate_count": len(parsed_cands),
        "valid_candidate_count": len(scored_points),
        "deliverable_candidate_count": sum(1 for c in parsed_cands if c["delivery_valid"] and c["score"] is not None),
        "baseline_score": baseline_score,
        "best_local_score": best_local_score,
        "best_local_candidate_id": best_local_candidate_id,
        "best_deliverable_score": best_deliverable_score,
        "best_deliverable_candidate_id": best_deliverable_candidate_id,
        "best_deliverable_artifact_path": best_deliv_artifact,
        "best_public_candidate_id": best_pub_cid,
        "best_public_artifact_path": best_pub_artifact,
        "chosen_candidate_id": chosen_candidate_id,
        "delta_vs_baseline": _score_delta(best_local_score, baseline_score, metric_mode),
        "delta_deliverable_vs_baseline": _score_delta(best_deliverable_score, baseline_score, metric_mode),
        "has_non_baseline_deliverable_gain": has_non_baseline_deliverable_gain,
        "score_series": score_series,
    }


def parse_mid_and_public(
    run_dir: str,
    config: Optional[Dict[str, Any]],
    metric_mode: str,
) -> Dict[str, Any]:
    """Merge `<run>/live/MID_FEEDBACK.json` and optional `PUBLIC_HISTORY.json`."""
    cfg = config or {}
    mid_cfg = cfg.get("mid_submissions") if isinstance(cfg.get("mid_submissions"), dict) else {}
    mid_path = os.path.join(run_dir, "live", "MID_FEEDBACK.json")
    mid_data, _ = read_json_safe(mid_path)
    mid_dict = mid_data if isinstance(mid_data, dict) else {}; _lraw, _ = read_json_safe(os.path.join(run_dir, "control", "MID_LEDGER.json")); _lrows = [v for v in ((_lraw.get("items") or {}).values() if isinstance(_lraw, dict) and isinstance(_lraw.get("items"), dict) else []) if isinstance(v, dict)]

    fb_path = mid_cfg.get("feedback_path")
    pub_data: Any = None
    if isinstance(fb_path, str) and fb_path.strip() and os.path.isfile(fb_path):
        pub_data, _ = read_json_safe(fb_path)

    raw_items: List[Dict[str, Any]] = []
    for source_obj in (mid_dict, pub_data):
        if isinstance(source_obj, dict) and isinstance(source_obj.get("items"), list):
            raw_items.extend(item for item in source_obj["items"] if isinstance(item, dict))
        elif isinstance(source_obj, list):
            raw_items.extend(item for item in source_obj if isinstance(item, dict))

    deduped: Dict[str, Dict[str, Any]] = {}
    for idx, item in enumerate(raw_items):
        ref = item.get("submission_ref")
        key = (
            f"ref:{ref}"
            if ref not in (None, "")
            else f"row:{item.get('task_id')}:{item.get('candidate')}:{item.get('updated_epoch')}:{idx}"
        )
        prev = deduped.get(key)
        prev_ep = _finite_float((prev or {}).get("updated_epoch")) or 0.0
        cur_ep = _finite_float(item.get("updated_epoch")) or 0.0
        if prev is None or cur_ep >= prev_ep:
            deduped[key] = item

    submissions: List[Dict[str, Any]] = []
    best_public_score: Optional[float] = None
    public_score_map: Dict[str, float] = {}
    t0_public_score: Optional[float] = _finite_float(mid_cfg.get("t0_public_score"))
    deduped_saved_count = 0
    default_sub_filename = str(mid_cfg.get("submission_filename") or "submission.csv").strip() or "submission.csv"
    terminal_phases = {"scored", "failed", "rejected_quota", "deduped_existing"}

    for item in deduped.values():
        ps = _finite_float(item.get("public_score"))
        tid = item.get("task_id")
        cand = item.get("candidate")
        phase = str(item.get("phase") or "").strip().lower() or None
        is_t0 = str(tid or "") == "t0-baseline" or str(cand or "") == "t0-baseline"
        if phase == "deduped_existing":
            deduped_saved_count += 1
        if ps is not None:
            if _is_better_score(ps, best_public_score, metric_mode):
                best_public_score = ps
            if is_t0 and t0_public_score is None:
                t0_public_score = ps
            if tid and cand:
                public_score_map[f"{tid}::{cand}"] = ps
            elif cand:
                public_score_map[str(cand)] = ps

        _ref = str(item.get("submission_ref") or "").strip(); _lr = next((v for v in _lrows if _ref and str(v.get("submission_ref") or "").strip() == _ref), None) or next((v for v in _lrows if (not _ref or not str(v.get("submission_ref") or "").strip()) and ((item.get("candidate_record_id") and v.get("candidate_record_id") == item.get("candidate_record_id")) or (tid and cand and v.get("task_id") == tid and v.get("candidate") == cand))), {}); raw_fp = item.get("bundle_fingerprint") or (_lr or {}).get("bundle_fingerprint")
        fp_short = str(raw_fp)[:8] if isinstance(raw_fp, str) and raw_fp.strip() else None
        sub_fn = str(item.get("submission_filename") or default_sub_filename)
        submissions.append(
            {
                "task_id": tid,
                "candidate": cand,
                "phase": phase,
                "submission_ref": item.get("submission_ref"),
                "public_score": ps,
                "submission_status": item.get("submission_status"),
                "is_kernels_only": item.get("is_kernels_only"),
                "quota_consumed": item.get("quota_consumed"),
                "deduped_from": item.get("deduped_from"),
                "skip_dataset_push": bool(item.get("skip_dataset_push"))
                or (item.get("has_custom_payload") is False),
                "has_custom_payload": item.get("has_custom_payload"),
                "submission_filename": sub_fn,
                "bundle_fingerprint": fp_short, "bundle_fingerprint_full": raw_fp, "kernel_version": item.get("kernel_version") if item.get("kernel_version") not in (None, "") else (_lr or {}).get("kernel_version"), "candidate_record_id": item.get("candidate_record_id") or (_lr or {}).get("candidate_record_id"), "account_name": item.get("account_name") or (_lr or {}).get("account_name"), "kaggle_owner": item.get("kaggle_owner") or (_lr or {}).get("kaggle_owner"),
                "kernel": item.get("kernel"),
                "is_t0": is_t0,
                "error": item.get("error"),
                "updated_epoch": _finite_float(item.get("updated_epoch")),
            }
        )

    submissions.sort(key=lambda x: x.get("updated_epoch") or 0.0)
    quota = mid_dict.get("quota") if isinstance(mid_dict.get("quota"), dict) else {}

    in_flight_item = next(
        (s for s in reversed(submissions) if s.get("phase") and s["phase"] not in terminal_phases),
        None,
    )
    latest_sub = submissions[-1] if submissions else None
    latest_failed = bool(latest_sub and latest_sub.get("phase") == "failed")
    has_public_gain_over_t0 = False
    if best_public_score is not None:
        if t0_public_score is None:
            # Any scored non-t0 submission counts as live public progress when no t0 baseline exists
            has_public_gain_over_t0 = any(
                s.get("public_score") is not None and not s.get("is_t0") for s in submissions
            )
        else:
            has_public_gain_over_t0 = _is_better_score(best_public_score, t0_public_score, metric_mode)

    used_mid = _safe_int(mid_dict.get("used_mid"))
    max_mid = _safe_int(mid_dict.get("max_mid"), _safe_int(mid_cfg.get("mid_cap")))
    remaining_mid = _safe_int(mid_dict.get("remaining_mid"))
    if remaining_mid is None and max_mid is not None and used_mid is not None:
        remaining_mid = max(0, max_mid - used_mid)

    return {
        "enabled": bool(mid_cfg.get("enabled")),
        "auto_calibrate_t0": bool(mid_cfg.get("auto_calibrate_t0")),
        "submission_filename": default_sub_filename,
        "used_mid": used_mid,
        "max_mid": max_mid,
        "remaining_mid": remaining_mid,
        "daily_limit": _safe_int(quota.get("daily_limit")),
        "used_today": _safe_int(quota.get("used_today")),
        "remaining_today": _safe_int(quota.get("remaining_today")),
        "reserve_final": _safe_int(quota.get("reserve_final"), _safe_int(mid_cfg.get("reserve_final"))),
        "quota_checked_epoch": _finite_float(quota.get("checked_epoch")) or _finite_float(mid_dict.get("updated_epoch")),
        "is_kernels_only": quota.get("is_kernels_only", mid_cfg.get("is_kernels_only")),
        "submissions_disabled": quota.get("submissions_disabled"),
        "best_public_score": best_public_score,
        "t0_public_score": t0_public_score,
        "has_public_gain_over_t0": has_public_gain_over_t0,
        "deduped_saved_count": deduped_saved_count,
        "in_flight_phase": in_flight_item.get("phase") if in_flight_item else None,
        "in_flight_updated_epoch": in_flight_item.get("updated_epoch") if in_flight_item else None,
        "latest_failed": latest_failed,
        "public_score_map": public_score_map,
        "submission_count": len(submissions),
        "submissions": submissions,
    }


def parse_shared_board(run_dir: str) -> Optional[Dict[str, Any]]:
    """Parse Swarm-style `live/board/BOARD.md` (or fallback `live/BOARD.md`) into table rows."""
    board_path = None
    path_label = ""
    for rel in (os.path.join("live", "board", "BOARD.md"), os.path.join("live", "BOARD.md")):
        cand = os.path.join(run_dir, rel)
        if os.path.isfile(cand):
            board_path = cand
            path_label = f"run/{rel}"
            break
    if not board_path:
        return None
    st = _safe_stat(board_path)
    try:
        with open(board_path, "r", encoding="utf-8", errors="replace") as fh:
            raw = fh.read(65536)
    except OSError:
        return None

    headers: List[str] = []
    rows: List[Dict[str, str]] = []
    for line in raw.splitlines():
        s = line.strip()
        if not (s.startswith("|") and s.endswith("|")):
            continue
        cells = [c.strip() for c in s.strip("|").split("|")]
        if not cells:
            continue
        if all(re.fullmatch(r":?-{2,}:?", c) for c in cells if c):
            continue
        if not headers:
            headers = [c.lower() for c in cells]
            continue
        row_map = {
            headers[i]: (cells[i] if i < len(cells) else "")
            for i in range(len(headers))
        }
        ws_raw = row_map.get("workspace", "")
        ws_short = os.path.basename(ws_raw.rstrip("/")) if ws_raw and ws_raw != "-" else "-"
        rows.append(
            {
                "candidate": row_map.get("candidate") or row_map.get("task_id") or "-",
                "line": row_map.get("line") or "-",
                "status": row_map.get("status") or "-",
                "local_dev": row_map.get("local_dev") or "-",
                "real_lb": row_map.get("real_lb") or "-",
                "summary": row_map.get("summary") or "-",
                "workspace": ws_short,
            }
        )
    return {
        "exists": True,
        "path_label": path_label,
        "mtime_epoch": st.st_mtime if st is not None else None,
        "rows": rows[:45],
    }


def parse_goal_md(run_dir: str) -> Optional[str]:
    """Read concise 1-page `inputs/GOAL.md` (competition profile)."""
    goal_path = os.path.join(run_dir, "inputs", "GOAL.md")
    if not os.path.isfile(goal_path):
        return None
    try:
        with open(goal_path, "r", encoding="utf-8", errors="replace") as fh:
            text = fh.read(4096).strip()
        return text or None
    except OSError:
        return None


_RESEARCH_MD_RE = re.compile(r"^[A-Za-z0-9._-]+\.md$")


def _extract_md_title(path: str, fallback: str) -> str:
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            head = fh.read(768)
    except OSError:
        return fallback
    question = ""
    heading = ""
    for raw_line in head.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("#") and not heading:
            heading = line.lstrip("#").strip()
        low = line.lower()
        if ("**question**" in low or "**query**" in low) and ":" in line:
            question = line.split(":", 1)[1].strip().strip("*` ")
            if question:
                break
    if question and (not heading or heading.lower().startswith("deep research report")):
        return question[:140]
    return (heading or question or fallback)[:140]


def list_research_report_filenames(run_dir: str) -> List[str]:
    """Enumerate all valid readable `run/live/research/*.md` filenames (unbounded, read-only)."""
    base_dir = Path(run_dir, "live", "research")
    try:
        if not base_dir.is_dir():
            return []
        resolved_base = base_dir.resolve()
        entries = list(os.scandir(resolved_base))
    except OSError:
        return []
    names: List[str] = []
    for entry in entries:
        if not _RESEARCH_MD_RE.match(entry.name):
            continue
        try:
            target = (resolved_base / entry.name).resolve()
            target.relative_to(resolved_base)
            if target.is_file():
                names.append(entry.name)
        except (OSError, ValueError):
            continue
    return sorted(names)


def parse_research_reports(run_dir: str, limit: int = 30) -> List[Dict[str, Any]]:
    """Index `run/live/research/*.md` deep-research & prior-art briefs (read-only metadata)."""
    rdir = os.path.join(run_dir, "live", "research")
    if not os.path.isdir(rdir):
        return []
    out: List[Dict[str, Any]] = []
    try:
        entries = list(os.scandir(rdir))
    except OSError:
        return []
    for entry in entries:
        if not entry.is_file() or not _RESEARCH_MD_RE.match(entry.name):
            continue
        try:
            st = entry.stat()
        except OSError:
            continue
        if st.st_size <= 0:
            continue
        out.append(
            {
                "filename": entry.name,
                "title": _extract_md_title(entry.path, entry.name[:-3]),
                "bytes": st.st_size,
                "mtime_epoch": st.st_mtime,
            }
        )
    out.sort(key=lambda x: (-(float(x.get("mtime_epoch") or 0.0)), x["filename"]))
    return out[:limit]


def read_research_report(
    discovered: DiscoveredRun,
    filename: str,
    max_bytes: int = 131072,
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Read a single `run/live/research/<filename>.md` report with strict containment check."""
    clean = (filename or "").strip()
    if not _RESEARCH_MD_RE.match(clean):
        return None, "invalid_research_filename"
    base_dir = Path(discovered.run_dir, "live", "research").resolve()
    if not base_dir.is_dir():
        return None, "report_not_found"
    target = (base_dir / clean).resolve()
    try:
        target.relative_to(base_dir)
    except ValueError:
        return None, "invalid_research_filename"
    if not target.is_file():
        return None, "report_not_found"
    try:
        st = target.stat()
        with target.open("rb") as fh:
            raw = fh.read(max_bytes + 1)
    except OSError:
        return None, "read_error"
    truncated = len(raw) > max_bytes
    text = raw[:max_bytes].decode("utf-8", errors="replace")
    return (
        {
            "run_id": discovered.run_id,
            "run_name": discovered.name,
            "filename": clean,
            "title": _extract_md_title(str(target), clean[:-3]),
            "bytes": st.st_size,
            "mtime_epoch": st.st_mtime,
            "truncated": truncated,
            "content": text,
        },
        None,
    )


def parse_exploration_health(
    run_dir: str,
    state: Optional[Dict[str, Any]],
    cand_info: Dict[str, Any],
) -> Dict[str, Any]:
    """Summarize deanchor / paradigm-break / principle_collapse / research citation health."""
    st = state if isinstance(state, dict) else {}
    raw_tasks = st.get("tasks")
    task_objs: List[Dict[str, Any]] = []
    if isinstance(raw_tasks, dict):
        task_objs = [v for v in raw_tasks.values() if isinstance(v, dict)]
    elif isinstance(raw_tasks, list):
        task_objs = [v for v in raw_tasks if isinstance(v, dict)]

    total_nb_tasks = 0
    deanchor_tasks = 0
    research_cited_tasks = 0
    for tobj in task_objs:
        tdesc = tobj.get("task") if isinstance(tobj.get("task"), dict) else {}
        tid = str(tobj.get("id") or tdesc.get("id") or "")
        fam = str(tobj.get("family") or tdesc.get("family") or "").lower()
        if tid.startswith("baseline-") or fam == "baseline":
            continue
        total_nb_tasks += 1
        if bool(tobj.get("deanchor") or tdesc.get("deanchor")):
            deanchor_tasks += 1
        ev_refs = tdesc.get("evidence_refs") or tobj.get("evidence_refs") or []
        txt_blob = " ".join(
            str(x)
            for x in [
                *(ev_refs if isinstance(ev_refs, list) else [ev_refs]),
                tdesc.get("question") or "",
                tdesc.get("hypothesis") or "",
            ]
        ).lower()
        if "live/research/" in txt_blob or "dr-202" in txt_blob or "prior_art" in txt_blob or "prior-art" in txt_blob:
            research_cited_tasks += 1

    cands = cand_info.get("candidates") or []
    base_sc = cand_info.get("baseline_score")
    mode = str(cand_info.get("metric_mode") or "max")
    deanchor_cands = [c for c in cands if c.get("deanchored") and not c.get("is_baseline")]
    deanchor_beat_base = sum(
        1
        for c in deanchor_cands
        if c.get("delivery_valid")
        and c.get("score") is not None
        and (base_sc is None or _is_better_score(c["score"], base_sc, mode))
    )

    streak: Optional[int] = None
    principle_collapse = False
    remaining_gap: Optional[float] = None
    for rel in (os.path.join("live", "board", "BOARD.md"), os.path.join("live", "BOARD.md")):
        bp = os.path.join(run_dir, rel)
        if not os.path.isfile(bp):
            continue
        try:
            with open(bp, "r", encoding="utf-8", errors="replace") as fh:
                head = fh.read(4096)
        except OSError:
            continue
        m_st = re.search(r"anchor_no_gain_streak=(\d+)", head)
        if m_st:
            streak = int(m_st.group(1))
        if "PRINCIPLE_COLLAPSE" in head:
            principle_collapse = True
        m_gap = re.search(r"gap_to_sota=([+-]?\d+(?:\.\d+)?)", head)
        if m_gap:
            remaining_gap = _finite_float(m_gap.group(1))
        break

    return {
        "total_nb_tasks": total_nb_tasks,
        "deanchor_tasks": deanchor_tasks,
        "deanchor_candidates": len(deanchor_cands),
        "deanchor_beat_baseline": deanchor_beat_base,
        "research_cited_tasks": research_cited_tasks,
        "anchor_no_gain_streak": streak,
        "principle_collapse": principle_collapse,
        "remaining_gap": remaining_gap,
    }


def _summarize_tasks(state: Optional[Dict[str, Any]]) -> Tuple[Dict[str, int], Dict[str, int], int, int]:
    """Return `(status_counts, non_baseline_counts, total_tasks, non_baseline_count)`."""
    counts = {
        "running": 0,
        "pending": 0,
        "evaluating": 0,
        "completed": 0,
        "blocked": 0,
        "failed": 0,
        "other": 0,
    }
    nb_counts = dict(counts)
    st = state or {}
    raw_tasks = st.get("tasks")
    iterable: Iterable[Tuple[str, Dict[str, Any]]]
    if isinstance(raw_tasks, dict):
        iterable = [(str(k), v) for k, v in raw_tasks.items() if isinstance(v, dict)]
    elif isinstance(raw_tasks, list):
        iterable = [(str(v.get("id") or i), v) for i, v in enumerate(raw_tasks) if isinstance(v, dict)]
    else:
        iterable = []

    total = 0
    non_baseline = 0
    for tid, tobj in iterable:
        total += 1
        status = str(tobj.get("status") or "other").strip().lower()
        bucket = status if status in counts else "other"
        counts[bucket] += 1
        family = str(tobj.get("family") or "").lower()
        if not tid.startswith("baseline-") and family != "baseline":
            non_baseline += 1
            nb_counts[bucket] += 1

    return counts, nb_counts, total, non_baseline


def compute_summary_signature(discovered: DiscoveredRun) -> Tuple[Any, ...]:
    """Cheap stat signature used by `BoardStateStore` to skip unchanged re-parses."""
    run_dir = discovered.run_dir
    exp_dir = discovered.exp_dir
    sig_files = [
        os.path.join(run_dir, "CONFIG.json"),
        os.path.join(run_dir, "STATE.json"),
        os.path.join(run_dir, "live", "COST.json"),
        os.path.join(run_dir, "live", "MID_FEEDBACK.json"),
        os.path.join(run_dir, "live", "board", "BOARD.md"),
        os.path.join(run_dir, "live", "BOARD.md"),
        os.path.join(run_dir, "live", "research"),
        os.path.join(exp_dir, "SERVICE_ENV.json"),
        os.path.join(exp_dir, "gpu-sched.json"),
        os.path.join(exp_dir, "OFFICIAL_GRADE.json"),
        os.path.join(run_dir, "OFFICIAL_GRADE.json"),
        os.path.join(exp_dir, "OFFICIAL_GRADE_EARLY_STOP.json"),
        os.path.join(run_dir, "OFFICIAL_GRADE_EARLY_STOP.json"),
        os.path.join(os.path.dirname(exp_dir), f"{os.path.basename(exp_dir)}-meta", "PRIVATE_GRADE.json"),
    ]
    sd = discovered.systemd
    sd_sig = (sd.active_state, sd.sub_state, sd.main_pid) if sd else None
    cost_path = os.path.join(run_dir, "COST.json")
    return (tuple(_file_sig(p) for p in sig_files), _file_sig(cost_path), sd_sig)


def parse_run_summary(
    discovered: DiscoveredRun,
    now: float,
    cost_tail_bytes: int = 262144,
    prev_summary: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Parse lightweight run summary for overview & compare views."""
    run_dir = discovered.run_dir
    exp_dir = discovered.exp_dir
    warnings: List[str] = []

    config_data, cfg_err = read_json_safe(os.path.join(run_dir, "CONFIG.json"))
    if cfg_err:
        warnings.append(cfg_err)
    state_data, state_err = read_json_safe(os.path.join(run_dir, "STATE.json"))
    if state_err:
        warnings.append(state_err)

    # Partial write resilience: fall back to last valid summary if STATE.json is mid-write
    if state_data is None and state_err and prev_summary is not None:
        fallback = dict(prev_summary)
        fallback["parse_warning"] = state_err
        return fallback

    cfg = config_data if isinstance(config_data, dict) else {}
    st = state_data if isinstance(state_data, dict) else {}

    live_cost, live_cost_err = read_json_safe(os.path.join(run_dir, "live", "COST.json"))
    if live_cost_err:
        warnings.append(live_cost_err)
    lc = live_cost if isinstance(live_cost, dict) else {}

    last_activity_epoch = compute_last_activity_epoch(run_dir, exp_dir, st)
    effective_status = compute_effective_status(st, discovered, last_activity_epoch, now)

    raw_status = str(st.get("status") or "unknown").strip().lower() or "unknown"
    is_active_run = effective_status in {"running", "closeout", "crashed"}

    # Read COST.json tail for active runs (or if live/COST.json missing)
    cost_path = os.path.join(run_dir, "COST.json")
    cost_tail: Dict[str, Any] = {
        "head_stats": {},
        "recent_completed_count": 0,
        "recent_error_count": 0,
        "latest_request_error": False,
        "recent_http_errors": [],
        "last_request_epoch": None,
    }
    if is_active_run or not lc:
        cost_tail = parse_cost_tail(cost_path, tail_bytes=cost_tail_bytes)

    head = cost_tail["head_stats"]
    spent = lc.get("spent") if isinstance(lc.get("spent"), dict) else {}
    remaining = lc.get("remaining") if isinstance(lc.get("remaining"), dict) else {}
    limits = lc.get("limits") if isinstance(lc.get("limits"), dict) else {}
    gpu_wall = lc.get("gpu_job_wall") if isinstance(lc.get("gpu_job_wall"), dict) else {}
    cfg_budget = cfg.get("budget") if isinstance(cfg.get("budget"), dict) else {}

    started_epoch = _finite_float(cfg.get("started_epoch"))
    if started_epoch is None and discovered.systemd is not None:
        started_epoch = discovered.systemd.active_enter_epoch
    if started_epoch is None:
        st_state = _safe_stat(os.path.join(run_dir, "STATE.json"))
        if st_state is not None:
            started_epoch = st_state.st_mtime

    deadline_epoch = _finite_float(limits.get("deadline_epoch")) or _finite_float(
        cfg_budget.get("deadline_epoch")
    )
    research_deadline_epoch = _finite_float(lc.get("research_deadline_epoch"))
    remaining_seconds = _finite_float(remaining.get("seconds"))
    if remaining_seconds is None and deadline_epoch is not None and is_active_run:
        remaining_seconds = deadline_epoch - now

    if is_active_run and started_epoch is not None:
        elapsed_seconds = max(0.0, now - started_epoch)
    elif started_epoch is not None and last_activity_epoch is not None:
        elapsed_seconds = max(0.0, last_activity_epoch - started_epoch)
    else:
        elapsed_seconds = _finite_float(head.get("wall_seconds"))

    selection = cfg.get("selection") if isinstance(cfg.get("selection"), dict) else {}
    raw_mode = str(selection.get("mode") or "max").strip().lower()
    if raw_mode not in ("min", "max"):
        raw_mode = "max"
    public_info = parse_mid_and_public(run_dir, cfg, raw_mode)
    cand_summary = extract_candidates(
        st,
        cfg,
        run_dir,
        resolve_event_epochs=False,
        public_score_map=public_info.get("public_score_map"),
    )
    metric_mode = cand_summary["metric_mode"]
    if metric_mode != raw_mode:
        public_info = parse_mid_and_public(run_dir, cfg, metric_mode)
    task_counts, non_baseline_task_counts, task_total, non_baseline_tasks = _summarize_tasks(st)

    service_env = parse_service_env(exp_dir)
    gpu_sched = parse_gpu_sched(exp_dir, now=now)
    active_reservations = [r for r in gpu_sched["reservations"] if r.get("active")]
    if not active_reservations:
        active_reservations = [
            r for r in gpu_sched["reservations"] if r.get("status") == "reserved"
        ]

    # Build GPU slot bindings from SERVICE_ENV + gpu-sched
    gpu_slots: List[Dict[str, Any]] = []
    seen_slots = set()
    for r in active_reservations:
        host = r.get("host")
        idx = r.get("index")
        if host and idx is not None and (host, idx) not in seen_slots:
            seen_slots.add((host, idx))
            gpu_slots.append(
                {
                    "host": str(host),
                    "index": idx,
                    "active": bool(r.get("active")),
                    "job_id": r.get("job_id"),
                }
            )
    if not gpu_slots:
        for pool_label, pool_info in service_env["remote_pools"].items():
            for idx in pool_info.get("indices", []):
                if (pool_label, idx) not in seen_slots:
                    seen_slots.add((pool_label, idx))
                    gpu_slots.append({"host": pool_label, "index": idx, "active": False})
    if not gpu_slots and service_env["remote_label"]:
        for idx in service_env["allowed_indices"]:
            gpu_slots.append(
                {
                    "host": service_env["remote_label"],
                    "index": idx,
                    "active": False,
                }
            )

    inputs = cfg.get("inputs") if isinstance(cfg.get("inputs"), dict) else {}
    model_cfg = cfg.get("model") if isinstance(cfg.get("model"), dict) else {}
    dir_model_cfg = cfg.get("director_model") if isinstance(cfg.get("director_model"), dict) else {}
    exec_tiers = cfg.get("executor_tiers") if isinstance(cfg.get("executor_tiers"), dict) else {}
    director_state = st.get("director") if isinstance(st.get("director"), dict) else {}

    model_requests = _safe_int(spent.get("model_requests"), _safe_int(head.get("model_requests")))
    input_tokens = _safe_int(spent.get("input_tokens"), _safe_int(head.get("input_tokens")))
    output_tokens = _safe_int(spent.get("output_tokens"), _safe_int(head.get("output_tokens")))
    cost_usd = _finite_float(spent.get("cost_usd"))
    if cost_usd is None:
        cost_usd = _finite_float(head.get("cost_usd"))

    gpu_limit = _finite_float(gpu_wall.get("limit_seconds")) or _finite_float(
        cfg_budget.get("gpu_seconds")
    )
    gpu_charged = _finite_float(gpu_wall.get("charged_seconds"))
    if gpu_charged is None:
        gpu_charged = _finite_float(head.get("gpu_job_wall_seconds"))
    gpu_reserved = _finite_float(gpu_wall.get("reserved_seconds"))
    if gpu_reserved is None:
        gpu_reserved = _finite_float(head.get("gpu_job_reserved_seconds"))

    competition = normalize_competition(discovered.name, cfg)
    sd = discovered.systemd
    profile = cfg.get("profile") if cfg.get("profile") in ("competition", "benchmark") else "research"
    bench_meta = cfg.get("benchmark") if isinstance(cfg.get("benchmark"), dict) else {}
    benchmark_scope = str(bench_meta.get("scope")).strip() if bench_meta.get("scope") else None
    has_shared_board = os.path.isfile(os.path.join(run_dir, "live", "board", "BOARD.md")) or os.path.isfile(
        os.path.join(run_dir, "live", "BOARD.md")
    )
    rt = cost_tail.get("routing_summary") or {}
    exploration_health = parse_exploration_health(run_dir, st, cand_summary)
    research_reports = parse_research_reports(run_dir)
    selected_dir = os.path.join(run_dir, "selected")
    best_deliv_artifact = cand_summary.get("best_deliverable_artifact_path")
    if not best_deliv_artifact and os.path.isdir(selected_dir):
        try:
            sel_entries = sorted(e.path for e in os.scandir(selected_dir) if not e.name.startswith("."))
            if sel_entries:
                best_deliv_artifact = sel_entries[0]
        except OSError:
            pass

    official_grade, _ = load_mlebench_grade_for_run(exp_dir, run_dir)
    interrupted_record, _ = read_json_safe(os.path.join(exp_dir, "INTERRUPTED.json"))
    if interrupted_record is None:
        interrupted_record, _ = read_json_safe(os.path.join(run_dir, "INTERRUPTED.json"))
    native_cfg = cfg.get("native") if isinstance(cfg.get("native"), dict) else {}
    run_seed = native_cfg.get("seed") if isinstance(native_cfg.get("seed"), int) else (
        bench_meta.get("seed") if isinstance(bench_meta.get("seed"), int) else None
    )
    batch_low = (discovered.batch or "").lower()
    is_mlebench = bool(
        "mlebench" in batch_low
        or "mle-bench" in batch_low
        or official_grade is not None
        or (profile == "benchmark" and bench_meta.get("suite") == "mle-bench")
    )
    if official_grade and official_grade.get("competition_id"):
        competition = str(official_grade["competition_id"])
    elif bench_meta.get("task"):
        competition = str(bench_meta["task"])

    _cby = {c["id"]: c for c in cand_summary["candidates"] if c.get("artifact_path")}
    _best_psub = min([{**s, "candidate_id": cid, "artifact_path": _cby[cid]["artifact_path"], "artifact_fingerprint": s.get("bundle_fingerprint_full")} for s in public_info["submissions"] if s.get("phase") == "scored" and s.get("public_score") is not None and not s.get("error") and s.get("bundle_fingerprint_full") and (lambda st: ("complete" in st or "scored" in st) and not any(b in st for b in ("error", "pending", "fail", "cancel", "running", "queued", "wait", "stalled", "timeout", "unknown")))(str(s.get("submission_status") or "").strip().lower()) for cid in [next((k for k in (s.get("candidate_record_id"), s.get("candidate"), (f"{s.get('task_id')}:{str(s.get('candidate') or '').rsplit('-', 1)[-1]}" if s.get("task_id") and "-" in str(s.get("candidate") or "") else None)) if k and k in _cby), None)] if cid], key=lambda s: (-s["public_score"] if metric_mode == "max" else s["public_score"]), default=None)
    return {
        "run_id": discovered.run_id,
        "batch": discovered.batch,
        "name": discovered.name,
        "exp_dir": exp_dir,
        "competition": competition,
        "is_mlebench": is_mlebench,
        "benchmark_scope": benchmark_scope,
        "interrupted": interrupted_record if isinstance(interrupted_record, dict) else None,
        "seed": run_seed,
        "official_grade": official_grade,
        "run_dir_label": os.path.join(discovered.batch, discovered.name),
        "profile": profile,
        "has_shared_board": has_shared_board,
        "condition": cfg.get("condition"),
        "u_enabled": bool(cfg.get("u_enabled")),
        "p_version": inputs.get("p_version"),
        "m_version": inputs.get("m_version"),
        "director_model": dir_model_cfg.get("name") or model_cfg.get("name"),
        "executor_tiers": {
            k: (v.get("name") if isinstance(v, dict) else v)
            for k, v in exec_tiers.items()
        },
        "raw_status": raw_status,
        "effective_status": effective_status,
        "phase": st.get("phase"),
        "revision": _safe_int(st.get("revision")),
        "director_invocations": _safe_int(st.get("director_invocations")),
        "director_status": director_state.get("status"),
        "director_owner": director_state.get("owner"),
        "started_epoch": started_epoch,
        "deadline_epoch": deadline_epoch,
        "research_deadline_epoch": research_deadline_epoch,
        "elapsed_seconds": elapsed_seconds,
        "remaining_seconds": remaining_seconds,
        "last_activity_epoch": last_activity_epoch,
        "metric_name": cand_summary["metric_name"],
        "metric_mode": metric_mode,
        "baseline_score": cand_summary["baseline_score"],
        "best_local_score": cand_summary["best_local_score"],
        "best_local_candidate_id": cand_summary["best_local_candidate_id"],
        "best_deliverable_score": cand_summary["best_deliverable_score"],
        "best_deliverable_candidate_id": cand_summary["best_deliverable_candidate_id"],
        "best_deliverable_artifact_path": best_deliv_artifact,
        "best_public_candidate_id": _best_psub["candidate_id"] if _best_psub else cand_summary.get("best_public_candidate_id"), "best_public_submission": _best_psub,
        "best_public_artifact_path": _best_psub["artifact_path"] if _best_psub else cand_summary.get("best_public_artifact_path"),
        "chosen_candidate_id": cand_summary["chosen_candidate_id"],
        "delta_vs_baseline": cand_summary["delta_vs_baseline"],
        "delta_deliverable_vs_baseline": cand_summary["delta_deliverable_vs_baseline"],
        "has_non_baseline_deliverable_gain": cand_summary["has_non_baseline_deliverable_gain"],
        "candidate_count": cand_summary["candidate_count"],
        "valid_candidate_count": cand_summary["valid_candidate_count"],
        "deliverable_candidate_count": cand_summary["deliverable_candidate_count"],
        "sparkline": [
            {
                "s": pt["score"],
                "b": pt["best_so_far"],
                "d": pt["delivery_valid"],
                "base": pt["is_baseline"],
            }
            for pt in cand_summary["score_series"][-24:]
        ],
        "best_public_score": public_info["best_public_score"],
        "t0_public_score": public_info["t0_public_score"],
        "has_public_gain_over_t0": public_info["has_public_gain_over_t0"],
        "public_submissions_count": public_info["submission_count"],
        "mid_enabled": public_info["enabled"],
        "auto_calibrate_t0": public_info["auto_calibrate_t0"],
        "submission_filename": public_info["submission_filename"],
        "mid_deduped_saved": public_info["deduped_saved_count"],
        "mid_in_flight_phase": public_info["in_flight_phase"],
        "mid_in_flight_updated_epoch": public_info["in_flight_updated_epoch"],
        "mid_latest_failed": public_info["latest_failed"],
        "used_mid": public_info["used_mid"],
        "max_mid": public_info["max_mid"],
        "remaining_mid": public_info["remaining_mid"],
        "daily_limit": public_info["daily_limit"],
        "used_today": public_info["used_today"],
        "remaining_today": public_info["remaining_today"],
        "mid_reserve_final": public_info["reserve_final"],
        "mid_quota_checked_epoch": public_info["quota_checked_epoch"],
        "submissions_disabled": public_info["submissions_disabled"],
        "is_kernels_only": public_info["is_kernels_only"],
        "task_counts": task_counts,
        "non_baseline_task_counts": non_baseline_task_counts,
        "task_total": task_total,
        "non_baseline_tasks": non_baseline_tasks,
        "model_requests": model_requests,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "cost_usd": cost_usd,
        "gpu_limit_seconds": gpu_limit,
        "gpu_charged_seconds": gpu_charged,
        "gpu_reserved_seconds": gpu_reserved,
        "gpu_binding": {
            "remote_label": service_env["remote_label"],
            "allowed_indices": service_env["allowed_indices"],
            "remote_pools": service_env["remote_pools"],
            "dynamic_gpu_pool": service_env["dynamic_gpu_pool"],
            "slots": gpu_slots,
        },
        "gpu_waiters": gpu_sched["waiters"],
        "http_tail": {
            "recent_completed_count": cost_tail["recent_completed_count"],
            "recent_error_count": cost_tail["recent_error_count"],
            "latest_request_error": cost_tail["latest_request_error"],
        },
        "routing_tail": {
            "sample_count": rt.get("sample_count", 0),
            "subscription_count": rt.get("subscription_count", 0),
            "fallback_count": rt.get("fallback_count", 0),
            "gateway_count": rt.get("gateway_count", 0),
            "latest_upstream": rt.get("latest_upstream"),
            "cache_hit_pct": rt.get("cache_hit_pct"),
            "by_model": rt.get("by_model") or [],
        },
        "exploration_health": exploration_health,
        "research_report_count": len(research_reports),
        "research_reports": research_reports,
        "systemd": (
            {
                "unit_name": sd.unit_name,
                "description": sd.description,
                "active_state": sd.active_state,
                "sub_state": sd.sub_state,
                "main_pid": sd.main_pid,
            }
            if sd is not None
            else None
        ),
        "parse_warning": "; ".join(warnings) if warnings else None,
    }


def _parse_task_latest_action(run_dir: str, task_id: str, tail_bytes: int = 65536) -> Optional[Dict[str, Any]]:
    """Inspect tail of the latest `native/<task>/[round-*/]events.jsonl`."""
    files = _find_native_event_files(run_dir, task_id)
    if not files:
        return None
    files.sort(key=lambda p: (_safe_stat(p).st_mtime if _safe_stat(p) else 0.0))
    latest_file = files[-1]
    raw, _ = read_tail_bytes(latest_file, tail_bytes)
    if not raw:
        return None

    lines = raw.decode("utf-8", errors="replace").splitlines()
    last_summary: Optional[Dict[str, Any]] = None
    for line in reversed(lines):
        line = line.strip()
        if not line or not line.startswith("{"):
            continue
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(ev, dict):
            continue

        ev_type = ev.get("type")
        if ev_type == "error":
            last_summary = {
                "kind": "error",
                "text": str(ev.get("message") or "error")[:260],
                "source_file": os.path.relpath(latest_file, run_dir),
            }
            break
        if ev_type == "turn.failed":
            err = ev.get("error") if isinstance(ev.get("error"), dict) else {}
            last_summary = {
                "kind": "error",
                "text": str(err.get("message") or "turn.failed")[:260],
                "source_file": os.path.relpath(latest_file, run_dir),
            }
            break
        if ev_type in ("item.started", "item.completed"):
            item = ev.get("item") if isinstance(ev.get("item"), dict) else {}
            itype = str(item.get("type") or "")
            if itype == "command_execution":
                cmd = str(item.get("command") or "").strip()
                status = item.get("status")
                exit_code = item.get("exit_code")
                suffix = f" [exit {exit_code}]" if exit_code is not None else (f" [{status}]" if status else "")
                last_summary = {
                    "kind": "command",
                    "text": f"{cmd[:200]}{suffix}",
                    "source_file": os.path.relpath(latest_file, run_dir),
                }
                break
            if itype == "mcp_tool_call":
                tool_name = item.get("tool") or item.get("name") or "mcp_tool"
                last_summary = {
                    "kind": "tool",
                    "text": f"MCP: {tool_name} ({item.get('status') or ''})".strip(),
                    "source_file": os.path.relpath(latest_file, run_dir),
                }
                break
            if itype == "agent_message":
                txt = str(item.get("text") or "").strip().replace("\n", " ")
                last_summary = {
                    "kind": "message",
                    "text": txt[:240],
                    "source_file": os.path.relpath(latest_file, run_dir),
                }
                break
            if itype == "reasoning":
                txt = str(item.get("text") or "").strip().replace("\n", " ")
                last_summary = {
                    "kind": "reasoning",
                    "text": txt[:200],
                    "source_file": os.path.relpath(latest_file, run_dir),
                }
                break
        if ev_type == "turn.completed":
            usage = ev.get("usage") if isinstance(ev.get("usage"), dict) else {}
            last_summary = {
                "kind": "turn.completed",
                "text": f"turn completed (in={usage.get('input_tokens')}, out={usage.get('output_tokens')})",
                "source_file": os.path.relpath(latest_file, run_dir),
            }
            break

    return last_summary


def _parse_decisions(run_dir: str, state: Dict[str, Any]) -> List[Dict[str, Any]]:
    raw_decisions = state.get("decisions")
    raw_history = state.get("director_history")
    entries: Dict[str, Dict[str, Any]] = {}

    if isinstance(raw_decisions, dict):
        for key, val in raw_decisions.items():
            if isinstance(val, dict):
                entries[str(key)] = dict(val)
    elif isinstance(raw_decisions, list):
        for idx, val in enumerate(raw_decisions):
            if isinstance(val, dict):
                entries[str(val.get("id") or f"decision-{idx}")] = dict(val)

    # Enrich timestamps from director_history
    if isinstance(raw_history, dict):
        for owner, hval in raw_history.items():
            if not isinstance(hval, dict):
                continue
            out_path = hval.get("output")
            dec_obj: Optional[Dict[str, Any]] = None
            if isinstance(out_path, str) and os.path.isfile(out_path):
                loaded, _ = read_json_safe(out_path)
                if isinstance(loaded, dict):
                    dec_obj = loaded
            target = entries.get(str(owner))
            if target is None and dec_obj is not None:
                target = dict(dec_obj)
                entries[str(owner)] = target
            if target is not None:
                target.setdefault("owner", owner)
                target["started_epoch"] = _finite_float(hval.get("started_epoch"))
                target["director_status"] = hval.get("status")
                target["phase"] = hval.get("phase")

    # Fallback scan `<run>/director/*/DECISION.json`
    dir_root = os.path.join(run_dir, "director")
    if os.path.isdir(dir_root):
        try:
            for entry in os.scandir(dir_root):
                if not entry.is_dir(follow_symlinks=False):
                    continue
                dec_path = os.path.join(entry.path, "DECISION.json")
                if not os.path.isfile(dec_path):
                    continue
                if entry.name not in entries:
                    loaded, _ = read_json_safe(dec_path)
                    if isinstance(loaded, dict):
                        loaded["owner"] = entry.name
                        st = _safe_stat(dec_path)
                        if st is not None:
                            loaded.setdefault("started_epoch", st.st_mtime)
                        entries[entry.name] = loaded
        except OSError:
            pass

    decisions_out: List[Dict[str, Any]] = []
    for owner, dec in entries.items():
        dirs = dec.get("directions") if isinstance(dec.get("directions"), list) else []
        task_ids = dec.get("task_ids") if isinstance(dec.get("task_ids"), list) else []
        tasks_list = dec.get("tasks") if isinstance(dec.get("tasks"), list) else []
        dispatched = task_ids or [t.get("id") for t in tasks_list if isinstance(t, dict) and t.get("id")]
        decisions_out.append(
            {
                "owner": dec.get("owner") or owner,
                "id": dec.get("id"),
                "action": dec.get("action"),
                "based_on_revision": _safe_int(dec.get("based_on_revision")),
                "phase": dec.get("phase"),
                "started_epoch": _finite_float(dec.get("started_epoch")),
                "reason": dec.get("reason"),
                "idle_rationale": dec.get("idle_rationale"),
                "dispatched_tasks": dispatched,
                "directions": [
                    {
                        "id": d.get("id"),
                        "hypothesis": d.get("hypothesis"),
                        "expected_gain": d.get("expected_gain"),
                        "estimated_cost": d.get("estimated_cost"),
                    }
                    for d in dirs
                    if isinstance(d, dict)
                ],
            }
        )

    decisions_out.sort(
        key=lambda d: (
            d.get("started_epoch") or 0.0,
            d.get("based_on_revision") if d.get("based_on_revision") is not None else -1,
            str(d.get("owner") or ""),
        ),
        reverse=True,
    )
    return decisions_out


def parse_run_detail(
    discovered: DiscoveredRun,
    summary: Dict[str, Any],
    cost_tail_bytes: int = 262144,
    native_tail_bytes: int = 65536,
) -> Dict[str, Any]:
    """Parse heavy per-run detail on demand (tasks, series, decisions, HTTP errors, logs)."""
    run_dir = discovered.run_dir
    exp_dir = discovered.exp_dir

    config_data, _ = read_json_safe(os.path.join(run_dir, "CONFIG.json"))
    state_data, _ = read_json_safe(os.path.join(run_dir, "STATE.json"))
    cfg = config_data if isinstance(config_data, dict) else {}
    st = state_data if isinstance(state_data, dict) else {}

    selection = cfg.get("selection") if isinstance(cfg.get("selection"), dict) else {}
    raw_mode = str(selection.get("mode") or "max").strip().lower()
    if raw_mode not in ("min", "max"):
        raw_mode = "max"
    public_info = parse_mid_and_public(run_dir, cfg, raw_mode)
    cand_info = extract_candidates(
        st,
        cfg,
        run_dir,
        resolve_event_epochs=True,
        public_score_map=public_info.get("public_score_map"),
    )
    if cand_info["metric_mode"] != raw_mode:
        public_info = parse_mid_and_public(run_dir, cfg, cand_info["metric_mode"])
    cost_tail = parse_cost_tail(os.path.join(run_dir, "COST.json"), tail_bytes=cost_tail_bytes)
    shared_board = parse_shared_board(run_dir)
    goal_md = parse_goal_md(run_dir)

    # Best score per task from candidates
    best_by_task: Dict[str, Dict[str, Any]] = {}
    for c in cand_info["candidates"]:
        tid = c.get("task_id")
        if not tid or c.get("score") is None:
            continue
        prev = best_by_task.get(tid)
        if prev is None or _is_better_score(c["score"], prev["score"], cand_info["metric_mode"]):
            best_by_task[tid] = c

    raw_tasks = st.get("tasks")
    task_items: List[Tuple[str, Dict[str, Any]]] = []
    if isinstance(raw_tasks, dict):
        task_items = [(str(k), v) for k, v in raw_tasks.items() if isinstance(v, dict)]
    elif isinstance(raw_tasks, list):
        task_items = [(str(v.get("id") or i), v) for i, v in enumerate(raw_tasks) if isinstance(v, dict)]

    tasks_out: List[Dict[str, Any]] = []
    for tid, tobj in task_items:
        tdesc = tobj.get("task") if isinstance(tobj.get("task"), dict) else {}
        tret = tobj.get("return") if isinstance(tobj.get("return"), dict) else {}
        status = str(tobj.get("status") or "unknown").lower()
        latest_action = _parse_task_latest_action(run_dir, tid, tail_bytes=native_tail_bytes)
        best_cand = best_by_task.get(tid)
        tasks_out.append(
            {
                "task_id": tid,
                "status": status,
                "family": tobj.get("family") or tdesc.get("family"),
                "executor_tier": tobj.get("executor_tier") or tdesc.get("executor_tier"),
                "deanchor": bool(tobj.get("deanchor") or tdesc.get("deanchor")),
                "line_id": tdesc.get("line_id"),
                "question": tdesc.get("question"),
                "hypothesis": tdesc.get("hypothesis"),
                "reason_code": tret.get("reason_code") or tobj.get("reason_code"),
                "reason": tret.get("reason") or tobj.get("error"),
                "conclusion": tret.get("conclusion"),
                "native_invocations": _safe_int(tobj.get("native_invocations")),
                "pid": _safe_int(tobj.get("pid")),
                "best_score": best_cand["score"] if best_cand else None,
                "best_candidate_id": best_cand["id"] if best_cand else None,
                "delivery_valid": best_cand["delivery_valid"] if best_cand else None,
                "latest_action": latest_action,
            }
        )

    tasks_out.sort(
        key=lambda t: (_TASK_STATUS_ORDER.get(t["status"], 99), t["task_id"])
    )

    log_sources = {
        "events": os.path.join(run_dir, "events.jsonl"),
        "stderr": os.path.join(exp_dir, "director.stderr.log"),
        "stdout": os.path.join(exp_dir, "director.stdout.log"),
    }
    available_logs = []
    for src, path in log_sources.items():
        st_log = _safe_stat(path)
        available_logs.append(
            {
                "source": src,
                "exists": st_log is not None,
                "bytes": st_log.st_size if st_log is not None else 0,
                "mtime_epoch": st_log.st_mtime if st_log is not None else None,
            }
        )

    task_cfg = cfg.get("task") if isinstance(cfg.get("task"), dict) else {}
    inputs = cfg.get("inputs") if isinstance(cfg.get("inputs"), dict) else {}

    return {
        "run": summary,
        "config_meta": {
            "profile": "competition" if cfg.get("profile") == "competition" else "research",
            "condition": cfg.get("condition"),
            "backend": cfg.get("backend"),
            "paired_release": cfg.get("paired_release"),
            "u_enabled": bool(cfg.get("u_enabled")),
            "p_version": inputs.get("p_version"),
            "m_version": inputs.get("m_version"),
            "task_question": task_cfg.get("question"),
            "task_hypothesis": task_cfg.get("hypothesis"),
            "goal_md": goal_md,
            "max_executors": _safe_int(cfg.get("max_executors")),
            "metric_name": cand_info["metric_name"],
            "metric_mode": cand_info["metric_mode"],
            "submission_filename": public_info["submission_filename"],
            "auto_calibrate_t0": public_info["auto_calibrate_t0"],
            "t0_public_score": public_info["t0_public_score"],
            "mid_deduped_saved": public_info["deduped_saved_count"],
            "chosen_candidate_id": cand_info["chosen_candidate_id"],
        },
        "shared_board": shared_board,
        "exploration_health": parse_exploration_health(run_dir, st, cand_info),
        "research_reports": parse_research_reports(run_dir),
        "routing_summary": cost_tail["routing_summary"],
        "tasks": tasks_out,
        "candidates": cand_info["candidates"],
        "score_series": cand_info["score_series"],
        "public_submissions": public_info["submissions"],
        "decisions": _parse_decisions(run_dir, st),
        "recent_http_errors": cost_tail["recent_http_errors"],
        "available_logs": available_logs,
    }


def read_log_tail(
    discovered: DiscoveredRun,
    source: str,
    tail: int = 120,
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Read last `tail` lines (capped at 500) from allowed log sources."""
    sources = {
        "events": (os.path.join(discovered.run_dir, "events.jsonl"), "run/events.jsonl"),
        "stderr": (os.path.join(discovered.exp_dir, "director.stderr.log"), "director.stderr.log"),
        "stdout": (os.path.join(discovered.exp_dir, "director.stdout.log"), "director.stdout.log"),
    }
    if source not in sources:
        return None, "invalid_log_source"

    path, label = sources[source]
    clamped_tail = max(1, min(int(tail), 500))
    if not os.path.isfile(path):
        return {
            "run_id": discovered.run_id,
            "source": source,
            "path_label": label,
            "total_bytes": 0,
            "lines": [],
        }, None

    # Read from tail in chunks until we have >= clamped_tail + 1 newlines (max 512 KB)
    max_read = 524288
    raw, total_bytes = read_tail_bytes(path, max_read)
    text = raw.decode("utf-8", errors="replace")
    lines = text.splitlines()
    # If we started mid-file and got more than clamped_tail lines, drop potentially partial first line
    if total_bytes > len(raw) and len(lines) > clamped_tail:
        lines = lines[1:]
    lines = lines[-clamped_tail:]
    return {
        "run_id": discovered.run_id,
        "source": source,
        "path_label": label,
        "total_bytes": total_bytes,
        "lines": lines,
    }, None
