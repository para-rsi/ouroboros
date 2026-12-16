"""Unified LLM summary engine: competition summaries + Gen 2 run/overview AI summaries."""

from __future__ import annotations

import contextlib, hashlib, json, math, os, re, subprocess, threading, time, urllib.error, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from board.benchmarks import canonical_comp_slug
from board.config import atomic_write_json_secure, parse_iso_epoch, read_json_dict_tolerant

PROMPT_VERSION, RUN_PROMPT_VERSION = "v1", "v2"
DEFAULT_RUN_SUMMARY_URL, DEFAULT_RUN_SUMMARY_MODEL = "http://172.28.4.3:4000/v1/chat/completions", "qwen4-35b-a3b"
DEFAULT_PHANTHY_API_URL, DEFAULT_PHANTHY_KEY_PATH = "http://127.0.0.1:8789/v1/chat/completions", Path.home() / ".config/phanthy-local-api/api-key"
DEFAULT_FALLBACK_PRIMARY_MODEL, DEFAULT_FALLBACK_SECONDARY_MODEL = "phanthy.com/deepseek-v4", "deepseek-v4.1-flash-1214"
MAX_LLM_TIMEOUT_SECONDS, MAX_EVIDENCE_CHARS, MAX_ACTIVE_OVERVIEW_RUNS, ACTIVE_WORK_LOG_WINDOW_SECONDS = 45.0, 36000, 8, 300.0

_COMP_FIELDS = ("status_tag", "strategy", "blocker", "next_step")
VALID_HEALTH_VALUES = frozenset({"healthy", "stalled", "needs_attention", "error", "finished"})
_FORBIDDEN_REL = frozenset({"host_truth", "lockbox", "sealed", "gen2-tasks", "_host_snapshot", "host", "truth"})
_VOLATILE_KEYS = frozenset({"heartbeat", "updated_at", "elapsed_sec", "remaining_sec", "eval_intake_closes_in_sec", "hours_to_competition_deadline", "recent_events", "budget", "cost_summary", "tool_calls", "last_tool", "subscription_quota", "gpu_lease", "gpu"})
_TERMINAL_PHASES = frozenset({"sealed", "completed", "exited", "expired", "aborted", "failed", "finished"})
_SKIP_DIRS = frozenset({"__pycache__", "node_modules", ".git", ".pi", ".venv", "venv"})
_NOISE_RE = re.compile(r"^(?:\[[^\]]+\]\s*)?(?:\[HEARTBEAT\]|\[DEBUG\]|\[TRACE\])", re.I)
_TELEM_RE = re.compile(r"^(?:\[[^\]]+\]\s*)?\[EGRESS\].*(?:telemetry|silent[_-]?block|heartbeat)", re.I)
_SAFE_CTR_RE, _SAFE_RID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$"), re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,199}$")
_SECRET_RE = re.compile(r"(?i)(--?(?:api[-_]?key|token|secret|password|passwd|auth)\s*[= ]\s*|\b[A-Z0-9_]*(?:API_KEY|TOKEN|SECRET|PASSWORD)\s*=\s*)([^\s'\"`]+)")

COMP_SYSTEM_PROMPT = "你是资深 Kaggle 竞赛策略分析师。只根据给定 JSON 事实提炼中文战情摘要，不得编造数字、模型或分数。严格只输出一个 JSON 对象，含 4 个字符串键：status_tag(<=12字), strategy(<=45字), blocker(<=45字), next_step(<=45字)。"
SINGLE_RUN_SYSTEM_PROMPT = "你是面向老板的 AI 竞赛实验实时战情分析师。只能依据输入 JSON 事实，禁止编造指标或文件。如 active_processes 或 active_work_logs 有活跃进程/日志，不得仅因无新 receipt 或高 CPU 判为空转/卡死。严格输出一个 JSON 对象：headline(<=40字), status_verdict(<=24字), health(healthy|stalled|needs_attention|error|finished), what_it_is_doing(<=120字), recent_progress(字符串数组<=4条), risks_or_blockers(字符串数组<=4条), next_likely_action(<=80字)。"
OVERVIEW_SYSTEM_PROMPT = "你是多路并发实验的总控战情分析师。只依据输入 JSON 中运行中实验的实时证据，严格输出一个 JSON 对象：digest(<=180字中文总览), runs(数组，元素含 run_id, one_liner(<=60字), health(healthy|stalled|needs_attention|error|finished))。"


_rnum = lambda val, digits=5: round(float(val), digits) if (isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))) else None
validate_run_id = lambda run_id: s if (_SAFE_RID_RE.match(s := (run_id or "").strip()) and ".." not in s) else None
_short_label = lambda engine, model: f"{engine}/{m}" if engine and (m := (model or "").split("/")[-1].strip()) else (m or engine or "")
_validate_comp = lambda obj: out if (isinstance(obj, dict) and all((out := {k: str(obj.get(k) or "").strip()[:80] for k in _COMP_FIELDS}).values())) else None


def normalize_chat_endpoint(raw_url: str) -> str:
    u = (raw_url or "").strip().rstrip("/") or DEFAULT_RUN_SUMMARY_URL
    return u if u.endswith("/chat/completions") else (f"{u}/chat/completions" if u.endswith("/v1") else f"{u}/v1/chat/completions")


def read_key_from_env_file(env_path: Path, var_name: str) -> Optional[str]:
    if env_path and env_path.is_file():
        with contextlib.suppress(OSError):
            for raw in env_path.read_text(encoding="utf-8", errors="replace").splitlines():
                if (line := raw.strip()) and not line.startswith("#") and "=" in line:
                    k, v = line.split("=", 1)
                    if k.removeprefix("export ").strip() == var_name:
                        return v.strip().strip("\"'") or None
    return None


def parse_llm_json_object(text: str) -> Optional[Dict[str, Any]]:
    s = re.sub(r"<think>.*?</think>", "", str(text or ""), flags=re.S | re.I).strip()
    cleaned = m.group(1).strip() if (m := re.search(r"```(?:json)?\s*(.*?)```", s, flags=re.S | re.I)) else s
    for sn in (cleaned, cleaned[cleaned.find("{") : cleaned.rfind("}") + 1] if "{" in cleaned else ""):
        if sn:
            with contextlib.suppress(ValueError):
                if isinstance(obj := json.loads(sn), dict):
                    return obj
    return None


def default_chat_transport(endpoint: str, api_key: str, model: str, system_prompt: str, user_prompt: str, *, timeout: float = 45.0, max_tokens: Optional[int] = None, reasoning_effort: Optional[str] = None) -> Tuple[Optional[str], Optional[str]]:
    from board.quota import normalize_reasoning_effort

    qwen = "qwen" in model.lower()
    payload = {
        "model": model, "temperature": 0.1, "max_tokens": max_tokens or (2048 if qwen else 8192),
        "messages": [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}],
    }
    if qwen:
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    if reasoning_effort:
        payload["reasoning_effort"] = normalize_reasoning_effort(model, reasoning_effort)
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(normalize_chat_endpoint(endpoint), data=body, method="POST", headers={"Content-Type": "application/json", "Accept": "application/json", "Authorization": f"Bearer {api_key}"})
    try:
        with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req, timeout=min(max(3.0, timeout), MAX_LLM_TIMEOUT_SECONDS)) as resp:
            doc = json.loads(resp.read().decode("utf-8", errors="replace"))
        ch = doc.get("choices") if isinstance(doc, dict) else None
        content = (ch[0].get("message") or {}).get("content") if (isinstance(ch, list) and ch and isinstance(ch[0], dict) and isinstance(ch[0].get("message"), dict)) else None
        return (str(content), None) if isinstance(content, str) and content.strip() else (None, "empty_content")
    except TimeoutError:
        return None, "timeout"
    except urllib.error.URLError as exc:
        return None, ("timeout" if isinstance(exc.reason, TimeoutError) or "timed out" in str(exc).lower() else "upstream_error")
    except (OSError, ValueError):
        return None, "upstream_error"


def _phanthy_creds(api_url: Optional[str] = None, key_path: Optional[Path] = None) -> Optional[Tuple[str, str]]:
    kp, key = (key_path or DEFAULT_PHANTHY_KEY_PATH), ""
    with contextlib.suppress(OSError):
        if kp.is_file():
            key = kp.read_text(encoding="utf-8", errors="replace").strip()
    return (normalize_chat_endpoint(api_url or DEFAULT_PHANTHY_API_URL), key) if key else None


def build_competition_evidence(slug: str, standing: Dict[str, Any], comp_runs: List[Dict[str, Any]], run_dir_map: Dict[str, Any], portfolio_note: Optional[Dict[str, Any]], memory_dir: Optional[Path]) -> Tuple[Dict[str, Any], str, Dict[str, Any]]:
    _ = run_dir_map
    ordered = sorted(comp_runs, key=lambda r: float(r.get("last_activity_epoch") or r.get("started_epoch") or 0.0), reverse=True)
    tree_tail = ""
    if memory_dir and (tp := memory_dir / slug / "TREE.md").is_file():
        with contextlib.suppress(OSError):
            tree_tail = tp.read_text(encoding="utf-8", errors="replace")[-1200:]
    pack = {"competition": slug, "direction": standing.get("direction") or standing.get("metric_mode"), "my_best_public": _rnum(standing.get("my_best_public")), "my_best_local": _rnum(standing.get("my_best_local")), "medal": standing.get("medal"), "gold_threshold": _rnum(standing.get("gold_threshold")), "silver_threshold": _rnum(standing.get("silver_threshold")), "active_count": int(standing.get("active_count") or 0), "recent_runs": [{"run_id": r.get("run_id"), "status": r.get("effective_status"), "best_local": _rnum(r.get("best_local_score")), "best_public": _rnum(r.get("best_public_score")), "tasks": r.get("total_tasks")} for r in ordered[:6]], "note": (portfolio_note or {}).get("note") if isinstance(portfolio_note, dict) else None, "tree_tail": tree_tail}
    return pack, hashlib.sha256(json.dumps(pack, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()[:20], {"runs_count": len(comp_runs), "has_tree": bool(tree_tail), "active_count": pack["active_count"]}


class SummaryStore:
    def __init__(self, portfolio_dir: Optional[Path] = None, memory_dir: Optional[Path] = None, cache_path: Optional[Path] = None, proxy_url: Optional[str] = "http://127.0.0.1:17891", agy_bin: str = "/home/zengzhitao/.local/bin/agy", phanthy_api_url: Optional[str] = None, phanthy_api_key_path: Optional[Path] = None, primary_model: str = "phanthy.com/deepseek-v4", fallback_model: str = "deepseek-v4.1-flash-1214", enable_auto: bool = True, max_workers: int = 2, primary_fn: Optional[Callable[[Dict[str, Any]], Optional[Dict[str, Any]]]] = None, fallback_fn: Optional[Callable[[Dict[str, Any]], Optional[Dict[str, Any]]]] = None, clock: Callable[[], float] = time.time) -> None:
        _ = (proxy_url, agy_bin)
        self._portfolio_dir, self._cache_path = portfolio_dir, cache_path
        self._memory_dir = memory_dir or (portfolio_dir / "competition-memory" if portfolio_dir else None)
        self._phanthy_url, self._phanthy_key = phanthy_api_url, phanthy_api_key_path
        self._primary_model, self._fallback_model, self._enable_auto = primary_model, fallback_model, enable_auto
        self._clock, self._lock = clock, threading.RLock()
        self._pool = ThreadPoolExecutor(max_workers=max(1, max_workers), thread_name_prefix="rsi-board-sum")
        self._primary_fn = primary_fn or (lambda p: self._call_phanthy(p, self._primary_model))
        self._fallback_fn = fallback_fn or (lambda p: self._call_phanthy(p, self._fallback_model) if (self._fallback_model and self._fallback_model != self._primary_model) else None)
        self._cache, self._in_flight, self._last_attempt, self._last_error = {}, set(), {}, {}
        if isinstance(doc := read_json_dict_tolerant(cache_path) if cache_path else None, dict):
            self._cache = {slug: dict(rec) for raw_s, rec in (doc.get("summaries") or {}).items() if isinstance(rec, dict) and _validate_comp(rec) and (slug := canonical_comp_slug(str(rec.get("competition") or raw_s)))}

    def _call_phanthy(self, pack: Dict[str, Any], model: str) -> Optional[Dict[str, Any]]:
        if not (creds := _phanthy_creds(self._phanthy_url, self._phanthy_key)):
            return None
        t0 = time.monotonic()
        raw, _ = default_chat_transport(creds[0], creds[1], model, COMP_SYSTEM_PROMPT, json.dumps(pack, ensure_ascii=False, separators=(",", ":")), max_tokens=400)
        fields = _validate_comp(parse_llm_json_object(raw or "")) if raw else None
        return {**fields, "engine": "phanthy", "model": model, "model_label": _short_label("phanthy", model), "latency_s": round(time.monotonic() - t0, 2)} if fields else None

    def _enqueue_locked(self, slug: str, pack: Dict[str, Any], esig: str, emeta: Dict[str, Any], now: float, cooldown: float) -> None:
        if slug in self._in_flight or (self._last_attempt.get(slug, 0.0) > 0 and now - self._last_attempt[slug] < cooldown):
            return
        self._in_flight.add(slug)
        self._last_attempt[slug] = now

        def _worker() -> None:
            res, err = None, ""
            try:
                res = self._primary_fn(pack) or self._fallback_fn(pack)
                err = "" if res is not None else "summary_backend_unavailable"
            except Exception as exc:
                err = type(exc).__name__
            with self._lock:
                self._in_flight.discard(slug)
                if res is not None and _validate_comp(res):
                    self._cache[slug] = {"competition": slug, **{k: res[k] for k in _COMP_FIELDS}, "engine": res.get("engine") or "phanthy", "model": res.get("model") or self._primary_model, "model_label": res.get("model_label") or _short_label(str(res.get("engine") or ""), str(res.get("model") or "")), "latency_s": res.get("latency_s"), "updated_at": self._clock(), "evidence_sig": esig, "prompt_version": PROMPT_VERSION, "evidence_meta": emeta}
                    self._last_error.pop(slug, None)
                    if self._cache_path:
                        with contextlib.suppress(OSError):
                            atomic_write_json_secure(self._cache_path, {"prompt_version": PROMPT_VERSION, "saved_at": self._clock(), "summaries": self._cache}, mode=0o644)
                elif err:
                    self._last_error[slug] = err

        self._pool.submit(_worker)

    @staticmethod
    def _pub(slug: str, c: Optional[Dict[str, Any]], esig: Optional[str], gen: bool, err: Optional[str]) -> Dict[str, Any]:
        if c:
            stale = bool(esig and (c.get("evidence_sig") != esig or c.get("prompt_version") != PROMPT_VERSION))
            return {"competition": slug, "ready": True, "generating": gen, "stale": stale, **{k: c[k] for k in _COMP_FIELDS}, "engine": c.get("engine"), "model": c.get("model"), "model_label": c.get("model_label") or _short_label(str(c.get("engine") or ""), str(c.get("model") or "")), "latency_s": c.get("latency_s"), "updated_at": c.get("updated_at"), "evidence_meta": c.get("evidence_meta") or {}, "last_error": err}
        return {"competition": slug, "ready": False, "generating": gen, "stale": False, **{k: None for k in _COMP_FIELDS}, "engine": None, "model": None, "model_label": None, "latency_s": None, "updated_at": None, "evidence_meta": {}, "last_error": err}

    def get_snapshot(self, standings: List[Dict[str, Any]], all_runs: List[Dict[str, Any]], run_dir_map: Dict[str, Any]) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Any]]:
        now, sig_by_slug = self._clock(), {}
        if self._enable_auto:
            by_c: Dict[str, List[Dict[str, Any]]] = {}
            for r in all_runs:
                if c := canonical_comp_slug(str(r.get("competition") or "")):
                    by_c.setdefault(c, []).append(r)
            with self._lock:
                for s in standings:
                    if (slug := s.get("competition")) and (s.get("group") == "board" or (s.get("active_count") or 0) > 0 or slug in self._cache):
                        pack, esig, emeta = build_competition_evidence(slug, s, by_c.get(slug, []), run_dir_map, None, self._memory_dir)
                        sig_by_slug[slug] = esig
                        c = self._cache.get(slug)
                        if c is None or c.get("evidence_sig") != esig or c.get("prompt_version") != PROMPT_VERSION:
                            self._enqueue_locked(slug, pack, esig, emeta, now, cooldown=180.0)
        with self._lock:
            out, latest_at, ready_b, total_b = {}, 0.0, 0, 0
            for s in standings:
                slug = s["competition"]
                c, gen, err = self._cache.get(slug), slug in self._in_flight, self._last_error.get(slug)
                if s.get("group") == "board":
                    total_b, ready_b = total_b + 1, ready_b + int(c is not None)
                if c or gen or s.get("group") == "board":
                    out[slug] = self._pub(slug, c, sig_by_slug.get(slug), gen, err)
                    if c and _rnum(c.get("updated_at")) is not None:
                        latest_at = max(latest_at, float(c["updated_at"]))
            return out, {"enabled": self._enable_auto, "primary_model": self._primary_model, "fallback_model": self._fallback_model, "ready_count": len(self._cache), "board_ready_count": ready_b, "board_total_count": total_b, "in_flight_count": len(self._in_flight), "in_flight_slugs": sorted(self._in_flight), "updated_at": latest_at or None}

    def request_summary(self, raw_slug: str, standings: List[Dict[str, Any]], all_runs: List[Dict[str, Any]], run_dir_map: Dict[str, Any], force: bool = False) -> Optional[Dict[str, Any]]:
        slug = canonical_comp_slug(raw_slug)
        if not (st := next((s for s in standings if isinstance(s, dict) and s.get("competition") == slug), None) if slug else None):
            return None
        pack, esig, emeta = build_competition_evidence(slug, st, [r for r in all_runs if canonical_comp_slug(str(r.get("competition") or "")) == slug], run_dir_map, None, self._memory_dir)
        with self._lock:
            c = self._cache.get(slug)
            if force or c is None or c.get("evidence_sig") != esig or c.get("prompt_version") != PROMPT_VERSION:
                self._enqueue_locked(slug, pack, esig, emeta, self._clock(), cooldown=10.0 if force else 60.0)
            return self._pub(slug, self._cache.get(slug), esig, slug in self._in_flight, self._last_error.get(slug))


def _safe_within(run_dir: Path, rel: str, *, want_dir: bool = False) -> Optional[Path]:
    with contextlib.suppress(OSError):
        root, cand = run_dir.resolve(), run_dir / rel
        if not cand.is_symlink() and (res := cand.resolve()).is_relative_to(root) and not any(p.lower() in _FORBIDDEN_REL for p in res.relative_to(root).parts):
            return res if (res.is_dir() if want_dir else res.is_file()) else None
    return None


def _read_bounded_text(path: Optional[Path], max_chars: int = 8000) -> str:
    if path is not None:
        with contextlib.suppress(OSError), path.open("rb") as fh:
            if (size := path.stat().st_size) > max_chars * 4:
                fh.seek(size - max_chars * 4)
            text = fh.read(max_chars * 4).decode("utf-8", errors="replace")
            return text[-max_chars:] if len(text) > max_chars else text
    return ""


def _active_container_procs(cname: str, *, runner: Optional[Callable[..., Any]] = None) -> List[Dict[str, Any]]:
    if not _SAFE_CTR_RE.match(cn := (cname or "").strip()):
        return []
    try:
        res = (runner or subprocess.run)(["docker", "exec", cn, "ps", "-eo", "pid,pcpu,pmem,etime,args", "--no-headers"], capture_output=True, text=True, timeout=2.0, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return []
    if res.returncode != 0:
        return []
    return [{"pid": ps[0], "cpu": ps[1], "mem": ps[2], "etime": ps[3], "cmd": cmd} for ln in (res.stdout or "").splitlines() if len(ps := ln.strip().split(None, 4)) >= 5 and not any(k in (cmd := _SECRET_RE.sub(r"\1<REDACTED>", ps[4])[:180]) for k in ("ps -eo", "sleep ", "tail -f"))][:8]


def _collect_active_work_logs(run_dir: Path, *, now: float) -> List[Dict[str, Any]]:
    if (wdir := _safe_within(run_dir, "work", want_dir=True)) is None:
        return []
    found: List[Tuple[float, Path]] = []
    for root, dirs, files in os.walk(wdir):
        dirs[:] = [d for d in dirs if d not in _SKIP_DIRS and not d.startswith(".")]
        for fn in (f for f in files if f.endswith((".log", ".out", ".txt"))):
            with contextlib.suppress(OSError):
                if (now - (st := (p := Path(root) / fn).stat()).st_mtime) <= ACTIVE_WORK_LOG_WINDOW_SECONDS and st.st_size > 0:
                    found.append((st.st_mtime, p))
    return [{"file": str(p.relative_to(wdir)), "age_s": round(max(0.0, now - mt), 1), "tail": _read_bounded_text(p, 1200)} for mt, p in sorted(found, reverse=True)[:4]]


def filter_active_open_helps(raw_help: Any, *, now: Optional[float] = None) -> List[Dict[str, Any]]:
    if not isinstance(raw_help, list) or not raw_help:
        return []
    now_ts, out = (time.time() if now is None else float(now)), []
    for h in raw_help:
        if not isinstance(h, dict) or str(h.get("phase") or "").strip().lower() != "open":
            continue
        if (raw_exp := h.get("expires")) is not None:
            exp = float(raw_exp) if isinstance(raw_exp, (int, float)) and not isinstance(raw_exp, bool) else parse_iso_epoch(raw_exp)
            if exp is not None and exp <= now_ts:
                continue
        if item := {k: h.get(k) for k in ("id", "phase", "blocking", "question", "topic", "expires") if h.get(k) is not None}:
            out.append(item)
            if len(out) >= 5:
                break
    return out


def compute_run_evidence_signature(run_dir: Path, *, now: Optional[float] = None) -> str:
    parts: List[Any] = []
    for srel in ("BOARD_SUMMARY.json", "LIVE_STATUS.json"):
        if isinstance(doc := (read_json_dict_tolerant(p) if (p := _safe_within(run_dir, srel)) else None), dict):
            parts.append((srel, {("open_help" if k == "help" else k): (filter_active_open_helps(v, now=now) if k == "help" else ({nk: nv for nk, nv in v.items() if nk != "age_sec"} if (k == "notes" and isinstance(v, dict)) else v)) for k, v in doc.items() if k not in _VOLATILE_KEYS}))
    for rel in ("COST_SUMMARY.json", "RUN_MANIFEST.json", "STATE.json", "work/NOTES.md", "trajectory/NOTES.md", "work/FALSIFIED.md", "LIVE_PROGRESS.log", "dev_bridge_audit.jsonl", "run/live/BOARD.md"):
        if fp := _safe_within(run_dir, rel):
            with contextlib.suppress(OSError):
                s = fp.stat()
                parts.append((rel, s.st_size, s.st_mtime_ns))
    if rdir := _safe_within(run_dir, "eval_receipts", want_dir=True):
        with contextlib.suppress(OSError):
            rec_items = [(rp.stat().st_mtime_ns, ch.name, rp.stat().st_size) for ch in rdir.iterdir() if ch.name.endswith(".json") and (rp := _safe_within(run_dir, f"eval_receipts/{ch.name}"))]
            parts.extend((f"eval_receipts/{nm}", sz, mt) for mt, nm, sz in sorted(rec_items, reverse=True)[:10])
    if qdir := _safe_within(run_dir, "work/queue", want_dir=True):
        with contextlib.suppress(OSError):
            if qnames := sorted(c.name for c in qdir.iterdir() if not c.name.startswith("."))[:50]:
                parts.append(("work/queue", qnames))
    return hashlib.sha256(json.dumps(parts, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()[:24]


def build_run_evidence_digest(run_dir: Path, *, run_id: str, run_meta: Optional[Dict[str, Any]] = None, max_chars: int = MAX_EVIDENCE_CHARS, now: Optional[float] = None, proc_runner: Optional[Callable[..., Any]] = None) -> Dict[str, Any]:
    now_f = float(now if now is not None else time.time())
    st = read_json_dict_tolerant(p) if (p := _safe_within(run_dir, "LIVE_STATUS.json")) else {}
    summary = read_json_dict_tolerant(p) if (p := _safe_within(run_dir, "BOARD_SUMMARY.json")) else {}
    log_lines = [ln for ln in _read_bounded_text(_safe_within(run_dir, "LIVE_PROGRESS.log"), 6000).splitlines() if ln.strip() and not _NOISE_RE.match(ln) and not _TELEM_RE.match(ln)][-80:]
    rdir = _safe_within(run_dir, "eval_receipts", want_dir=True)
    rfiles = sorted(rdir.glob("*.json"), key=lambda x: x.stat().st_mtime if x.exists() else 0)[-10:] if rdir else []
    receipts = [{k: doc.get(k) for k in ("receipt_id", "status", "dev_score", "metric_value", "created_at", "error") if doc.get(k) is not None} for fp in rfiles if isinstance(doc := read_json_dict_tolerant(fp), dict)]
    is_live = str((run_meta or {}).get("phase") or (st or {}).get("phase") or (summary or {}).get("phase") or "").lower() not in _TERMINAL_PHASES
    cname = str((run_meta or {}).get("container_name") or (st or {}).get("container_name") or "")
    ev = {"run_id": run_id, "meta": {k: (run_meta or {}).get(k) for k in ("competition", "line", "phase", "effective_status", "remaining_sec", "dev_champion", "cost_summary") if (run_meta or {}).get(k) is not None}, "status": {k: v for k, v in (st or {}).items() if k not in _VOLATILE_KEYS} if isinstance(st, dict) else {}, "board_summary": {k: v for k, v in (summary or {}).items() if k not in _VOLATILE_KEYS} if isinstance(summary, dict) else {}, "open_help": filter_active_open_helps((st or {}).get("help") or (summary or {}).get("help"), now=now_f), "notes_tail": _read_bounded_text(_safe_within(run_dir, "work/NOTES.md") or _safe_within(run_dir, "trajectory/NOTES.md"), 4000), "falsified_tail": _read_bounded_text(_safe_within(run_dir, "work/FALSIFIED.md"), 2000), "progress_log_tail": "\n".join(log_lines), "recent_receipts": receipts, "active_processes": _active_container_procs(cname, runner=proc_runner) if (is_live and cname) else [], "active_work_logs": _collect_active_work_logs(run_dir, now=now_f) if is_live else []}
    if len(json.dumps(ev, ensure_ascii=False, default=str)) > max_chars:
        ev["notes_tail"], ev["progress_log_tail"], ev["active_work_logs"] = ev["notes_tail"][-1200:], ev["progress_log_tail"][-1500:], ev["active_work_logs"][:2]
    return ev


def validate_run_summary_payload(obj: Any) -> Optional[Dict[str, Any]]:
    if not isinstance(obj, dict):
        return None
    hl, sv, health = str(obj.get("headline") or "").strip()[:80], str(obj.get("status_verdict") or "").strip()[:48], str(obj.get("health") or "").strip().lower()
    doing, nxt = str(obj.get("what_it_is_doing") or "").strip()[:240], str(obj.get("next_likely_action") or "").strip()[:160]
    if not (hl and sv and doing and health in VALID_HEALTH_VALUES):
        return None
    cl = lambda v: [str(x).strip()[:200] for x in v if str(x).strip()][:4] if isinstance(v, list) else []
    return {"headline": hl, "status_verdict": sv, "health": health, "what_it_is_doing": doing, "recent_progress": cl(obj.get("recent_progress")), "risks_or_blockers": cl(obj.get("risks_or_blockers")), "next_likely_action": nxt}


def validate_overview_digest_payload(obj: Any, active_runs_meta: Sequence[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not isinstance(obj, dict) or not (digest := str(obj.get("digest") or "").strip()[:400]) or not isinstance(obj.get("runs"), list):
        return None
    known = {str(m.get("run_id") or "") for m in active_runs_meta if m.get("run_id")}
    return {"digest": digest, "runs": [{"run_id": rid, "one_liner": one, "health": h} for e in obj["runs"] if isinstance(e, dict) and (rid := str(e.get("run_id") or "").strip()) and (one := str(e.get("one_liner") or "").strip()[:120]) and (h := str(e.get("health") or "").strip().lower()) in VALID_HEALTH_VALUES and (not known or rid in known)]}


class RunSummaryStore:
    def __init__(self, cache_path: Optional[Path] = None, *, primary_url: Optional[str] = None, primary_model: Optional[str] = None, primary_env_path: Optional[Path] = None, phanthy_api_url: Optional[str] = None, phanthy_api_key_path: Optional[Path] = None, fallback_primary_model: str = DEFAULT_FALLBACK_PRIMARY_MODEL, fallback_secondary_model: str = DEFAULT_FALLBACK_SECONDARY_MODEL, timeout_seconds: float = 45.0, transport: Optional[Callable[..., Tuple[Optional[str], Optional[str]]]] = None, clock: Callable[[], float] = time.time) -> None:
        self._cache_path, self._primary_url, self._primary_model = cache_path, primary_url or DEFAULT_RUN_SUMMARY_URL, primary_model or DEFAULT_RUN_SUMMARY_MODEL
        self._primary_env = primary_env_path or Path("/mnt/disk1/zengzhitao/rsi-lab/rsi-system-agent/.env")
        self._phanthy_url, self._phanthy_key = phanthy_api_url or DEFAULT_PHANTHY_API_URL, phanthy_api_key_path or DEFAULT_PHANTHY_KEY_PATH
        self._fb1, self._fb2, self._timeout = fallback_primary_model, fallback_secondary_model, min(max(3.0, float(timeout_seconds)), MAX_LLM_TIMEOUT_SECONDS)
        self._transport, self._clock, self._lock = transport or default_chat_transport, clock, threading.RLock()
        doc = read_json_dict_tolerant(cache_path) if cache_path else None
        self._runs_cache = {str(k): dict(v) for k, v in (doc.get("runs") or {}).items() if isinstance(v, dict)} if (isinstance(doc, dict) and isinstance(doc.get("runs"), dict)) else {}
        self._overview_cache = dict(doc["overview"]) if (isinstance(doc, dict) and isinstance(doc.get("overview"), dict)) else None

    def _save_locked(self) -> None:
        if self._cache_path:
            with contextlib.suppress(OSError):
                atomic_write_json_secure(self._cache_path, {"prompt_version": RUN_PROMPT_VERSION, "runs": self._runs_cache, "overview": self._overview_cache}, mode=0o644)

    def _invoke(self, sys_p: str, usr_p: str, val_fn: Callable[[Any], Optional[Dict[str, Any]]]) -> Tuple[Optional[Dict[str, Any]], Optional[str], Optional[str], float, Optional[str]]:
        routes = ([("primary", normalize_chat_endpoint(self._primary_url), pkey, self._primary_model)] if (pkey := read_key_from_env_file(self._primary_env, "OPENAI_API_KEY") or read_key_from_env_file(self._primary_env, "QWEN_API_KEY")) else []) + ([("phanthy", fc[0], fc[1], m) for m in dict.fromkeys(m for m in (self._fb1, self._fb2) if m)] if (fc := _phanthy_creds(self._phanthy_url, self._phanthy_key)) else [])
        last_err = "no_routes"
        for eng, ep, key, model in routes:
            t0 = time.monotonic()
            raw, err = self._transport(ep, key, model, sys_p, usr_p, timeout=self._timeout)
            if raw and (val := val_fn(parse_llm_json_object(raw))):
                return val, model, eng, round(time.monotonic() - t0, 2), None
            last_err = err or "invalid_json"
        return None, None, None, 0.0, last_err

    @staticmethod
    def _run_resp(rid: str, ent: Dict[str, Any], csig: str, *, cached: bool, stale: bool, with_ok: bool = True) -> Dict[str, Any]:
        d = {"run_id": rid, "cached": cached, "stale": stale, "current_signature": csig, "model_used": ent.get("model_used"), "engine": ent.get("engine"), "latency_s": ent.get("latency_s"), "generated_at": ent.get("generated_at"), "summary": ent.get("summary")}
        return {"ok": True, **d} if with_ok else d

    def get_cached_run_summary(self, run_id: str, run_dir: Path) -> Dict[str, Any]:
        csig = compute_run_evidence_signature(run_dir, now=self._clock())
        with self._lock:
            ent = dict(self._runs_cache[run_id]) if isinstance(self._runs_cache.get(run_id), dict) else None
        return self._run_resp(run_id, ent, csig, cached=True, stale=(str(ent.get("signature") or "") != csig or ent.get("prompt_version") != RUN_PROMPT_VERSION), with_ok=False) if ent else {"run_id": run_id, "cached": False, "stale": False, "current_signature": csig, "model_used": None, "engine": None, "latency_s": None, "generated_at": None, "summary": None}

    def generate_run_summary(self, run_id: str, run_dir: Path, *, run_meta: Optional[Dict[str, Any]] = None, refresh: bool = False) -> Tuple[Optional[Dict[str, Any]], Optional[str], int]:
        now = round(self._clock(), 3)
        csig = compute_run_evidence_signature(run_dir, now=now)
        if not refresh:
            with self._lock:
                if isinstance(ent := self._runs_cache.get(run_id), dict) and ent.get("signature") == csig and ent.get("prompt_version") == RUN_PROMPT_VERSION and isinstance(ent.get("summary"), dict):
                    return self._run_resp(run_id, ent, csig, cached=True, stale=False), None, 200
        ev = build_run_evidence_digest(run_dir, run_id=run_id, run_meta=run_meta, now=now)
        val, model, eng, lat, err = self._invoke(SINGLE_RUN_SYSTEM_PROMPT, "以下是该实验的只读实时状态与轨迹证据，请严格输出 JSON 总结：\n\n" + json.dumps(ev, ensure_ascii=False, separators=(",", ":")), validate_run_summary_payload)
        if val is None or not model:
            return (None, "ai_summary_timeout", 504) if err == "timeout" else (None, "ai_summary_upstream_failed", 502)
        rec = {"run_id": run_id, "signature": csig, "prompt_version": RUN_PROMPT_VERSION, "model_used": model, "engine": eng, "latency_s": lat, "generated_at": round(self._clock(), 3), "summary": val}
        with self._lock:
            self._runs_cache[run_id] = rec
            self._save_locked()
        return self._run_resp(run_id, rec, csig, cached=False, stale=False), None, 200

    def generate_overview_running_summary(self, active_runs: Sequence[Tuple[Dict[str, Any], Path]], *, refresh: bool = False) -> Tuple[Optional[Dict[str, Any]], Optional[str], int]:
        now, bounded = round(self._clock(), 3), list(active_runs)[:MAX_ACTIVE_OVERVIEW_RUNS]
        if not bounded:
            return ({"ok": True, "cached": False, "generated_at": now, "model_used": None, "engine": None, "latency_s": 0.0, "active_count": 0, "digest": "当前没有正在运行的 Gen 2 实验。", "runs": []}, None, 200)
        per_bud = max(900, min(1400, (MAX_EVIDENCE_CHARS - 400) // len(bounded)))
        sig_parts = [(str(m.get("run_id") or d.name), compute_run_evidence_signature(d, now=now)) for m, d in bounded]
        entries = [build_run_evidence_digest(d, run_id=str(m.get("run_id") or d.name), run_meta=m, max_chars=per_bud, now=now) for m, d in bounded]
        csig = hashlib.sha256(json.dumps(sig_parts, ensure_ascii=False, separators=(",", ":")).encode("utf-8")).hexdigest()[:24]
        ov_resp = lambda r, c: {"ok": True, "cached": c, "generated_at": r.get("generated_at"), "model_used": r.get("model_used"), "engine": r.get("engine"), "latency_s": r.get("latency_s"), "active_count": len(bounded), "digest": r.get("digest"), "runs": r.get("runs")}
        if not refresh:
            with self._lock:
                if isinstance(ov := self._overview_cache, dict) and ov.get("signature") == csig and ov.get("prompt_version") == RUN_PROMPT_VERSION:
                    return ov_resp(ov, True), None, 200
        val, model, eng, lat, err = self._invoke(OVERVIEW_SYSTEM_PROMPT, f"当前共有 {len(bounded)} 路运行中的 Gen 2 实验，请汇总输出严格 JSON 全局简报：\n\n" + json.dumps({"active_runs": entries}, ensure_ascii=False, separators=(",", ":")), lambda obj: validate_overview_digest_payload(obj, [m for m, _ in bounded]))
        if val is None or not model:
            return (None, "ai_summary_timeout", 504) if err == "timeout" else (None, "ai_summary_upstream_failed", 502)
        rec = {"signature": csig, "prompt_version": RUN_PROMPT_VERSION, "generated_at": round(self._clock(), 3), "model_used": model, "engine": eng, "latency_s": lat, "digest": val["digest"], "runs": val["runs"]}
        with self._lock:
            self._overview_cache = rec
            self._save_locked()
        return ov_resp(rec, False), None, 200
