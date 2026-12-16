"""Shared request, redaction, and operator resolution protocol for Host help ledgers."""
from contextlib import contextmanager
import datetime as dt, fcntl, hmac, json, os, re, secrets, stat, tempfile, time, uuid
from pathlib import Path
HELP_REQUESTS_REL, HELP_REQUESTS_LOCK_REL = "control/HELP_REQUESTS.jsonl", "control/HELP_REQUESTS.lock"
ALLOWED_HELP_STATUSES = frozenset({"open", "resolved", "resumed", "dismissed"})
OWNER_BOSS_APPROVAL, OWNER_HOST_DATA_OR_ENV, OWNER_HOST_EVAL_OR_TOOLING, OWNER_OPERATOR_TRIAGE = "boss_approval", "host_data_or_env", "host_eval_or_tooling", "operator_triage"
BOSS_APPROVAL_POLICY_NOTE = "Sensitive action (network whitelist / external access / account / policy): requires explicit boss approval; never auto-allow."
_BOSS_RE = re.compile(r"(?:\b(?:http\s*)?403\b|403\s*forbidden|proxy\s+(?:connect|403|blocked|auth|tunnel|denied|whitelist)|代理\s*(?:connect|403|拒绝|拦截|白名单)|whitelist|白名单|firewall|防火墙|外网|联网权限|internet\s*access|egress|url\s*blocked|主号|main\s*account|primary\s*account|kaggle\s*account|换号|credential|凭据|api[\s_-]?key|access[\s_-]?token|quota\s*override|老板批准|boss\s*approval|人工审批|policy\s*override)", re.I)
_DATA_RE = re.compile(r"(?:未挂载|缺失|缺.*输入|缺.*数据|缺.*环境|缺.*权重|备料|\bmissing\b|\babsent\b|not\s+mounted|\bmount(?:s|ed)?\b|\bvenv\b|\binterpreter\b|\bcheckpoint\b|\bweights?\b)", re.I)
_EVAL_RE = re.compile(r"(?:\bscorer\b|评分接口|评分权限|评估窗口|contract\s*mismatch|\btimeout\b|save-candidate|host_qualified|\bvalidator\b|formal\s+.*receipt)", re.I)
_CREDENTIAL_PATTERNS = ((re.compile(r'("key"\s*:\s*)"(?:[^"\\]|\\.)*"'), r'\1"[REDACTED]"'), (re.compile(r'(?i)\b((?:set-)?cookie["\']?\s*[:=]\s*)(?:"[^"]*"|\'[^\']*\'|[^\s;,\r\n"\']+)'), r"\1[REDACTED]"), (re.compile(r'(?i)\b((?:proxy-)?authorization["\']?\s*[:=]\s*(?:(?:bearer|basic|token|digest)\s+)?)(?:"[^"]*"|\'[^\']*\'|[^\s,;\]}"\']+)'), r"\1[REDACTED]"), (re.compile(r"(?i)\b((?:bearer|basic)\s+)[A-Za-z0-9._~+/=-]{8,}"), r"\1[REDACTED]"), (re.compile(r"([a-z][a-z0-9+.-]*://)([^/\s:@]+):([^/\s@]+)@", re.I), r"\1[REDACTED]:[REDACTED]@"), (re.compile(r"([a-z][a-z0-9+.-]*://)([^/\s@]{8,})@", re.I), r"\1[REDACTED]@"), (re.compile(r"(?i)([?&])((?:signature|sig|token|access_token|id_token|auth_token|api_key|apikey|key|secret|password|passwd|jwt)=)([^&#\s\"'<>]+)"), r"\1\2[REDACTED]"), (re.compile(r"\b(?:sk|pk)-[A-Za-z0-9_-]{12,}\b|\b(?:ghp|gho|ghu|ghs|ghr|github_pat)_[A-Za-z0-9_]{12,}\b|\bhf_[A-Za-z0-9]{12,}\b|\bKGAT_[A-Za-z0-9_-]{8,}\b|\bAIza[0-9A-Za-z_-]{20,}\b|\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b"), "[REDACTED]"), (re.compile(r"(?i)\b((?:x-[a-z0-9_-]*(?:key|token|secret)|api[-_]?key|access[-_]?token|refresh[-_]?token|auth[-_]?token|secret[-_]?key|private[-_]?key|kaggle[-_]?key|password|passwd|token)\s*[:=]\s*)(?:\"[^\"]*\"|'[^']*'|[^\s,;&\"'\]]+)"), r"\1[REDACTED]"))
_utc_iso = lambda ep: dt.datetime.fromtimestamp(float(ep), tz=dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
def redact_credentials(text, *, max_len=None):
    s = " ".join(str(text or "").split())
    for rx, rep in _CREDENTIAL_PATTERNS:
        s = rx.sub(rep, s)
    return s[:max_len] if (max_len is not None and len(s) > max_len) else s
def classify_blocker(reason, conclusion="", next_plan="", decision_changed=""):
    blob = " ".join(x for x in (reason, conclusion, next_plan, decision_changed) if x)
    if _BOSS_RE.search(blob):
        return {"action_owner": OWNER_BOSS_APPROVAL, "requires_boss_approval": True, "auto_action_allowed": False, "policy_note": BOSS_APPROVAL_POLICY_NOTE}
    return {"action_owner": OWNER_HOST_DATA_OR_ENV if _DATA_RE.search(blob) else (OWNER_HOST_EVAL_OR_TOOLING if _EVAL_RE.search(blob) else OWNER_OPERATOR_TRIAGE), "requires_boss_approval": False, "auto_action_allowed": True, "policy_note": ""}
effective_requires_boss_approval = lambda rec: isinstance(rec, dict) and (rec.get("requires_boss_approval") is True or str(rec.get("action_owner") or "").strip().lower() == OWNER_BOSS_APPROVAL or bool(_BOSS_RE.search(" ".join(str(rec.get(k) or "") for k in ("blocker_summary", "unblock_steps", "resolution", "resume_hint")))))
def scoped_help_path(run_root):
    p = Path(run_root) / HELP_REQUESTS_REL
    if run_root.resolve() != run_root or any(t.exists() and not chk(t.lstat().st_mode) for t, chk in ((run_root, stat.S_ISDIR), (p.parent, stat.S_ISDIR), (p, stat.S_ISREG), (p.with_suffix(".lock"), stat.S_ISREG))):
        raise ValueError("Help ledger must use regular paths inside bound run")
    return p
@contextmanager
def _help_lock(jsonl_path, *, scoped=False):
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    with os.fdopen(os.open(jsonl_path.with_suffix(".lock"), os.O_CREAT | os.O_RDWR | (os.O_NOFOLLOW if scoped else 0), 0o600), "r+b") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            yield fh
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)
def _append_atomic(path, lines):
    ex = path.read_bytes().decode("utf-8") if path.exists() else ""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write((ex + ("\n" if ex and not ex.endswith("\n") else "")) + "".join(ln.rstrip("\n") + "\n" for ln in lines))
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
def build_help_request(tid, entry, result, *, run_root, now=None):
    ts, inv = (time.time() if now is None else float(now)), int(entry.get("native_invocations") or 1)
    task, po = (entry.get("task") if isinstance(entry.get("task"), dict) else {}), (result.get("plan_outcome") if isinstance(result.get("plan_outcome"), dict) else {})
    r, c, n, d = (str(result.get("reason") or ""), str(result.get("conclusion") or ""), str(result.get("next_plan") or ""), str(po.get("decision_changed") or ""))
    refs = list(dict.fromkeys(cl for src in (po.get("evidence_refs"), result.get("raw_records"), result.get("artifacts")) for it in (src if isinstance(src, list) else ()) if isinstance(it, str) and it.strip() and (cl := redact_credentials(it, max_len=160))))[:6]
    return {"schema_version": 1, "request_id": f"help-{tid}-{inv}", "task_id": str(tid), "line_id": str(task.get("line_id") or tid), "workspace": redact_credentials(entry.get("workspace") or ""), "return_path": redact_credentials(str(Path(run_root) / "tasks" / str(tid) / "RETURN.json")), "status": "open", "created_at": _utc_iso(ts), "created_epoch": round(ts, 3), "blocker_summary": redact_credentials(r or c or "Task reported status=blocked", max_len=400), "unblock_steps": redact_credentials(n or d or r or c, max_len=500), **classify_blocker(r, c, n, decision_changed=d), "outcome_group": str(result.get("outcome_group") or "BLOCKED"), "reason_code": str(result.get("reason_code") or "REPORTED_RESOURCE_BLOCKER"), "evidence_refs": refs, "resolution": None, "resolved_at": None, "resolved_epoch": None, "resolved_by": None, "resume_hint": None}
def _finalize(rec):
    rec["requires_boss_approval"] = (needs := effective_requires_boss_approval(rec))
    needs and rec.update(action_owner=OWNER_BOSS_APPROVAL, auto_action_allowed=False, policy_note=rec.get("policy_note") or BOSS_APPROVAL_POLICY_NOTE)
    rec.update(status="open", boss_approval_missing=True, unapproved_status="resolved") if (rec.get("status") == "resolved" and needs and rec.get("boss_approved") is not True) else [rec.pop(k, None) for k in ("boss_approval_missing", "unapproved_status")]
    rec.get("superseded_by") and rec.update(status="dismissed", boss_approved=False, resume_hint=None)
    for k, lim, nullable in (("blocker_summary", 400, False), ("unblock_steps", 500, False), ("resolution", 500, True), ("resume_hint", 400, True), ("resolved_by", 80, True)):
        if rec.get(k) is not None:
            rec[k] = (v or None) if (nullable and (v := redact_credentials(rec[k], max_len=lim)) is not None) else redact_credentials(rec[k], max_len=lim)
    if isinstance(rec.get("evidence_refs"), list):
        rec["evidence_refs"] = [redact_credentials(i, max_len=160) for i in rec["evidence_refs"] if isinstance(i, str) and i.strip()][:6]
    return rec
def load_help_requests(jsonl_path, *, strict=False):
    p = Path(jsonl_path)
    if not p.exists():
        return []
    if not stat.S_ISREG(os.stat(p).st_mode):
        raise ValueError(f"{p}: not a regular file")
    by_id, order = {}, []
    for ln_no, raw in enumerate(p.read_bytes().decode("utf-8").splitlines(), 1):
        if not (line := raw.strip()):
            continue
        try:
            obj = json.loads(line)
            st = obj.get("status", "").strip().lower() if isinstance(obj, dict) and isinstance(obj.get("status"), str) else ""
            rid, tid = (str(obj.get("request_id") or "").strip(), str(obj.get("task_id") or "").strip()) if isinstance(obj, dict) else ("", "")
            if st not in ALLOWED_HELP_STATUSES or (not rid and not tid):
                raise ValueError("invalid record")
        except ValueError as exc:
            if strict:
                raise ValueError(f"{p}:{ln_no}: {exc}") from exc
            continue
        rid = rid or f"help-{tid}"
        if rid in by_id:
            was_b = effective_requires_boss_approval(by_id[rid])
            by_id[rid].update({k: v for k, v in obj.items() if (v is not None or k == "status") and not (was_b and ((k == "requires_boss_approval" and v is not True) or (k == "action_owner" and str(v or "").strip().lower() != OWNER_BOSS_APPROVAL)))}, status=st)
        else:
            by_id[rid] = {**obj, "request_id": rid, "status": st}
            order.append(rid)
    if strict and not order:
        raise ValueError(f"{p}: empty help requests log")
    return [_finalize(by_id[k]) for k in order]
def append_scoped_help_request(run_root, record, blocker):
    path = scoped_help_path(run_root)
    with _help_lock(path, scoped=True) as lock:
        existing = load_help_requests(path, strict=True)
        if not (key := lock.read()):
            lock.write(key := secrets.token_bytes(32)), lock.flush()
        dg, grp = hmac.digest(key, json.dumps(blocker).encode(), "sha256").hex(), record["request_id"]
        if (prev := next((r for r in reversed(existing) if r.get("blocker_group", r["request_id"]) == grp), None)) is not None and prev.get("blocker_digest") == dg:
            return prev, False
        cur = {**record, "blocker_group": grp, "blocker_digest": dg, "boss_approved": False, **({"request_id": f"help-{uuid.uuid4().hex}"} if prev is not None else {})}
        _append_atomic(path, [json.dumps(r, ensure_ascii=False) for r in (*([{"request_id": prev["request_id"], "status": "dismissed", "superseded_by": cur["request_id"]}] if prev is not None else ()), cur)])
        return cur, True
def resolve_jsonl_path(target):
    p = Path(target)
    if p.is_file() or (not p.exists() and p.suffix.lower() == ".jsonl"):
        return p
    return next((c for c in (p / HELP_REQUESTS_REL, p / "run" / HELP_REQUESTS_REL) if c.is_file()), p / "run" / HELP_REQUESTS_REL if (p / "run").is_dir() and not (p / "control").is_dir() else p / HELP_REQUESTS_REL)
def resolve_help_request(target, target_id, *, resolution="", resolved_by="operator", resume_hint="", status="resolved", boss_approved=False, now=None):
    if (ns := str(status or "resolved").strip().lower()) not in ("resolved", "dismissed") or not (path := resolve_jsonl_path(target)).is_file():
        raise ValueError("invalid status or missing help ledger")
    ts = time.time() if now is None else float(now)
    with _help_lock(path):
        if not (ms := [r for r in load_help_requests(path, strict=True) if r.get("status") == "open" and (r.get("request_id") == target_id or ("blocker_group" not in r and r.get("task_id") == target_id))]):
            raise KeyError(f"No open help request matching {target_id!r}")
        if any(effective_requires_boss_approval(r) and ns == "resolved" and boss_approved is not True for r in ms):
            raise PermissionError("Request requires explicit boss approval")
        patches = [{"schema_version": 1, "request_id": r["request_id"], "task_id": r.get("task_id"), "status": ns, "resolution": redact_credentials(resolution, max_len=500) or None if resolution else None, "resolved_by": redact_credentials(resolved_by or "operator", max_len=80), "resolved_at": _utc_iso(ts), "resolved_epoch": round(ts, 3), "resume_hint": redact_credentials(resume_hint, max_len=400) or None if resume_hint else None, **({"boss_approved": True} if effective_requires_boss_approval(r) and boss_approved is True else {})} for r in ms]
        _append_atomic(path, [json.dumps(x, ensure_ascii=False) for x in patches])
        return [_finalize({**r, **x}) for r, x in zip(ms, patches)]
def mark_help_resumed(run_root, request_id):
    path = scoped_help_path(run_root)
    with _help_lock(path, scoped=True):
        if any(r["request_id"] == request_id and r["status"] == "resolved" and (not effective_requires_boss_approval(r) or r.get("boss_approved") is True) for r in load_help_requests(path, strict=True)):
            _append_atomic(path, [json.dumps({"request_id": request_id, "status": "resumed"})])
