"""Read-only Darvin projection. Only catalog-owned roots, never URL paths."""
import hashlib
import json
import math
import os
import re
import sqlite3
import stat
import time
from datetime import datetime, timezone
from pathlib import Path

TITLES = {
    "ppt322": "PPT 演示文稿 #322", "word_delivery": "Word 文档交付",
    "word_329": "Word 文档 #329", "action314": "动作识别 #314",
    "asr277": "语音识别 #277", "face255": "人脸识别 #255",
    "obstacle270": "障碍物 #270", "vop294": "VOP #294",
}
SUBNETS = {int(k[-3:]): k for k in TITLES if k[-3:].isdigit()}
PACKS = {"ppt322": "ppt322", "word-docx-dev": "word_delivery", "word_docx": "word_delivery",
         "word-329": "word_329", "word_329": "word_329"}
RESUMED = "darvin-ppt322-gen2-v011-20261207-r1"
OLD_DIRS = ("launch/run", "controller", "A/controller", "B/controller", "run",
            "run-r02", "executor-run-r02", "launch-ds-backup-20261201-2256/run")
METRICS = {"dev_stream_macro_f1", "dev_asr_known238_score", "dev_face_v2_known_f1",
           "dev_obstacle_f1_1m", "dev_vop_macro_f1", "case_mean_score"}
_VERSION_TOKEN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,79}")
_PACK_SLUG_RE = re.compile(r"[a-z][a-z0-9_-]{1,31}")
_SECRET_HINT_RE = re.compile(r"(?i)(?:secret|password|token|api_key|account)")
_GENERIC_PREFIXES = frozenset({
    "dev", "eval", "test", "train", "val", "valid", "holdout", "pilot",
    "bench", "ruler", "dataset", "suite", "split", "sample", "batch",
    "case", "cases", "stage", "phase", "fold", "subset", "metric", "score",
    "public", "private", "local", "online", "offline", "custom",
})
_FAMILY_ALIASES = {
    "ppt": "ppt",
    "word": "word",
    "action": "action",
    "stream": "action",
    "asr": "asr",
    "face": "face",
    "obstacle": "obstacle",
    "vop": "vop",
    "excel": "excel",
}


def _id(value):
    return hashlib.sha256(str(value).encode()).hexdigest()[:16]


def _obj(v):
    return v if isinstance(v, dict) else {}


def _num(v):
    return v if type(v) in (float, int) and abs(v) < 1e18 and math.isfinite(v) else None


def _iso(v):
    if isinstance(v, str):
        try:
            dt = datetime.fromisoformat(v.replace("Z", "+00:00"))
            return _iso(dt.timestamp()) if dt.tzinfo else None
        except (ValueError, OverflowError, OSError):
            return None
    if _num(v) is not None and 0 < v < 4102444800:
        return datetime.fromtimestamp(v, timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z")


def _dir(path):
    try:
        return path.is_dir() and not path.is_symlink()
    except OSError:
        return False


def _dirs(path):
    try:
        return sorted(p for p in path.iterdir() if _dir(p)) if _dir(path) else []
    except OSError:
        return []


def _read(path, lines=False):
    """Never follow receipt symlinks, read pipes, or propagate parser errors."""
    try:
        with os.fdopen(os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW), "rb") as f:
            info = os.fstat(f.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_size > 8_388_608:
                return {}
            data = f.read(8_388_609)
            if lines:
                return {"rows": [_obj(json.loads(s)) for s in data.splitlines() if s.strip()]}
            return _obj(json.loads(data))
    except PermissionError:
        return {"_access_denied": True}
    except (OSError, ValueError, RecursionError):
        return {}


def _stamp(path):
    try:
        s = path.lstat()
        if stat.S_ISREG(s.st_mode):
            return _iso(s.st_mtime)
    except OSError:
        return None


def _safe_token(v):
    if isinstance(v, str) and ".." not in v and _VERSION_TOKEN_RE.fullmatch(v):
        return v
    return None


def _case_count(n):
    if _num(n) is not None and n > 0 and n == int(n):
        return int(n)
    return None


def _has_count_suffix(text, count):
    return bool(re.search(rf"(?:[-_:]|dev|tune|n){count}$", text))


def _pack_identity(value, *, family_only=False):
    if not isinstance(value, str) or not value:
        return None, None
    tokens = [t for t in re.split(r"[^a-z0-9]+", value.lower()) if t]
    if tokens and tokens[0] == "darvin":
        tokens = tokens[1:]
    if not tokens:
        return None, None
    first = tokens[0]
    if not family_only:
        if first == "word" and len(tokens) >= 2 and tokens[1] in ("docx", "delivery", "coldstart"):
            return "word", "word_delivery"
        m = re.fullmatch(r"([a-z]{2,16})([0-9]{3,4})", first)
        if m and m[1] not in _GENERIC_PREFIXES:
            fam = _FAMILY_ALIASES.get(m[1], m[1])
            return fam, fam + m[2]
        if (re.fullmatch(r"[a-z]{2,16}", first) and first not in _GENERIC_PREFIXES
                and len(tokens) >= 2 and re.fullmatch(r"[0-9]{3,4}", tokens[1])):
            fam = _FAMILY_ALIASES.get(first, first)
            return fam, fam + tokens[1]
    m = re.fullmatch(r"([a-z]{2,16})(?:[0-9]{3,4})?", first)
    if m and m[1] in _FAMILY_ALIASES:
        return _FAMILY_ALIASES[m[1]], None
    return None, None


def _resolve_version(target, receipt, n):
    raw_ruler = receipt.get("ruler_id")
    raw_sem_ruler = receipt.get("semantic_ruler_id")
    raw_dataset = receipt.get("dataset")
    for raw in (raw_ruler, raw_sem_ruler, raw_dataset):
        if raw is not None and _safe_token(raw) is None:
            return None, "malformed"

    ruler_id = _safe_token(raw_ruler)
    sem_ruler_id = _safe_token(raw_sem_ruler)
    dataset = _safe_token(raw_dataset)
    protocol = receipt.get("protocol") if isinstance(receipt.get("protocol"), str) else None
    count = _case_count(n)

    if ruler_id and sem_ruler_id and ruler_id != sem_ruler_id:
        ruler = f"{ruler_id}:{sem_ruler_id}"
    else:
        ruler = ruler_id or sem_ruler_id

    if ruler and dataset:
        base = ruler if ruler == dataset else f"{ruler}:{dataset}"
    elif ruler:
        base = ruler
    elif dataset:
        base = dataset
    elif protocol == "darvin_ppt_v5_gsb" and count is not None:
        base = f"PPT-v5-{count}"
    else:
        return None, None

    version = base if count is None or _has_count_suffix(base, count) else f"{base}:n{count}"

    target_key = str(target or "").removeprefix("darvin:")
    t_fam, t_spec = _pack_identity(target_key)
    hints = [
        _pack_identity(receipt.get("target")),
        _pack_identity(receipt.get("task")),
        _pack_identity(receipt.get("pack")),
        _pack_identity(ruler_id),
        _pack_identity(sem_ruler_id),
        _pack_identity(dataset),
        _pack_identity(protocol, family_only=True),
        _pack_identity(receipt.get("schema"), family_only=True),
    ]
    for r_fam, r_spec in hints:
        if (t_fam and r_fam and t_fam != r_fam) or (t_spec and r_spec and t_spec != r_spec):
            return None, "mismatch"

    return version, None


def _row(key, rid, status, at, source, kind="run"):
    return dict(line="darvin", target="darvin:" + key, title=TITLES.get(key, key), run_id=rid,
                status=status, updated_at=at, source=source, kind=kind)


def _status(s):
    if s in ("denied", "missing", "completed", "failed", "paused", "waiting_gpu", "queued", "cancelled", "running"):
        return s
    if s in ("sealed", "finished", "succeeded"):
        return "completed"
    if s in ("stopped", "owner_stop_requested"):
        return "cancelled"
    if s in ("native_crashed", "auth_hard_error", "error", "route_mismatch"):
        return "failed"
    return "unknown"


def _gen_row(parts):
    p = parts[-1]
    summary = _read(p / "BOARD_SUMMARY.json")
    live = _read(p / "LIVE_STATUS.json")
    manifest = _read(p / "RUN_MANIFEST.json")
    if not (summary or live or manifest):
        return
    if any(d.get("run_id", p.name) != p.name for d in (summary, live, manifest)):
        return
    name = parts[0].name
    task = manifest.get("task")
    key = PACKS.get(str(task))
    if not key:
        if name.startswith("darvin-ppt322-"):
            key = "ppt322"
        elif name.startswith(("darvin-word329-", "darvin-word_329-", "darvin-word-329-")):
            key = "word_329"
        elif name.startswith(("darvin-word-delivery-", "darvin-word-docx-", "darvin-word-coldstart-",
                              "darvin-word_delivery-", "darvin-word_docx-")):
            key = "word_delivery"
        elif name.startswith("darvin-obstacle270-gen2-smoke-"):
            key = "obstacle270"
        else:
            raw_key = None
            if (isinstance(task, str) and task not in ("darvin", "kaggle", "traffic")
                    and _PACK_SLUG_RE.fullmatch(task)):
                raw_key = task
            elif m := re.match(r"darvin-([a-z][a-z0-9_-]{1,31}?)-(?:gen2|cont|gpu16)-", name):
                raw_key = m[1]
            if raw_key and not _SECRET_HINT_RE.search(raw_key):
                key = raw_key.replace("-", "_")
            else:
                return
    phase = live.get("phase", summary.get("phase"))
    ts = _num(live.get("updated_at")) or _num(summary.get("heartbeat"))
    error = live.get("last_error") or summary.get("last_error")
    status = _status(phase)
    if phase == "sealed" and error:
        status = _status(error) if error != "budget_exhausted" else "completed"
    if phase in ("research", "running", "submission", "sealing"):
        status = "running" if ts and 0 <= time.time() - ts < 180 else "unknown"
    if live.get("_access_denied") and not summary:
        status = "denied"
    # Never echo arbitrary run labels. Keep canonical Board IDs and recognized historical IDs.
    if not re.fullmatch(r"darvin-(?:ppt322(?:-office-k3ds)?|word(?:329|_329|-delivery|_delivery|-coldstart|-docx-dev|_docx)|obstacle270)-(?:cont|gen2|gpu16)-(?:v011-|smoke-)?[0-9]{8}-(?:r[123]|[0-9]{6}(?:-(?:[a-f0-9]{4}|r4champ|cleanroom-bridge|t0-bridge))?)(?:-owner-blueprint-ooxml-visloop|-word329-full-research-auto)?", name):
        name = "darvin-" + key + "-" + _id(name)
    return _row(key, name, status, _iso(ts), "运行摘要" if summary or live else "启动清单",
                "job" if key == "obstacle270" else "run")


def _platform(root):
    for base in _dirs(root):
        if re.fullmatch(r"submit-[0-9]{8}", base.name):
            for fn, field in (("SUBMISSIONS.json", "submissions"),
                              ("SUBMISSIONS_LAN.json", "resubmitted_lan_submissions")):
                doc = _read(base / fn)
                items = doc.get(field)
                for x in items if isinstance(items, list) else []:
                    item = _obj(x)
                    key = SUBNETS.get(_num(item.get("subnet_id")))
                    if key and item.get("submission_id") is not None:
                        yield key, item, _obj(item.get("readback_job")), doc.get("submitted_at"), fn
        elif base.name == "submissions":
            for sub in _dirs(base):
                doc = _read(sub / "SUBMISSION_RECEIPT.json")
                key = SUBNETS.get(_num(_obj(doc.get("target")).get("subnet_id")))
                item = _obj(doc.get("submission"))
                job = _obj(doc.get("terminal_outcome")) or _obj(doc.get("post_verification"))
                if key and item.get("submission_id") is not None:
                    yield key, item, job, job.get("recorded_at_utc", doc.get("recorded_at_utc")), "提交回执"


def _historical_jobs(base):
    # Board line ledgers contain repeated pre-run reference jobs. Never select body columns.
    db = base / "ledger" / "ledger.sqlite3"
    if not _dir(db.parent) or not _stamp(db):
        return
    try:
        conn = sqlite3.connect(db.absolute().as_uri() + "?mode=ro&immutable=1", uri=True)
        try:
            conn.execute("PRAGMA trusted_schema=OFF")
            conn.execute("PRAGMA query_only=ON")
            if conn.execute("SELECT type FROM sqlite_master WHERE name='job'").fetchone() == ("table",):
                yield from conn.execute("SELECT job_id, status, final_score, updated_at FROM job")
        finally:
            conn.close()
    except sqlite3.Error:
        return


def _records(config):
    history = {}
    for raw in dict.fromkeys(config.darvin_runs_dirs):
        root = Path(raw)
        for base in _dirs(root):
            if base.name.endswith(".meta") and base.name.startswith("darvin-"):
                for att in _dirs(base):
                    if not re.fullmatch("att-[0-9a-f]+", att.name):
                        continue
                    done = _read(att / "completion_event.json")
                    key = str(done.get("target_id", "")).removeprefix("darvin:")
                    if (done.get("status") == "failed" and done.get("line") == "darvin"
                            and key in TITLES and done.get("run_id") == base.name[:-5]
                            and done.get("attempt_id") == att.name):
                        rid = "launch-" + _id((base.name, att.name))
                        yield _row(key, rid, "failed", _iso(done.get("created_at")),
                                   "启动回执", "job"), _check, {}
            elif base.name.startswith("darvin-word-dr-"):
                doc = _read(base / "HOST_DR_VERIFICATION_RECEIPT.json")
                if doc.get("run_id") == base.name:
                    code = _num(doc.get("container_returncode"))
                    status = "unknown" if code is None else "completed" if code == 0 else "failed"
                    yield _row("word_delivery", "probe-" + _id(base.name), status,
                               _iso(doc.get("ended_at_utc")), "宿主验证回执", "job"), _check, doc
            elif base.name.startswith("darvin-") and not base.name.endswith(".meta"):
                if re.fullmatch(RESUMED + "-resume[123]", base.name) and _dir(root / RESUMED):
                    continue
                parts = [base]
                if base.name == RESUMED:
                    parts.extend(p for i in (1, 2, 3) if _dir(p := root / (RESUMED + "-resume" + str(i))))
                row = _gen_row(parts)
                if row:
                    yield row, _gen, parts
            elif m := re.fullmatch(r"[0-9]{8}-(action314|asr277|face255|obstacle270|vop294|ppt322)-[a-z0-9-]+", base.name):
                key = m[1]
                for job_id, state, score, ts in _historical_jobs(base):
                    identity = (key, _id(job_id))
                    if job_id and _iso(ts) and (identity not in history or _iso(ts) > history[identity][0]):
                        history[identity] = (_iso(ts), str(state).lower(), _num(score))
                for suffix in OLD_DIRS:
                    p = base / suffix
                    if not _dir(p.parent) or not _dir(p):
                        continue
                    state = _read(p / "STATE.json")
                    if not state:
                        continue
                    if state.get("_access_denied"):
                        state = {"status": "denied"}
                    cost = _read(p / "COST.json")
                    rid = base.name[:8] + "-" + key + "-" + _id((base.name, suffix))
                    row = _row(key, rid, _status(state.get("status")),
                               _iso(cost.get("closed_epoch")) or _stamp(p / "STATE.json"),
                               "旧版控制器", "archive")
                    yield row, _legacy, (p, cost)
            elif re.fullmatch(r"word329-[a-f0-9]+-backeval-[0-9]{8}", base.name):
                if _stamp(base / "RESULTS.jsonl"):
                    yield _row("word_329", "backeval-" + _id(base.name), "unknown",
                               _stamp(base / "RESULTS.jsonl"), "轮后补评", "job"), _backeval, base
        for key, item, job, at, src in _platform(root):
            rid = "submission-" + _id((key, item.get("submission_id"), item.get("model_app_id")))
            s = str(job.get("status", job.get("job_status"))).lower()
            status = {"scheduling": "queued", "rendered": "pending", "running": "pending",
                      "labeling": "pending", "queue": "queued"}.get(s, _status(s))
            yield _row(key, rid, status, _iso(at), src, "job"), _submission, (job, s)


    for (key, jid), (at, state, score) in history.items():
        yield _row(key, "reference-" + jid, _status(state), at, "历史平台台账", "job"), _submission, (
            {"final_score": score}, state)


def index(config):
    rows = [row for row, _, _ in _records(config)]
    for key in TITLES:
        if not any(r["target"] == "darvin:" + key for r in rows):
            rows.append(dict(line="darvin", target="darvin:" + key, title=TITLES[key]))
    return rows


def detail(config, target, run_id):
    for row, project, data in _records(config):
        if (row["target"], row["run_id"]) == (target, run_id):
            events, resources, warnings = project(row, data)
            events.sort(key=lambda x: (not x.get("at"), x.get("at") or ""))
            return dict(run=row, events=events, resources=resources, warnings=warnings)
    raise KeyError("未找到该轮")


def _event(stage, status, source, label, at=None, candidate=None, **kw):
    return dict(stage=stage, status=status, source=source, label=label, at=at,
                time_basis="event" if at else None, candidate=candidate, **kw)


def _usage(cost, elapsed):
    a, b = _num(cost.get("input_tokens")), _num(cost.get("output_tokens"))
    return dict(tokens=a+b if None not in (a, b) else None, elapsed_s=_num(elapsed),
                cost_usd=_num(cost.get("usd_spent", cost.get("cost_usd"))),
                gpu_s=_num(cost.get("gpu_seconds")))


def _check(row, doc):
    label = "宿主工具验证" if doc else "启动尝试失败"
    event = _event("activity", row["status"], row["source"], label, row["updated_at"])
    return [event], {"elapsed_s": _num(doc.get("elapsed_sec"))}, ["独立任务，不作为科研轮计数。"]


def _legacy(row, data):
    p, cost = data
    events = []
    warnings = ["费用与令牌仅按轮归属。缺少评测起止时间时仅有轮级耗时。"]
    for folder in _dirs(p / "evaluations"):
        rec = _read(folder / "RECEIPT.json")
        if rec.get("_access_denied"):
            events.append(_event("dev", "denied", "评测回执", "无权访问", eval_id=_id(folder.name)))
            continue
        if not rec and not _stamp(folder / "REQUEST.json"):
            continue
        eid = _id(folder.name)
        if not rec:
            events.append(_event("dev", "missing", "评测请求", "有请求，缺评测回执", eval_id=eid))
            continue
        res = _obj(rec.get("results"))
        metric = rec.get("metric")
        n = _num(res.get("cases_total", res.get("cases")))
        receipt_meta = dict(res)
        for k in ("ruler_id", "semantic_ruler_id", "dataset", "protocol", "schema", "task", "pack", "target"):
            if k not in receipt_meta and k in rec:
                receipt_meta[k] = rec[k]
        version, version_issue = _resolve_version(row["target"], receipt_meta, n)
        if version_issue == "mismatch":
            msg = "评测版本与题包不一致，未作比较。"
            if msg not in warnings:
                warnings.append(msg)
        elif version_issue == "malformed":
            msg = "评测版本标识格式不合规，未作比较。"
            if msg not in warnings:
                warnings.append(msg)
        valid = rec.get("valid") is True
        score = _num(rec.get("value")) if valid else None
        at = _iso(rec.get("ended_epoch"))
        start, end = _num(rec.get("started_epoch")), _num(rec.get("ended_epoch"))
        runtime = end-start if None not in (start, end) and end >= start else None
        events.append(_event("dev", "completed" if score is not None else "failed", "评测回执",
                             "开发评测", at, eid, eval_id=eid, score=score, n=n, version=version,
                             metric=metric if str(metric) in METRICS else None,
                             direction=rec.get("mode") if rec.get("mode") in ("max","min") else None,
                             resources={"elapsed_s": runtime}))
        delivery = _obj(rec.get("delivery")).get("valid")
        if type(delivery) is bool:
            events.append(_event("activity", "completed" if delivery else "failed", "评测回执",
                                 "交付校验通过" if delivery else "交付校验未通过", at, eid, eval_id=eid))
    if not events:
        warnings.append("只有控制器状态，未找到评测记录。")
    return events, _usage(cost, cost.get("wall_seconds")), warnings


def _gen(row, parts):
    p = parts[-1]
    summary = _read(p / "BOARD_SUMMARY.json")
    live = _read(p / "LIVE_STATUS.json")
    final = _read(p / "FINAL_SELECTION_RECEIPT.json")
    events = []
    warnings = ["费用和令牌仅为轮级用量摘要。评测耗时仅计批次，缺失时请看轮级耗时。"]
    elapsed = live.get("elapsed_sec")
    costs = [_read(part / "COST_SUMMARY.json") for part in parts]
    usage = [_usage(c if c.get("run_id", part.name) == part.name else {}, None)
             for part, c in zip(parts, costs)]
    resources = {k: sum(values) if None not in (values := [v[k] for v in usage]) else None
                 for k in ("cost_usd", "tokens")}
    resources["elapsed_s"] = _num(elapsed)
    if len(parts) > 1:
        first = _read(parts[0] / "LIVE_STATUS.json")
        a, b, c = _num(first.get("updated_at")), _num(first.get("elapsed_sec")), _num(live.get("updated_at"))
        resources["elapsed_s"] = c-a+b if None not in (a,b,c) and c >= a else None
        warnings.append(f"合并 {len(parts)} 段恢复，按评测编号去重。墙钟估算含间隔，费用按段相加。")
    if row["status"] == "unknown":
        warnings.append("只见最后快照，当前状态未核实。")
    if live.get("last_error") == "budget_exhausted":
        warnings.append("预算用尽后封箱。")
    if row["kind"] == "job":
        warnings.append("独立冒烟测试，未计入科研轮。")
    direction = {1: "max", -1: "min"}.get(_num(summary.get("direction")))
    baseline = _num(final.get("t0_dev_score"))
    receipts = {}
    for i, part in enumerate(parts, 1):
        folder = part / "eval_receipts"
        if _dir(folder):
            for path in sorted(folder.glob("e-*.json")):
                if re.fullmatch("e-[0-9a-f]{10,64}", path.stem):
                    receipts.setdefault(path.stem, (path, str(i)))
    projected = 0
    for eid, (path, attempt) in receipts.items():
        d = _read(path)
        if d.get("_access_denied"):
            events.append(_event("dev", "denied", "公开评测回执", "无权访问", eval_id=eid))
            projected += 1
            continue
        if not d:
            warnings.append("有评测回执不可读。")
            continue
        projected += 1
        candidate = eid[:14]
        at = _iso(d.get("recorded_at_utc")) or _stamp(path)
        if d.get("host_scorer_enabled") is False:
            event = _event("activity", "pending", "候选快照", "仅存档，未启用裁判，缺人工评分",
                           at, candidate, attempt=attempt, eval_id=eid)
        else:
            score = _num(d.get("case_mean_score"))
            n = _num(d.get("cases_total"))
            version, version_issue = _resolve_version(row["target"], d, n)
            if version_issue == "mismatch":
                warnings.append("评测版本与题包不一致，未作比较。")
            elif version_issue == "malformed":
                warnings.append("评测版本标识格式不合规，未作比较。")
            if d.get("is_online_score") is True or d.get("valid") is False:
                score = None
            ready = d.get("delivery_ready")
            if type(ready) is bool:
                label = "开发评测 · 交付就绪" if ready else "开发评测 · 交付未就绪"
            elif d.get("delivery_valid") in (1, 0):
                label = "开发评测 · 文稿校验通过" if d["delivery_valid"] else "开发评测 · 文稿校验未通过"
            else:
                label = "开发评测"
            event = _event("dev", "completed" if score is not None else "missing", "公开评测回执",
                           label, at, candidate, attempt=attempt, eval_id=eid, score=score, n=n,
                           direction=direction, metric="case_mean_score", version=version,
                           baseline=baseline if version else None,
                           resources={"elapsed_s": _num(d.get("batch_elapsed_s"))})
        if not _iso(d.get("recorded_at_utc")):
            event["time_basis"] = "file"
        events.append(event)
    queue = _obj(live.get("eval_queue", summary.get("eval_queue")))
    for key, label in (("failed", "失败"), ("error", "失败"), ("cancelled", "取消"), ("running", "执行中"),
                       ("queued", "排队"), ("waiting_gpu", "候卡"), ("paused", "暂停"), ("scored", "已计分但缺逐项回执")):
        count = _num(queue.get(key))
        if count and count > 0:
            count -= projected if key == "scored" else 0
            if count > 0:
                status = "missing" if key == "scored" else _status(key)
                if status in ("running", "queued", "waiting_gpu") and row["status"] == "unknown":
                    status = "unknown"
                events.append(_event("activity", status, "队列快照", f"{label} {count} 次（汇总）",
                                     row["updated_at"], n=count))
    verified = _obj(live.get("public_lb_verified") or summary.get("public_lb_verified"))
    if _num(verified.get("score")) is not None:
        events.append(_event("platform", "completed", "平台核验摘要", "已核验平台分",
                             _iso(verified.get("updated_at")), metric="平台正式分",
                             score=verified["score"], direction=direction))
    if summary.get("public_lb_pending"):
        events.append(_event("platform", "pending", "提交摘要", "平台待回分", row["updated_at"]))
    if final and not final.get("_access_denied"):
        refs = final.get("refs")
        ref = refs[0] if isinstance(refs, list) and len(refs) == 1 else None
        if not isinstance(ref, str) or not re.fullmatch("e-[a-f0-9]{10,64}", ref):
            ref = None
        label = "封箱回退起点" if final.get("is_t0_fallback") is True else "封箱记录"
        if _obj(final.get("delivery")).get("delivery_ready") is True:
            label += " · 交付就绪"
        events.append(_event("activity", "completed", "封箱回执", label, _iso(final.get("sealed_at")),
                             candidate=ref[:14] if ref else None,
                             attempt=receipts[ref][1] if ref in receipts else None,
                             score=_num(final.get("dev_score")), metric="封箱开发分", baseline=baseline))
        if final.get("official_delivery") == "pending":
            warnings.append("封箱时正式交付待确认，不代表已提交或已获平台分。")
        if _num(final.get("proxy_score")) is not None:
            events.append(_event("proxy", "completed", "封箱回执", "探索性代理分",
                                 _iso(final.get("sealed_at")), score=final["proxy_score"]))
    if not events:
        warnings.append("暂无逐项回执。")
    return events, resources, sorted(set(warnings))


def _submission(row, data):
    job, state = data
    labels = {"running": "当时运行中", "scheduling": "当时排队", "labeling": "等待人工评分",
              "failed": "平台失败", "rendered": "已提交，终态未知"}
    score = _num(job.get("final_score")) if row["status"] == "completed" else None
    event = _event("platform", row["status"], row["source"], labels.get(state, "平台回执"),
                   row["updated_at"], metric="平台正式分", score=score, direction="max")
    if row["source"] == "历史平台台账":
        event["label"] = "历史参考任务"
        return [event], {}, ["历史平台参考，重复台账按任务去重，不计入科研轮或开发基线。"]
    return [event], {}, ["仅有本地提交快照，未绑定科研轮。"]


def _backeval(row, base):
    events = []
    for i, d in enumerate(_read(base / "RESULTS.jsonl", lines=True).get("rows", []), 1):
        score = _num(d.get("dev_score"))
        candidate = _id(d["full_eval_id"]) if d.get("full_eval_id") else None
        events.append(_event("dev", "completed" if score is not None else "missing", "补评回执",
                             "独立轮后补评", _iso(d.get("recorded_at_utc")), candidate, eval_id=str(i),
                             score=score, n=_num(d.get("cases_total")), direction="max",
                             metric="case_mean_score", version="Word329-补评",
                             resources={"elapsed_s": _num(d.get("batch_elapsed_s"))}))
    return events, {}, ["单独归档，不回填原轮成绩。"]
