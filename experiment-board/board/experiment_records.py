"""Bounded, read-only projections. Never follow paths recorded by candidates."""
import json
import math
import re
import time
from datetime import datetime, timezone
from pathlib import Path


def number(value):
    if type(value) in (int, float) and abs(value) < 1e100 and math.isfinite(value):
        return value


def ident(value):
    if isinstance(value, str) and re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.:+@-]{0,179}', value):
        if not re.search(r'(?i)(?:secret|password|token|api_key|account|^sk-|@|\.\.)', value):
            return value


def iso(value):
    try:
        if number(value) is not None:
            dt = datetime.fromtimestamp(value, timezone.utc)
        else:
            dt = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
            if dt.tzinfo is None:
                return None
        return dt.astimezone(timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z")
    except (OSError, OverflowError, ValueError):
        return None


def obj(x):
    return x if isinstance(x, dict) else {}


def read(path, warnings, limit=4194304, *, lines=False):
    try:
        if path.is_symlink():
            raise PermissionError
        if not path.is_file():
            return {}
        with path.open("rb") as f:
            raw = f.read(limit + 1)
        if len(raw) > limit:
            raise ValueError
        if lines:
            result = []
            for line in raw.splitlines():
                try:
                    result.append(obj(json.loads(line)))
                except (ValueError, RecursionError):
                    warnings.add("部分记录不完整，已跳过")
            return result
        data = json.loads(raw)
        if not isinstance(data, dict):
            raise ValueError
        return data
    except PermissionError:
        warnings.add("部分记录无权访问")
    except (ValueError, OSError, RecursionError):
        warnings.add("部分记录损坏、过大或暂不可读")
    return {}


def children(path, warnings, pattern="*"):
    try:
        if path.is_symlink():
            raise PermissionError
        return sorted(p for p in path.iterdir() if p.match(pattern) and not p.is_symlink())
    except FileNotFoundError:
        return []
    except OSError:
        warnings.add("部分目录无权访问")
        return []


def resources(data, elapsed=None, cost=None):
    x, y = number(data.get("input_tokens")), number(data.get("output_tokens"))
    return dict(elapsed_s=number(elapsed), tokens=x+y if None not in (x, y) else None,
                cost_usd=number(cost))


def status(raw):
    return {"sealed":"completed", "scored":"completed", "passed":"completed",
            "closeout":"running",
            "error":"failed", "fault":"failed", "crashed":"failed", "withdrawn":"cancelled",
            "stopped":"cancelled", "rejected_quota":"failed", "kernel_wait":"pending",
            "submit_pending":"pending", "refuted":"completed", "cancelled_unlaunched":"cancelled",
            **{s:s for s in "completed queued running paused cancelled failed pending waiting_gpu delivered missing denied unmeasured rejected".split()}
            }.get(str(raw), "unknown")


def event(stage, state, source, candidate=None, at=None, **kwargs):
    return dict(stage=stage, status=status(state), source=source, candidate=candidate,
                at=iso(at), time_basis="event", **kwargs)


def file_event(path, *args, **kwargs):
    item = event(*args, **kwargs)
    try:
        item.update(at=iso(path.stat().st_mtime), time_basis="file")
    except OSError:
        pass
    return item


def extract_legacy_run_records(path):
    """Extract bounded, structured Gen 1 records from a raw run_dir for archive export or compat."""
    warnings = set()
    state = read(path / "STATE.json", warnings, 8388608) if path else {}
    state_candidates = [
        dict(id=ident(obj(c).get("id")), status=obj(obj(c).get("return")).get("status"),
             saved_epoch=number(obj(obj(c).get("return")).get("saved_epoch")))
        for c in (state.get("candidates") or [])
    ]
    evaluations, mid_items = [], []
    if path:
        for folder in children(path / "evaluations", warnings):
            if not folder.is_dir():
                continue
            a = read(folder / "RECEIPT.json", warnings)
            evaluations.append(dict(
                folder=folder.name, has_error=(folder / "ERROR.json").is_file(),
                receipt=dict(valid=a.get("valid"), value=number(a.get("value")), metric=ident(a.get("metric")),
                             mode=a.get("mode") if a.get("mode") in ("min", "max") else None,
                             ended_epoch=number(a.get("ended_epoch"))) if a else {},
            ))
        if not (path / "control").is_symlink():
            for m in obj(read(path / "control/MID_LEDGER.json", warnings).get("items")).values():
                m = obj(m)
                mid_items.append(dict(
                    submission_ref=str(m["submission_ref"]) if m.get("submission_ref") not in (None, "") else None,
                    kaggle_owner=m.get("kaggle_owner"), candidate_record_id=ident(m.get("candidate_record_id")),
                    public_score=number(m.get("public_score")), phase=m.get("phase"),
                    updated_epoch=number(m.get("updated_epoch")),
                ))
    return dict(state_present=bool(state), candidates=state_candidates, evaluations=evaluations,
                mid_ledger_items=mid_items, warnings=sorted(warnings))


def legacy(row, confirmed=None):
    data, path = row["_data"], row["_path"]
    events, warnings = [], set()
    usage = resources(data, data.get("elapsed_seconds"), data.get("cost_usd"))
    rec, reader = row.get("_legacy_records"), row.get("_archive_reader")
    if rec is None and reader is not None:
        rec, arch_err = reader.get_legacy_records(row["run_id"])
        if rec is None and arch_err in ("detail_corrupt", "detail_missing"):
            warnings.add("一代归档详情损坏，已按需回退原始目录" if arch_err == "detail_corrupt" else "一代归档缺少该轮详情，已按需回退原始目录")
    if rec is None:
        if path and path.is_dir():
            rec = extract_legacy_run_records(path)
        else:
            rec = dict(state_present=False, candidates=[], evaluations=[], mid_ledger_items=[], warnings=[])
            if reader is not None:
                warnings.add("归档详情与原始目录均不可达，仅展示归档摘要")

    warnings.update(rec.get("warnings") or [])
    candidates = {}
    for i, c in enumerate(rec.get("candidates") or []):
        c_obj = obj(c)
        cid = ident(c_obj.get("id"))
        name, st_val = cid or f"候选{i+1}", c_obj.get("status")
        if cid:
            candidates[cid.replace(":", "-")] = name
        events.append(event("activity", st_val, "STATE.json", name, c_obj.get("saved_epoch"),
                            label="已否决" if st_val == "refuted" else "候选记录"))
    for i, ev in enumerate(rec.get("evaluations") or []):
        ev_obj = obj(ev)
        folder_name, a, bad = str(ev_obj.get("folder") or ""), obj(ev_obj.get("receipt")), bool(ev_obj.get("has_error"))
        score = number(a.get("value")) if a.get("valid") is True else None
        metric = ident(a.get("metric"))
        matches = metric and metric == data.get("metric_name") and a.get("mode") == data.get("metric_mode")
        events.append(event("acceptance", "completed" if score is not None else "failed" if bad or a.get("valid") is False else "unknown",
                            "RECEIPT.json" if a else "ERROR.json" if bad else "评测目录",
                            candidates.get(folder_name, ident(folder_name) or f"评测{i+1}"), a.get("ended_epoch"),
                            eval_id=ident(folder_name), label="第一代本地验收", metric=metric, version="第一代本轮协议",
                            direction=a.get("mode") if matches else None, score=score,
                            baseline=number(data.get("baseline_score")) if matches else None))
    for m in (rec.get("mid_ledger_items") or []):
        m = obj(m)
        score = number(m.get("public_score")) if m.get("phase") == "scored" else None
        phase = m.get("phase")
        if confirmed is not None:
            proof = confirmed.get(str(m.get("submission_ref"))) or {}
            if m.get("kaggle_owner") and m["kaggle_owner"] != proof.get("account"):
                proof = {}
            score = number(proof.get("score"))
            if score is not None:
                phase = "completed"
            elif proof.get("status") == "failed":
                phase = "failed"
            elif phase == "scored":
                phase = "unknown"
                warnings.add("旧提交缺少已核平台回执，暂不展示分数")
        events.append(event("platform", phase, "MID_LEDGER.json", ident(m.get("candidate_record_id")), m.get("updated_epoch"),
                            metric="Public LB", version="本轮公开榜",
                            direction=data.get("metric_mode") if data.get("metric_mode") in ("min", "max") else None,
                            baseline=number(data.get("t0_public_score")), score=score))
    for stage, key, who in [("acceptance", "best_local_score", "best_local_candidate_id"),
                            ("platform", "best_public_score", "best_public_candidate_id")]:
        if stage == "platform" and confirmed is not None:
            continue
        if not any(e["stage"] == stage and e.get("score") is not None for e in events) and number(data.get(key)) is not None:
            events.append(event(stage, "completed", "第一代归档", ident(data.get(who)), score=data[key],
                                label="仅存最优摘要", metric=ident(data.get("metric_name")) if stage == "acceptance" else "Public LB"))
    if not rec.get("state_present"):
        warnings.add("缺少候选历史，仅展示现存回执")
    if not events:
        warnings.add("仅有运行摘要，未记录逐项实验")
    return events, usage, warnings


def benchmark(row):
    a = row["_data"]
    tokens = obj(a.get("tokens"))
    usage = resources(dict(input_tokens=tokens.get("input"), output_tokens=tokens.get("output")))
    for field, key in [("gpu_s","gpu_hours"),("elapsed_s","wall_hours")]:
        if number(a.get(key)) is not None:
            usage[field] = a[key]*3600
    events = []
    for stage, key in [("dev","local_dev"),("acceptance","official_test")]:
        if number(a.get(key)) is not None and a.get("valid") is not False:
            events.append(event(stage, "completed", "Bench 汇总账本", ident(a.get("arm")),
                                score=a[key], metric=ident(a.get("metric")), version=ident(a.get("campaign_id")),
                                direction=a.get("direction") if a.get("direction") in ("max","min") else None, label="账本记录"))
    if not events:
        events.append(event("activity", row["status"], "Bench 汇总账本", ident(a.get("arm")), label="无有效成绩"))
    return events, usage, set()


def work_records(root, warnings, known, created):
    # Only fixed receipt locations. Never derive a file name from a request or receipt.
    names, events = {}, []
    if root.is_symlink():
        warnings.add("工作区不可读")
        return names, events
    def current(path):
        return created is not None and path.stat().st_mtime >= created

    # Work may include copied receipts. Use only local evaluation IDs for attribution.
    for folder in children(root, warnings):
        if not folder.is_dir() or not ident(folder.name):
            continue
        receipt = folder/"receipt.json"
        a = read(receipt, warnings, 65536)
        eid = ident(a.get("id"))
        if eid in known:
            names.setdefault(eid, []).append((folder.name, a))
        elif number(a.get("train_seconds")) is not None and current(receipt):
            events.append(file_event(receipt, "activity", "completed", "训练回执",
                                     folder.name, label="训练记录", resources={"elapsed_s":a["train_seconds"]}))
        for filename in ("development.json", "decision.json"):
            path = folder/filename
            a = read(path, warnings, 131072)
            if type(a.get("passed")) is bool and current(path):
                events.append(file_event(path, "proxy", "completed" if a["passed"] else "rejected",
                                         filename, folder.name, label="探索筛选通过" if a["passed"] else "探索筛选未通过"))
    for path in children(root/"receipts", warnings, "*.json"):
        if (not ident(path.stem) or path.stem.startswith(("mid-", "public-", "pending-", "eval-", "wait-"))
                or path.stem.endswith(("-public", "-wait", "-status", ".status")) or path.stem in known):
            continue
        a = read(path, warnings, 65536)
        eid = ident(a.get("id"))
        if eid in known and a.get("state"):
            names.setdefault(eid, []).append((path.stem, a))
    for i, folder in enumerate(children(root/"runs", warnings)):
        if not folder.is_dir():
            continue
        name = ident(folder.name) or f"候选{i+1}"
        dev = folder/"dev/score.json"
        a = {} if dev.parent.is_symlink() else read(dev, warnings, 65536)
        if a and current(dev):
            metric = next((k for k in ("mrr","accuracy","auc","loss","rmse","mae","score") if number(a.get(k)) is not None), None)
            direction = {"mrr":"max","accuracy":"max","auc":"max","loss":"min","rmse":"min","mae":"min"}.get(metric)
            ok = metric and a.get("ok") is not False and a.get("valid") is not False
            events.append(file_event(dev, "dev", "completed" if ok else "failed", "dev/score.json",
                                     name, label="开发评测", metric=metric, version=ident(a.get("version")),
                                     n=number(a.get("n")), score=a[metric] if ok else None,
                                     direction=direction, baseline=number(a.get(f"baseline_{metric}"))))
        result = read(folder/"result.json", warnings) or read(folder/"status.json", warnings) or read(folder/"eval_status.json", warnings)
        eid = ident(result.get("id"))
        if eid and (eid in known or (created is not None and
                    (number(result.get("queued_at")) or 0) >= created)):
            names.setdefault(eid, []).append((name, result))
        elif not a and current(folder):
            events.append(file_event(folder, "activity", "unmeasured", "候选目录", name, label="未见评测回执"))
    # Only a bounded tail and an exact aggregate row shape, never raw text.
    log = root/"dev/consult.log"
    if not log.parent.is_symlink() and not log.is_symlink() and log.is_file() and current(log):
        try:
            with log.open("rb") as f:
                f.seek(max(0, log.stat().st_size-65536))
                for line in f.read(65536).splitlines():
                    m = re.fullmatch(rb'\s*([a-z][a-z0-9_]{1,19}) +\d+ +\1 +(-?\d+\.\d+) +[+-]\d+\.\d+ +\d+ +\d+ +\d+ *', line)
                    if m and ident(m[1].decode()):
                        events.append(file_event(log, "proxy", "completed", "开发探索汇总",
                                                 "探索-"+m[1].decode(), label="探索指标，口径未确认",
                                                 score=number(float(m[2])), metric="proxy"))
        except OSError:
            warnings.add("探索汇总不可读")
    return names, events


def gen2(row, confirmed=None):
    root, host, state = row["_path"], row["_host"], row["_state"]
    warnings = set()
    def bound(name):
        a = read(root/name, warnings)
        return a if a.get("run_id") == row["run_id"] else {}
    cost, live = bound("COST_SUMMARY.json"), bound("LIVE_STATUS.json")
    usage = resources(cost, live.get("elapsed_sec"), cost.get("usd_spent"))
    if cost and cost.get("upstream_mode") != "gateway":
        warnings.add("费用仅为本轮账面计费，不含订阅固定成本")
    summary = bound("BOARD_SUMMARY.json")
    lease = obj(summary.get("gpu_lease"))
    start = number(lease.get("lease_started_at"))
    count = number(lease.get("gpu_count"))
    end = number(summary.get("heartbeat"))
    if (lease.get("active") is True and lease.get("run_id")==row["run_id"] and
            None not in (start, end, count) and end >= start and count>0):
        usage["gpu_s"] = (end-start)*count
        warnings.add("GPU 秒仅计当前租约开始至心跳时的占卡时长，不代表计算忙时")
    anchor = obj(state.get("evaluation_anchor"))
    direction = {1:"max",-1:"min"}.get(number(state.get("direction")))
    baseline = number(anchor.get("t0_dev_score"))
    if baseline is None:
        baseline = number(obj(state.get("t0")).get("dev_score"))
    version = ""
    opening = root/"public-config/OPENING.md"
    if not opening.parent.is_symlink() and not opening.is_symlink() and opening.is_file():
        try:
            with opening.open("rb") as f:
                match = re.search(rb'\bRuler (v[0-9]+(?:\.[0-9]+){1,3})\b', f.read(4096))
                if match:
                    version = match[1].decode() + " · "
        except OSError:
            warnings.add("无法读取本轮版本")
    records, history = {}, {}

    def retain(a, source):
        eid = ident(a.get("id"))
        attempt = ident(a.get("attempt_id"))
        if not eid or a.get("run_id", row["run_id"]) != row["run_id"]:
            return
        if a.get("competition", row["target"]) != row["target"]:
            return
        key = eid, attempt
        if source == "Host 评测回执" and not attempt:
            # Match a Host refresh only to a uniquely identified queue event.
            matches = [k for k, (old, _) in history.items() if k[0]==eid
                       and a.get("queued_at") is not None and old.get("queued_at")==a["queued_at"]]
            if len(matches)==1:
                key = matches[0]
        records[eid] = a
        history[key] = a, source
    ledger = root/"trajectory/eval-ledger.jsonl"
    if not ledger.parent.is_symlink():
        for a in read(ledger, warnings, lines=True):
            retain(a, "评测账本")
    public, final = {}, {}
    if host and not host.is_symlink():
        public = read(host/"PUBLIC_LB.json", warnings)
        final = read(host/"FINAL_SELECTION_RECEIPT.json", warnings)
        for f in children(host/"eval", warnings, "*.json"):
            a = read(f, warnings)
            eid = ident(a.get("id"))
            if eid and eid == f.stem:
                retain(a, "Host 评测回执")
    else:
        warnings.add("无本轮 Host 索引")
    names, events = work_records(root/"work", warnings, records, row["_created"])
    for eid, pairs in names.items():
        if len(pairs) > 1:
            warnings.add("多个目录引用同一评测，未合并候选")
        if eid not in records and len(pairs)==1:
            # Work-only receipts provide activity evidence, never an independent Host grade.
            events.append(event("activity", pairs[0][1].get("state"), "候选回执", pairs[0][0],
                                pairs[0][1].get("finished_at"), eval_id=eid, label="未见对应 Host 验收"))
    def candidate(eid):
        if eid == obj(state.get("t0")).get("id"):
            return "T0"
        if len(names.get(eid, [])) == 1:
            return names[eid][0][0]
        return ident(eid)
    for (eid, attempt), (a, source) in history.items():
        name = candidate(eid)
        identity = {"eval_id":eid}
        if attempt:
            identity["attempt"] = attempt
        queued, started, finished = (number(a.get(k)) for k in ("queued_at","started_at","finished_at"))
        if queued is not None:
            events.append(event("activity", "queued", source, name, queued, **identity, label="提交评测"))
        if started is not None:
            events.append(event("activity", "running", source, name, started, **identity, label="开始评测"))
        measured = obj(a.get("telemetry"))
        score = number(a.get("dev_score")) if a.get("state")=="scored" else None
        fold = ident(a.get("fold"))
        phase = status(a.get("state"))
        if phase in ("running","queued") and row["status"] != "running":
            phase = "unknown"
            warnings.add("历史评测未见终态回执")
        events.append(event("acceptance", phase, source, name, finished or started or queued,
                            **identity, label="独立验收，等待指评测排队", metric=ident(a.get("metric")),
                            version=version+fold if fold else None, direction=direction,
                            n=number(measured.get("sample_count")), score=score, baseline=baseline,
                            resources=dict(elapsed_s=number(measured.get("eval_wall_sec")),
                                           wait_s=started-queued if None not in (queued, started) and started>=queued else None)))
    registered = {r["submission_ref"]:r for r in row.get("_registered", [])}
    if host and confirmed and not host.is_symlink():
        outbox = host.parent/"kaggle-outbox"
        if not outbox.is_symlink():
            for path in children(outbox/"items", warnings, "*.json"):
                item = read(path, warnings)
                ref = str(item.get("ref") or item.get("submission_ref") or "")
                proof = obj(confirmed.get(ref))
                eid = ident(item.get("candidate_id"))
                identity = obj(obj(records.get(eid)).get("identity"))
                artifact = item.get("artifact_sha")
                if (number(proof.get("score")) is None or not eid or not artifact or item.get("competition") != row["target"]
                        or proof.get("account") != str(item.get("account") or "").lower()
                        or artifact not in (identity.get("entry_sha256"), identity.get("sha256"))):
                    continue
                registered.setdefault(ref, dict(eval_id=eid, observed_at=proof.get("observed_at"),
                                               public_score=proof["score"], outbox=True))
    for eid, record in public.items():
        if not ident(eid):
            continue
        verified = obj(obj(record).get("public_lb_verified"))
        if not verified and not obj(record).get("public_lb_pending"):
            continue
        ref = obj(obj(records.get(eid)).get("identity"))
        if verified.get("artifact_sha") and ref and verified["artifact_sha"] not in (ref.get("sha256"),ref.get("entry_sha256")):
            warnings.add("平台回执制品不匹配，未关联")
            continue
        if verified:
            proof = obj((confirmed or {}).get(str(verified.get("ref"))))
            if proof.get("status") == "failed":
                warnings.add("原回执与平台终态冲突，已排除")
                continue
            registered.pop(str(verified.get("ref")), None)
        elif str(obj(record.get("public_lb_pending")).get("ref")) in registered:
            continue
        events.append(event("platform", "completed" if verified else "pending", "PUBLIC_LB.json",
                            candidate(eid), verified.get("observed_at"), eval_id=eid, direction=direction,
                            score=number(verified.get("score")), metric="Public LB", version="本轮公开榜",
                            baseline=number(anchor.get("t0_verified_lb"))))
    for submission_ref, receipt in registered.items():
        eid = receipt["eval_id"]
        if not receipt.get("outbox"):
            if obj(final.get("artifact_sha256s")).get(eid) != receipt["artifact_sha"]:
                continue
            if eid in records and records[eid].get("identity") != obj(final.get("seats")).get(eid):
                warnings.add("封箱与评测制品不匹配，未关联")
                continue
        label = "轮内提交后续回执" if receipt.get("outbox") else "封箱制品提交"
        events.append(event("platform", "completed", f"Kaggle 公榜回执 #{submission_ref}", candidate(eid),
                            receipt["observed_at"], eval_id=eid, direction=direction, label=label,
                            score=receipt["public_score"], metric="Public LB", version="本轮公开榜",
                            baseline=number(anchor.get("t0_verified_lb"))))
    if obj(final.get("delivery")).get("delivery_ready") is True:
        events.append(event("activity", "completed", "封箱回执", at=final.get("sealed_at"),
                            label="交付就绪，未据此判定平台成绩"))
    for eid in obj(final.get("seats")):
        if ident(eid):
            events.append(event("activity", "completed", "封箱回执", candidate(eid), final.get("sealed_at"),
                                eval_id=eid, label="封箱记录"))
    if final and not final.get("seats"):
        events.append(event("activity", "completed", "封箱回执", at=final.get("sealed_at"), label="已封箱"))
    for a in row.get("_attempts", []):
        events.append(event("activity", a["status"], "启动台回执", at=a["at"], attempt=a["id"], label="启动尝试"))
    attempts = {a["id"] for a in row.get("_attempts", [])}
    attempts.update(e["attempt"] for e in events if e.get("attempt"))
    if len(attempts) == 1 and row.get("_attempts"):
        for e in events:
            e.setdefault("attempt", row["_attempts"][0]["id"])
    for phase, label in (("waiting_gpu","等待 GPU"),("queued","评测排队"),("running","评测执行")):
        n = number(obj(summary.get("eval_queue")).get(phase))
        if n and n>0 and row["status"]=="running":
            events.append(event("activity", phase, "队列快照", at=end, label=f"{label} · {n} 项"))
    if row["status"] in ("cancelled","paused","failed"):
        events.append(event("activity", row["status"], "运行状态", at=row["updated_at"], label="本轮状态"))
    if not events:
        warnings.add("未找到逐项实验回执")
    return events, usage, warnings


def jobs(rows, warnings, base=Path("/mnt/zt/local")):
    # Deployment-owned manifest only. No request-supplied paths or execution.
    for spec in rows:
        if not ident(spec.get("root")):
            continue
        events = []
        for step in spec["steps"]:
            if step.get("last_status"):
                events.append(event("activity", step["last_status"], "受信交接快照",
                                    ident(step.get("id")), step.get("as_of"), attempt=ident(step.get("attempt")),
                                    label="申请卡冲突，计算未启动" if step["last_status"]=="failed" else "等待资源"))
            if not step.get("receipt"):
                continue
            parts = step["receipt"].split("/")
            if not all(map(ident, parts)) or parts[-1] != "status.json":
                continue
            path = base/spec["root"]
            for part in parts:
                if path.is_symlink():
                    raise PermissionError
                path = path/part
            a = read(path, warnings, 16384)
            if not path.exists() and step.get("last_status") and (base/spec["root"]).is_dir():
                continue
            if not a or a.get("name") != step.get("name"):
                phase = "missing" if not path.exists() else "unknown"
                a = {}
            elif a.get("ended"):
                phase = "unknown"
                if number(a.get("exit")) is not None and number(a.get("docker_exit")) is not None:
                    phase = "completed" if a["exit"]==a["docker_exit"]==0 else "failed"
            elif a.get("started"):
                phase = "running" if (iso(a.get("deadline")) or "") > iso(time.time()) else "unknown"
            else:
                phase = "unknown"
            start, end = iso(a.get("started")), iso(a.get("ended"))
            usage = {}
            if start and end and end >= start:
                duration = datetime.fromisoformat(end[:-1])-datetime.fromisoformat(start[:-1])
                usage["elapsed_s"] = duration.total_seconds()
            events.append(event("activity", phase, "独立测量回执",
                                ident(step.get("id")), a.get("ended") or a.get("started"), attempt=ident(step.get("attempt")), resources=usage,
                                label="首次实际计算，独立测量" if step.get("first_compute") and start else "独立测量，未绑定科研轮"))
        if events:
            yield dict(line="kaggle", target=spec["target"], run_id=spec["run_id"], kind="job",
                       title="独立测量 · "+spec["run_id"], status=events[-1]["status"],
                       source="独立测量回执", updated_at=events[-1]["at"], _events=events)
