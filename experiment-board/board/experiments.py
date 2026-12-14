"""Isolated experiment index. No Board refresh locks, subprocesses or writes."""
import json
import os
import threading
import time
from pathlib import Path

from board import experiment_darvin
from board.owned_submissions import confirmed_receipts, document, platform_records
from board.experiment_records import (
    benchmark, children, event, gen2, ident, iso, jobs, legacy, number, obj, read, status,
)


def _phase(summary, state):
    phase = state.get("phase")
    stop = state.get("research_stop")
    if stop == "subscription_pause":
        return "paused"
    if stop == "owner_stop_requested":
        return "cancelled"
    if stop in ("native_crashed","auth_hard_error","route_mismatch","control_tunnel_lost",
                "gpu16_reboot_orphan_cleaned","box_start_or_watch_RuntimeError"):
        return "failed"
    if phase in ("sealed","fault"):
        return status(phase)
    if state.get("writer_exited_at") or state.get("box_stopped"):
        return "failed"
    raw = summary.get("phase")
    if raw in ("research","starting","submission","waiting_for_quota","running"):
        if time.time() - (number(summary.get("heartbeat")) or 0) > 300:
            return "unknown"
        return "paused" if raw == "waiting_for_quota" else "running"
    return status(raw)


def _runs(config, warnings):
    roots = [Path(p) for p in config.gen2_roots]
    paths = set()
    for root in roots:
        for group in children(root, warnings, "rsi-competition-*") + [root]:
            pattern = "gen2-*" if group == root and not group.name.startswith("rsi-competition-") else "*"
            paths.update(f for f in children(group, warnings, pattern)
                         if not f.name.endswith(".meta") and (f/"RUN_MANIFEST.json").is_file())
    if config.gen2_state_dir:
        for entry in children(config.gen2_state_dir, warnings):
            if entry.name.startswith("_") or not ident(entry.name):
                continue
            s = read(entry/"RUN.json", warnings)
            p = Path(str(s.get("run_path") or ""))
            if (p.name == entry.name and ".." not in p.parts and
                    any(p.is_relative_to(r) for r in roots) and
                    not {"darvin-rsi","rsi-research"}.intersection(p.parts) and not p.is_symlink()):
                paths.add(p)
    for path in sorted(paths):
        a = read(path/"RUN_MANIFEST.json", warnings)
        rid, target = ident(a.get("run_id")), ident(a.get("competition"))
        if not target or rid != path.name or a.get("task") not in ("kaggle","traffic"):
            continue
        state, host = {}, None
        if config.gen2_state_dir:
            folder = config.gen2_state_dir/rid
            if not folder.is_symlink():
                state = read(folder/"RUN.json", warnings)
                if state.get("run_path") == str(path) and state.get("run_id") == rid:
                    host = folder/"host"
                else:
                    state = {}
        b = read(path/"BOARD_SUMMARY.json", warnings)
        if b.get("run_id") != rid:
            b = {}
        yield dict(line="kaggle" if a["task"]=="kaggle" else "bench", target=target, run_id=rid,
                   updated_at=iso(b.get("heartbeat")) or iso(a.get("created_at")),
                   status=_phase(b, state), source="运行清单", _path=path, _host=host, _state=state, _created=number(a.get("created_at")))


def _archives(config, warnings):
    if config.egguo_registry_path:
        for key in obj(read(config.egguo_registry_path, warnings).get("competitions")):
            if ident(key):
                yield dict(line="kaggle", target=key)
    if config.gen1_archive_path:
        archive = read(config.gen1_archive_path, warnings, 16777216)
        paths = {}
        for d in archive.get("discovered", []):
            path = Path(d["run_dir"])
            if ".." not in path.parts and any(path.is_relative_to(p) for p in config.roots) and not path.is_symlink():
                paths[d["run_id"]] = path
        for a in archive.get("runs", []):
            yield dict(line="bench" if a.get("is_mlebench") else "kaggle", target=a["competition"],
                       run_id=a["run_id"], kind="archive", updated_at=iso(a.get("last_activity_epoch")),
                       status=status(a.get("effective_status")), source="第一代归档",
                       _data=a, _path=paths.get(a["run_id"]))
    if config.bench_ledger_path:
        for i, a in enumerate(read(config.bench_ledger_path, warnings, 16777216, lines=True), 1):
            if not a:
                continue
            target = ident(a.get("task")) or "bench-other"
            campaign = ident(a.get("campaign_id")) or "bench"
            date = iso(str(a.get("date"))+"T00:00:00Z")
            yield dict(line="bench", target=target, run_id=f"{campaign}-row-{i}",
                       status=status(a.get("controller_status")), kind="archive",
                       updated_at=date, source="Bench 汇总账本（日）", _data=a)


def _public(row):
    return {k:row[k] for k in ("line","target","title","run_id","kind","updated_at","status","source")}


def _index(config):
    records, targets, warnings = {}, {}, set()
    for label, roots in (("运行", config.gen2_roots), ("历史", config.roots), ("Darvin", config.darvin_runs_dirs)):
        for root in roots:
            if not os.path.isdir(root):
                warnings.add(label+"根目录缺失或不可达，列表可能不完整")
            elif not os.access(root, os.R_OK | os.X_OK):
                warnings.add(label+"根目录无权访问，列表可能不完整")
    for label, path in (("归档",config.gen1_archive_path), ("注册表",config.egguo_registry_path),
                        ("Bench",config.bench_ledger_path)):
        if path and not os.access(path, os.R_OK):
            warnings.add(label+"索引缺失或不可读")
    def add(row):
        line, target = row["line"], ident(row["target"])
        if not target:
            warnings.add("部分标识不合规，已略过")
            return
        entry = targets.setdefault((line,target), dict(line=line, target=target,
                                   title=row.get("title") if line=="darvin" else target, count=0))
        rid = ident(row.get("run_id"))
        if not rid:
            if row.get("run_id"):
                warnings.add("部分运行标识不合规，已略过")
            return
        key = line, target, rid
        if key in records:
            return
        entry["count"] += 1
        row.setdefault("kind","run")
        row.setdefault("title",target)
        row["updated_at"] = iso(row.get("updated_at"))
        records[key] = row

    for loader in (_runs, _archives):
        try:
            for row in loader(config, warnings):
                add(row)
        except (KeyError, ValueError, TypeError, OSError, AttributeError):
            warnings.add("部分运行索引不可读")
    try:
        for row in experiment_darvin.index(config):
            add(row)
    except Exception:
        warnings.add("Darvin 索引暂不可用")
    if config.launcher_jobs_path:
        for a in read(config.launcher_jobs_path, warnings).get("jobs") or []:
            a = obj(a)
            if a.get("line") != "kaggle" or not ident(a.get("attempt_id")):
                continue
            target = str(a.get("target_id")).removeprefix("kaggle:")
            key = "kaggle", target, ident(a.get("run_id"))
            if not key[-1] or not ident(target):
                continue
            if key not in records:
                add(dict(line="kaggle", target=target, run_id=key[-1], status="missing",
                         updated_at=iso(a.get("created_at")), source="启动台回执", _events=[]))
            attempt = dict(id=a["attempt_id"], status=status(a.get("status")), at=a.get("created_at"))
            records[key].setdefault("_attempts", []).append(attempt)
            if "_events" in records[key]:
                records[key]["_events"].append(event("activity", attempt["status"], "启动台回执",
                    at=attempt["at"], attempt=attempt["id"], label="启动尝试"))
    try:
        specs = json.loads((Path(__file__).parent.parent/"config/experiment_jobs.json").read_bytes())
        for row in jobs(specs, warnings):
            add(row)
    except (KeyError, ValueError, TypeError, OSError):
        warnings.add("独立测量索引不可读")
    for receipt in confirmed_receipts(config):
        target = receipt["competition"]
        if "run_id" in receipt:
            row = records.get(("kaggle", target, receipt["run_id"]))
            if row and row.get("_host"):
                row.setdefault("_registered", []).append(receipt)
            continue
        # A submission without an attested run is its own record, never a parent run.
        at = receipt["observed_at"]
        add(dict(line="kaggle", target=target, run_id="submission-"+receipt["submission_ref"],
                 title="独立平台提交 · "+target, kind="job", status="completed", updated_at=at,
                 source="Kaggle 公榜回执", _events=[
                     event("platform", "completed", "Kaggle 公榜回执", at=at,
                           label="独立提交，未绑定科研轮", score=receipt["public_score"], metric="Public LB")]))
    ordered = [_public(records[k]) for k in sorted(records)]
    ordered.sort(key=lambda x:x["updated_at"] or "", reverse=True)
    return records, [targets[k] for k in sorted(targets)], ordered, sorted(warnings)


def curves(events):
    for e in events:
        e["at"] = iso(e.get("at"))
    events.sort(key=lambda e:(not e["at"], e["at"] or ""))
    series, best = {}, {}
    for e in events:
        key = tuple(e.get(k) for k in ("stage","metric","version","direction","baseline","scale_id","n","attempt"))
        value, base = number(e.get("score")), number(e.get("baseline"))
        if (e["stage"]=="activity" or not all(key[:3]) or key[3] not in ("max","min")
                or value is None or e.get("status") not in ("completed","delivered")):
            continue
        sign = 1 if key[3]=="max" else -1
        e["series"] = series.setdefault(key, f"s{len(series)+1}")
        if base is not None:
            e["delta"] = sign*(value-base)
        if not e["at"]:
            continue
        # Keep best candidate-only. With no baseline, gain is within candidates only.
        previous = best.get(key)
        if base is not None and (previous is None or sign*(base-previous)>0):
            previous = base
        if previous is not None and sign*(value-previous)>0:
            e["gain"] = sign*(value-previous)
        if key not in best or sign*(value-best[key])>0:
            best[key] = value
        e["best"] = best[key]


def _detail(config, row):
    if row["line"] == "kaggle":
        cache = document(config.benchmark_cache_path) if config.benchmark_cache_path else {}
        standing = obj(obj(cache.get("standings")).get(row["target"]))
        proofs = platform_records(standing)
    else:
        proofs = None
    if "_events" in row:
        events, usage = [dict(e) for e in row["_events"]], {}
        warnings = {"独立测量，名称中的数字仅标识起点。运行状态取自最近回执。"} if row["kind"]=="job" else {"无运行记录"}
        if row["source"] == "Kaggle 公榜回执":
            warnings = set()
    elif row["line"]=="darvin":
        d = experiment_darvin.detail(config, row["target"], row["run_id"])
        events, usage, warnings = d["events"], d.get("resources", {}), d.get("warnings", [])
    elif "_state" in row:
        events, usage, warnings = gen2(row, proofs)
    elif "_path" in row:
        events, usage, warnings = legacy(row, proofs)
    else:
        events, usage, warnings = benchmark(row)
    curves(events)
    return dict(run=_public(row), events=events, resources=usage, warnings=sorted(warnings))


class ExperimentIndex:
    def __init__(self):
        self.lock = threading.Lock()
        self.snapshot = None
        self.expires = 0

    def query(self, config, detail, params):
        keys = ("line","target","run_id")
        allowed = set(keys) if detail else {*keys,"status","q","offset","limit"}
        if set(params)-allowed or any(len(v)!=1 or len(v[0])>200 for v in params.values()):
            return 400, {"error":"查询参数无效"}
        args = {k:v[0] for k,v in params.items()}
        if any(k in args and not ident(args[k]) for k in keys) or (detail and set(args)!=set(keys)):
            return 400, {"error":"请指定业务线、赛题和运行编号"}
        try:
            offset, limit = int(args.get("offset",0)), int(args.get("limit",100))
            if offset<0 or not 1<=limit<=500:
                raise ValueError
        except ValueError:
            return 400, {"error":"分页范围无效"}
        try:
            with self.lock:
                if time.monotonic() >= self.expires:
                    try:
                        self.snapshot = _index(config)
                    except (OSError, TypeError, ValueError, KeyError):
                        if self.snapshot is None:
                            raise
                        records, targets, rows, _ = self.snapshot
                        self.snapshot = records, targets, rows, ["索引刷新失败，显示上次快照"]
                    self.expires = time.monotonic()+30
                records, targets, rows, warnings = self.snapshot
            if detail:
                row = records.get(tuple(args[k] for k in keys))
                if not row:
                    return 404, {"error":"找不到该轮记录"}
                result = _detail(config, row)
                if "索引刷新失败，显示上次快照" in warnings:
                    result["warnings"].extend(warnings)
                return 200, result
            q = args.get("q","").casefold()
            hits = [r for r in rows if all(r[k]==args[k] for k in (*keys,"status") if k in args)
                    and (not q or any(q in r[k].casefold() for k in ("title","target","run_id")))]
            return 200, dict(items=hits[offset:offset+limit], total=len(hits), targets=targets, warnings=warnings)
        except Exception:
            return 503, {"error":"实验记录暂不可读"}
