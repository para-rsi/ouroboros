"""Isolated experiment index backed by canonical Gen 2 and Gen 1 archive sources."""
import json
import os
import threading
import time
from pathlib import Path

from board import experiment_darvin
from board.benchmarks import canonical_comp_slug, cross_gen_run_rank
from board.experiment_records import (
    benchmark, event, gen2, ident, iso, jobs, legacy, number, obj, read, status,
)
from board.gen1_archive import open_gen1_archive
from board.gen2 import (
    load_gen2_runs,
    resolve_gen2_experiment_status as _phase,
    resolve_verified_gen2_private_dir,
)
from board.owned_submissions import confirmed_receipts, document, platform_records


def _resolve_roots(raw_roots):
    out = []
    for raw in raw_roots or ():
        if not raw:
            continue
        p = Path(raw)
        try:
            out.append(p.resolve())
        except OSError:
            out.append(p)
    return out


def _canon_key(line, target, rid):
    return line, (canonical_comp_slug(target) if line == "kaggle" else target), rid


def _project_gen2_runs(config, gen2_runs):
    resolved_roots = _resolve_roots(config.gen2_roots)
    seen_paths = set()
    for run in gen2_runs or ():
        if not isinstance(run, dict) or not isinstance(run.get("run_dir"), str) or not run["run_dir"]:
            continue
        path = Path(run["run_dir"])
        if path in seen_paths or path.is_symlink() or ".." in path.parts or path.name.endswith(".meta"):
            continue
        if resolved_roots and not any(path.is_relative_to(r) for r in resolved_roots):
            continue
        if {"darvin-rsi", "rsi-research"}.intersection(path.parts):
            continue
        inferred_line = str(run.get("line") or "kaggle").strip().lower()
        if inferred_line == "darvin":
            continue
        rid, target = ident(run.get("run_id")), ident(run.get("competition"))
        if not rid or not target or (target == "gen2" and not (path / "RUN_MANIFEST.json").is_file()):
            continue
        if inferred_line != "kaggle" and run.get("task") not in (None, "", "kaggle", "traffic", target):
            continue
        seen_paths.add(path)
        priv_dir, state = resolve_verified_gen2_private_dir(path, rid, config.gen2_state_dir)
        yield dict(
            line="kaggle" if inferred_line == "kaggle" else "bench",
            target=target, run_id=rid, updated_at=iso(run.get("updated_at")),
            status=run.get("experiment_status") or _phase(run, state),
            source="运行清单", _path=path, _host=(priv_dir / "host") if priv_dir else None, _state=state,
            _rank=cross_gen_run_rank(run.get("updated_at"), is_gen2=True),
        )


def _archives(config, warnings, *, store=None):
    if config.egguo_registry_path:
        for key in obj(read(config.egguo_registry_path, warnings).get("competitions")):
            if ident(key):
                yield dict(line="kaggle", target=key)

    archive_reader, gen1_runs, discovered_map = None, [], {}
    if store is not None and hasattr(store, "get_gen1_runs_for_experiments"):
        gen1_runs, discovered_map, archive_reader = store.get_gen1_runs_for_experiments()
    elif config.gen1_archive_path:
        archive_reader = open_gen1_archive(config.gen1_archive_path)
        if archive_reader.frozen:
            gen1_runs, discovered_map = archive_reader.runs, archive_reader.discovered_by_id
    if archive_reader is not None:
        warnings.update(archive_reader.warnings)

    allowed_roots = _resolve_roots(config.roots)
    paths = {}
    for rid, disc in discovered_map.items():
        path = Path(disc.run_dir)
        if ".." in path.parts or path.is_symlink():
            continue
        if allowed_roots:
            try:
                resolved = path.resolve()
            except OSError:
                resolved = path
            if not any(path.is_relative_to(r) or resolved.is_relative_to(r) for r in allowed_roots):
                continue
        paths[rid] = path

    frozen = bool(archive_reader is not None and archive_reader.frozen)
    src = "第一代归档" if frozen else "第一代兼容扫描"
    for a in gen1_runs:
        if not isinstance(a, dict) or not a.get("competition") or not a.get("run_id"):
            continue
        yield dict(
            line="bench" if a.get("is_mlebench") else "kaggle", target=a["competition"],
            run_id=a["run_id"], kind="archive", updated_at=iso(a.get("last_activity_epoch")),
            status=status(a.get("effective_status")), source=src, _data=a,
            _path=paths.get(a["run_id"]), _archive_reader=archive_reader if frozen else None,
            _rank=cross_gen_run_rank(a.get("last_activity_epoch"), a.get("started_epoch"), is_gen2=False),
        )

    if config.bench_ledger_path:
        for i, a in enumerate(read(config.bench_ledger_path, warnings, 16777216, lines=True), 1):
            if not a:
                continue
            target = ident(a.get("task")) or "bench-other"
            campaign = ident(a.get("campaign_id")) or "bench"
            yield dict(
                line="bench", target=target, run_id=f"{campaign}-row-{i}",
                status=status(a.get("controller_status")), kind="archive",
                updated_at=iso(str(a.get("date")) + "T00:00:00Z"),
                source="Bench 汇总账本（日）", _data=a,
            )


def _public(row):
    return {k: row[k] for k in ("line", "target", "title", "run_id", "kind", "updated_at", "status", "source")}


def _index(config, store=None):
    records, by_canonical, targets, warnings = {}, {}, {}, set()
    for label, roots in (("运行", config.gen2_roots), ("历史", config.roots), ("Darvin", config.darvin_runs_dirs)):
        for root in roots:
            if not os.path.isdir(root):
                warnings.add(label + "根目录缺失或不可达，列表可能不完整")
            elif not os.access(root, os.R_OK | os.X_OK):
                warnings.add(label + "根目录无权访问，列表可能不完整")
    for label, path in (("归档", config.gen1_archive_path), ("注册表", config.egguo_registry_path),
                        ("Bench", config.bench_ledger_path)):
        if path and not os.access(path, os.R_OK):
            warnings.add(label + "索引缺失或不可读")

    def add(row):
        line, target = row["line"], ident(row["target"])
        if not target:
            warnings.add("部分标识不合规，已略过")
            return
        rid = ident(row.get("run_id"))
        if not rid:
            targets.setdefault((line, target), dict(line=line, target=target,
                               title=row.get("title") if line == "darvin" else target, count=0))
            if row.get("run_id"):
                warnings.add("部分运行标识不合规，已略过")
            return
        key, ckey = (line, target, rid), _canon_key(line, target, rid)
        prev = by_canonical.get(ckey)
        if prev is not None:
            new_rank, old_rank = row.get("_rank"), prev.get("_rank")
            if not (new_rank is not None and old_rank is not None and new_rank >= old_rank):
                return
            records.pop((prev["line"], prev["target"], prev["run_id"]), None)
        row.setdefault("kind", "run")
        row.setdefault("title", target)
        row["updated_at"] = iso(row.get("updated_at"))
        records[key] = by_canonical[ckey] = row

    try:
        gen2_runs = (
            store.get_gen2_runs_snapshot()
            if store is not None and hasattr(store, "get_gen2_runs_snapshot")
            else load_gen2_runs([str(r) for r in (config.gen2_roots or ()) if r], state_dir=config.gen2_state_dir)
        )
        for row in _project_gen2_runs(config, gen2_runs):
            add(row)
    except (KeyError, ValueError, TypeError, OSError, AttributeError):
        warnings.add("部分运行索引不可读")

    try:
        for row in _archives(config, warnings, store=store):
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
            target, rid = str(a.get("target_id")).removeprefix("kaggle:"), ident(a.get("run_id"))
            if not rid or not ident(target):
                continue
            ckey = _canon_key("kaggle", target, rid)
            if ckey not in by_canonical:
                add(dict(line="kaggle", target=target, run_id=rid, status="missing",
                         updated_at=iso(a.get("created_at")), source="启动台回执", _events=[]))
            existing = by_canonical.get(ckey)
            if existing is None:
                continue
            attempt = dict(id=a["attempt_id"], status=status(a.get("status")), at=a.get("created_at"))
            existing.setdefault("_attempts", []).append(attempt)
            if "_events" in existing:
                existing["_events"].append(event("activity", attempt["status"], "启动台回执",
                    at=attempt["at"], attempt=attempt["id"], label="启动尝试"))
    try:
        specs = json.loads((Path(__file__).parent.parent / "config/experiment_jobs.json").read_bytes())
        for row in jobs(specs, warnings):
            add(row)
    except (KeyError, ValueError, TypeError, OSError):
        warnings.add("独立测量索引不可读")

    for receipt in confirmed_receipts(config):
        target = receipt["competition"]
        if "run_id" in receipt:
            row = by_canonical.get(_canon_key("kaggle", target, receipt["run_id"]))
            if row and row.get("_host"):
                row.setdefault("_registered", []).append(receipt)
            continue
        at = receipt["observed_at"]
        add(dict(line="kaggle", target=target, run_id="submission-" + receipt["submission_ref"],
                 title="独立平台提交 · " + target, kind="job", status="completed", updated_at=at,
                 source="Kaggle 公榜回执", _events=[
                     event("platform", "completed", "Kaggle 公榜回执", at=at,
                           label="独立提交，未绑定科研轮", score=receipt["public_score"], metric="Public LB")]))
    for row in records.values():
        entry = targets.setdefault(
            (row["line"], row["target"]),
            dict(
                line=row["line"],
                target=row["target"],
                title=row.get("title") if row["line"] == "darvin" else row["target"],
                count=0,
            ),
        )
        entry["count"] += 1
    ordered = [_public(records[k]) for k in sorted(records)]
    ordered.sort(key=lambda x: x["updated_at"] or "", reverse=True)
    return records, [targets[k] for k in sorted(targets)], ordered, sorted(warnings)


def curves(events):
    for e in events:
        e["at"] = iso(e.get("at"))
    events.sort(key=lambda e: (not e["at"], e["at"] or ""))
    series, best = {}, {}
    for e in events:
        key = tuple(e.get(k) for k in ("stage", "metric", "version", "direction", "baseline", "scale_id", "n", "attempt"))
        value, base = number(e.get("score")), number(e.get("baseline"))
        if (e["stage"] == "activity" or not all(key[:3]) or key[3] not in ("max", "min")
                or value is None or e.get("status") not in ("completed", "delivered")):
            continue
        sign = 1 if key[3] == "max" else -1
        e["series"] = series.setdefault(key, f"s{len(series)+1}")
        if base is not None:
            e["delta"] = sign * (value - base)
        if not e["at"]:
            continue
        previous = best.get(key)
        if base is not None and (previous is None or sign * (base - previous) > 0):
            previous = base
        if previous is not None and sign * (value - previous) > 0:
            e["gain"] = sign * (value - previous)
        if key not in best or sign * (value - best[key]) > 0:
            best[key] = value
        e["best"] = best[key]


def _detail(config, row):
    if row["line"] == "kaggle":
        cache = document(config.benchmark_cache_path) if config.benchmark_cache_path else {}
        proofs = platform_records(obj(obj(cache.get("standings")).get(row["target"])))
    else:
        proofs = None
    if "_events" in row:
        events, usage = [dict(e) for e in row["_events"]], {}
        warnings = set() if row["source"] == "Kaggle 公榜回执" else (
            {"独立测量，名称中的数字仅标识起点。运行状态取自最近回执。"} if row["kind"] == "job" else {"无运行记录"}
        )
    elif row["line"] == "darvin":
        d = experiment_darvin.detail(config, row["target"], row["run_id"])
        events, usage, warnings = d["events"], d.get("resources", {}), d.get("warnings", [])
    elif "_state" in row:
        row_for_detail = dict(row)
        if "_created" not in row_for_detail and row_for_detail.get("_path"):
            row_for_detail["_created"] = number(read(row_for_detail["_path"] / "RUN_MANIFEST.json", set()).get("created_at"))
        events, usage, warnings = gen2(row_for_detail, proofs)
    elif "_path" in row:
        events, usage, warnings = legacy(row, proofs)
    else:
        events, usage, warnings = benchmark(row)
    curves(events)
    return dict(run=_public(row), events=events, resources=usage, warnings=sorted(warnings))


class ExperimentIndex:
    def __init__(self, store=None):
        self.store = store
        self.lock = threading.Lock()
        self.snapshot = None
        self.expires = 0
        self._store_gen2_gen = -1

    def query(self, config, detail, params):
        keys = ("line", "target", "run_id")
        allowed = set(keys) if detail else {*keys, "status", "q", "offset", "limit"}
        if set(params) - allowed or any(len(v) != 1 or len(v[0]) > 200 for v in params.values()):
            return 400, {"error": "查询参数无效"}
        args = {k: v[0] for k, v in params.items()}
        if any(k in args and not ident(args[k]) for k in keys) or (detail and set(args) != set(keys)):
            return 400, {"error": "请指定业务线、赛题和运行编号"}
        try:
            offset, limit = int(args.get("offset", 0)), int(args.get("limit", 100))
            if offset < 0 or not 1 <= limit <= 500:
                raise ValueError
        except ValueError:
            return 400, {"error": "分页范围无效"}
        try:
            with self.lock:
                store_gen = self.store.get_gen2_generation() if self.store is not None and hasattr(self.store, "get_gen2_generation") else None
                if time.monotonic() >= self.expires or (store_gen is not None and store_gen != self._store_gen2_gen):
                    try:
                        self.snapshot = _index(config, self.store) if self.store is not None else _index(config)
                        if store_gen is not None:
                            self._store_gen2_gen = self.store.get_gen2_generation()
                    except (OSError, TypeError, ValueError, KeyError):
                        if self.snapshot is None:
                            raise
                        records, targets, rows, _ = self.snapshot
                        self.snapshot = records, targets, rows, ["索引刷新失败，显示上次快照"]
                    self.expires = time.monotonic() + (float(getattr(config, "disk_ttl_seconds", 30) or 30) if self.store is not None else 30.0)
                records, targets, rows, warnings = self.snapshot
            if detail:
                row = records.get(tuple(args[k] for k in keys))
                if not row and args["line"] == "kaggle":
                    canon = canonical_comp_slug(args["target"])
                    row = next((v for (rl, rt, rr), v in records.items() if rl == "kaggle" and rr == args["run_id"] and canonical_comp_slug(rt) == canon), None)
                if not row:
                    return 404, {"error": "找不到该轮记录"}
                result = _detail(config, row)
                if "索引刷新失败，显示上次快照" in warnings:
                    result["warnings"].extend(warnings)
                return 200, result
            q = args.get("q", "").casefold()
            hits = [r for r in rows if all(r[k] == args[k] for k in (*keys, "status") if k in args)
                    and (not q or any(q in r[k].casefold() for k in ("title", "target", "run_id")))]
            return 200, dict(items=hits[offset:offset + limit], total=len(hits), targets=targets, warnings=warnings)
        except Exception:
            return 503, {"error": "实验记录暂不可读"}
