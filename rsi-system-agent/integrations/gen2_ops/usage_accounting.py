"""Read isolated session usage and reconcile it with a Host COST snapshot."""

from collections import Counter
from dataclasses import dataclass
from decimal import Decimal
import json
import math
from pathlib import Path

from ._host import identifier, locked, read_object, write_object

_TOKEN_FIELDS = ("input_tokens", "output_tokens", "cached_input_tokens",
                 "cache_write_input_tokens", "reasoning_output_tokens")
_EXTERNAL_PROTOCOLS = {"codex": {"codex_subscription"}, "pi": {"pi_isolated"}}


def _number(value: object) -> bool:
    return type(value) is int and value >= 0


def _tokens(raw: object) -> Counter | None:
    if not isinstance(raw, dict) or not all(_number(raw.get(k)) for k in _TOKEN_FIELDS[:2]):
        return None
    return Counter({key: raw[key] for key in _TOKEN_FIELDS if _number(raw.get(key))})


def _events(path: Path, stats: Counter):
    with path.open("rb") as stream:
        for line in stream:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except ValueError:
                stats["parse_errors"] += 1
                continue
            if isinstance(row, dict):
                yield row
            else:
                stats["parse_errors"] += 1


def _codex(path: Path, stats: Counter) -> tuple[str, Counter]:
    session = path.stem
    totals, watermark, deltas = Counter(), Counter(), Counter()
    samples = 0
    for row in _events(path, stats):
        payload = row.get("payload")
        if not isinstance(payload, dict):
            continue
        if row.get("type") == "session_meta":
            sid = payload.get("id") or payload.get("session_id")
            if isinstance(sid, str) and sid:
                session = sid
        elif row.get("type") == "token_usage_record":
            current = _tokens(payload.get("thread_token_usage"))
            if current:
                samples += _advance_watermark(current, watermark, totals)
        elif row.get("type") == "event_msg" and payload.get("type") == "token_count":
            info = payload.get("info")
            if not isinstance(info, dict):
                continue
            current = _tokens(info.get("total_token_usage"))
            if current:
                samples += _advance_watermark(current, watermark, totals)
            else:
                last = _tokens(info.get("last_token_usage"))
                if last and (last["input_tokens"] or last["output_tokens"]):
                    deltas.update(last)
                    deltas["model_calls"] += 1
    if samples:
        totals.update(watermark)
        totals["model_calls"] = samples
        return session, totals
    return session, deltas


def _advance_watermark(current: Counter, watermark: Counter, totals: Counter) -> int:
    if not (current["input_tokens"] or current["output_tokens"]):
        return 0
    # Codex can write token_usage_record and token_count for the same response.
    if any(current[k] < watermark[k] for k in _TOKEN_FIELDS[:2]):
        totals.update(watermark)
        watermark.clear()
    newer = any(current[k] > watermark[k] for k in _TOKEN_FIELDS[:2])
    for key, value in current.items():
        watermark[key] = max(watermark[key], value)
    return int(newer)


def _pi(paths: list[Path], stats: Counter) -> Counter:
    seen = set()
    totals = Counter()
    sessions = set()
    for path in paths:
        session = path.stem
        for index, row in enumerate(_events(path, stats)):
            if row.get("type") == "session" and isinstance(row.get("id"), str):
                session = row["id"]
            message = row.get("message")
            if row.get("type") != "message" or not isinstance(message, dict) or message.get("role") != "assistant":
                continue
            usage = message.get("usage")
            if not isinstance(usage, dict) or not all(_number(usage.get(k)) for k in ("input", "output")):
                stats["unmetered_messages"] += 1
                continue
            entry = row.get("id")
            stamp = row.get("timestamp")
            key = (entry, stamp) if isinstance(entry, str) and isinstance(stamp, str) else (session, index)
            if key in seen:
                continue
            seen.add(key)
            sessions.add(session)
            cached = usage.get("cacheRead")
            written = usage.get("cacheWrite")
            reasoning = usage.get("reasoning")
            cached = cached if _number(cached) else 0
            written = written if _number(written) else 0
            totals.update(input_tokens=usage["input"] + cached + written, output_tokens=usage["output"],
                          cached_input_tokens=cached, cache_write_input_tokens=written,
                          reasoning_output_tokens=reasoning if _number(reasoning) else 0,
                          model_calls=1)
            cost = usage.get("cost")
            if isinstance(cost, dict):
                amount = cost.get("total")
                if type(amount) in (int, float) and math.isfinite(amount) and amount >= 0:
                    field = "provider_reported" if cost.get("totalFromProvider") is True else "estimated"
                    totals[f"{field}_cost_usd"] += Decimal(str(amount))
    stats["sessions"] = len(sessions)
    return totals


@dataclass(frozen=True)
class UsageSource:
    source_id: str
    workspace: Path
    runner: str
    phase: str = "research"
    gateway_metered: bool = False
    ledger_owners: tuple[str, ...] = ()

    def __post_init__(self):
        identifier(self.source_id)
        if self.runner not in ("codex", "pi") or self.phase not in ("research", "post_round_u"):
            raise ValueError("Invalid isolated usage source runner or phase")


def scan_workspace(source: UsageSource) -> dict:
    """Inspect transcript counters for an explicit isolated workspace."""
    home = Path(source.workspace) / ".agent-home"
    stats, totals = Counter(), Counter()
    # Keep session roots confined to the declared workspace, including archive discovery.
    roots = ("sessions", "archived_sessions") if source.runner == "codex" else ("pi-sessions", "sessions")
    paths = []
    for name in roots:
        root = home / name
        if root.is_symlink() or home.is_symlink():
            continue
        pattern = "rollout-*.jsonl" if source.runner == "codex" else "*.jsonl"
        paths.extend(p for p in root.rglob(pattern) if p.is_file() and not p.is_symlink()
                     and (source.runner != "pi" or not p.name.startswith("rollout-")))
    stats["files"] = len(paths)
    paths.sort()

    if source.runner == "codex":
        sessions = {}
        for path in paths:
            sid, reading = _codex(path, stats)
            if not reading["model_calls"]:
                continue
            prior = sessions.get(sid, Counter())
            if (reading["input_tokens"] + reading["output_tokens"], reading["model_calls"]) > (
                prior["input_tokens"] + prior["output_tokens"], prior["model_calls"],
            ):
                sessions[sid] = reading
        for reading in sessions.values():
            totals.update(reading)
        stats["sessions"] = len(sessions)
    else:
        totals = _pi(paths, stats)

    return {
        "source_id": source.source_id, "runner": source.runner, "phase": source.phase,
        "gateway_metered": source.gateway_metered,
        "files": stats["files"], "sessions": stats["sessions"], "parse_errors": stats["parse_errors"],
        "unmetered_messages": stats["unmetered_messages"], "model_calls": totals["model_calls"],
        **{key: totals[key] for key in _TOKEN_FIELDS},
        **{key: float(totals[key]) if key in totals else None
           for key in ("provider_reported_cost_usd", "estimated_cost_usd")},
    }


def _reconcile(source: UsageSource, report: dict, requests: list[dict]) -> Counter:
    matching = [request for request in requests if request.get("owner") in source.ledger_owners]
    if source.gateway_metered:
        report["reconciliation"] = "covered_by_gateway" if matching else "gateway_ledger_missing"
        return Counter()
    if report["parse_errors"] or report["unmetered_messages"]:
        report["reconciliation"] = "incomplete_transcript"
        return Counter()
    if not report["model_calls"]:
        report["reconciliation"] = "no_usage_observed"
        return Counter()
    covered = Counter()
    for request in matching:
        protocol = request.get("protocol") or request.get("upstream")
        known = _tokens(request.get("usage"))
        if protocol not in _EXTERNAL_PROTOCOLS[source.runner] or known is None:
            report["reconciliation"] = "ledger_coverage_unresolved"
            return Counter()
        covered.update(known)
    observed = _tokens(report)
    if any(covered[key] > observed[key] for key in _TOKEN_FIELDS[:2]):
        report["reconciliation"] = "ledger_exceeds_transcript"
        return Counter()
    delta = observed - covered
    report["reconciliation"] = "backfilled" if any(delta[key] for key in _TOKEN_FIELDS[:2]) else "already_recorded"
    return delta


def reconcile_cost(cost: dict, sources: list[UsageSource]) -> dict:
    """Build a unified reporting snapshot and preserve the original ledger rows."""
    requests = cost.get("requests", [])
    if not isinstance(requests, list) or any(not isinstance(row, dict) for row in requests):
        raise ValueError("Invalid Host COST requests")
    if cost.get("view_only") is True:
        raise ValueError("Use the full Host COST ledger for reconciliation")
    original = cost.get("isolated_usage", {}).get("original_tokens", cost)
    baseline = {key: original.get(key) for key in _TOKEN_FIELDS[:2]}
    if any(value is not None and not _number(value) for value in baseline.values()):
        raise ValueError("Invalid Host COST token totals")
    ids, workspaces, used_owners = set(), set(), set()
    delta, by_phase, reports = Counter(), {}, []
    for source in sources:
        workspace = (Path(source.workspace).resolve(), source.runner)
        owners = set(source.ledger_owners)
        if source.source_id in ids or workspace in workspaces or used_owners & owners:
            raise ValueError("Usage source, workspace, and covered ledger owners must be unique")
        ids.add(source.source_id)
        workspaces.add(workspace)
        used_owners.update(owners)
        report = scan_workspace(source)
        added = _reconcile(source, report, requests)
        report["added_tokens"] = {key: added[key] for key in _TOKEN_FIELDS[:2]}
        delta.update(added)
        phase = by_phase.setdefault(source.phase, Counter())
        phase.update({key: report[key] for key in (*_TOKEN_FIELDS, "model_calls")})
        reports.append(report)

    merged = dict(cost)
    for key, original_count in baseline.items():
        merged[key] = (original_count or 0) + delta[key] if original_count is not None or delta[key] else None
    merged["isolated_usage"] = {
        "schema_version": 1, "original_tokens": baseline,
        "added_tokens": {key: delta[key] for key in _TOKEN_FIELDS[:2]},
        "observed_by_phase": {key: dict(value) for key, value in by_phase.items()},
        "sources": reports,
    }
    return merged


def write_backfill(cost_path: Path, target: Path, sources: list[UsageSource]) -> dict:
    """Write the unified ledger to a separate reporting path."""
    cost_path, target = Path(cost_path), Path(target)
    if cost_path.resolve() == target.resolve():
        raise ValueError("Backfill needs a separate reporting path")
    with locked(target.with_name(f".{target.name}.lock")):
        merged = reconcile_cost(read_object(cost_path, "COST ledger"), sources)
        write_object(target, merged)
    return merged
