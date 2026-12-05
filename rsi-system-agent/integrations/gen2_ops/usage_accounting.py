"""Read isolated session usage and reconcile it with a Host COST snapshot."""

from collections import Counter, deque
from dataclasses import dataclass
from decimal import Decimal
import json
import math
from pathlib import Path

from ._host import identifier, locked, read_object, write_object

_TOKEN_FIELDS = ("input_tokens", "output_tokens", "cached_input_tokens",
                 "cache_write_input_tokens", "reasoning_output_tokens")
_EXTERNAL_PROTOCOLS = {"codex": "codex_subscription", "pi": "pi_isolated"}
_GATEWAY_PROTOCOLS = {"responses", "anthropic-messages"}
_RELAY_PROTOCOLS = {"/v1/responses": "responses", "/v1/chat/completions": "chat-completions",
                    "/v1/messages": "anthropic-messages"}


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
    totals, watermark, tail = Counter(), Counter(), deque()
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
                _advance_watermark(current, watermark, totals, tail)
        elif row.get("type") == "event_msg" and payload.get("type") == "token_count":
            info = payload.get("info")
            if not isinstance(info, dict):
                continue
            current = _tokens(info.get("total_token_usage"))
            if current:
                _advance_watermark(current, watermark, totals, tail)
            else:
                last = _tokens(info.get("last_token_usage"))
                if last and (last["input_tokens"] or last["output_tokens"]):
                    tail.append(last)
    totals.update(watermark)
    _add_tail(totals, tail)
    return session, totals


def _add_tail(totals: Counter, tail: deque) -> None:
    totals["model_calls"] += len(tail)
    while tail:
        totals.update(tail.popleft())


def _advance_watermark(current: Counter, watermark: Counter, totals: Counter, tail: deque) -> None:
    if not (current["input_tokens"] or current["output_tokens"]):
        return
    # Codex can write token_usage_record and token_count for the same response.
    if any(current[k] < watermark[k] for k in _TOKEN_FIELDS[:2]):
        totals.update(watermark)
        _add_tail(totals, tail)
        watermark.clear()
    advance = current - watermark
    while tail and all(tail[0][key] <= advance[key] for key in _TOKEN_FIELDS[:2]):
        advance.subtract(tail.popleft())
        totals["model_calls"] += 1
    if any(advance[key] > 0 for key in _TOKEN_FIELDS[:2]):
        totals["model_calls"] += 1
    for key, value in current.items():
        watermark[key] = max(watermark[key], value)


def _pi(paths: list[Path], stats: Counter) -> dict[str, Counter]:
    seen = set()
    sessions = {}
    for path in paths:
        session = path.stem
        for index, row in enumerate(_events(path, stats)):
            if row.get("type") == "session" and isinstance(row.get("id"), str):
                session = row["id"]
            message = row.get("message")
            if row.get("type") == "usage":  # Pi 1.8.0 appendUsage entries have their own model attribution.
                usage = row.get("usage")
            elif row.get("type") == "message" and isinstance(message, dict) and message.get("role") == "assistant":
                usage = message.get("usage")
            else:
                continue
            if not isinstance(usage, dict) or not all(_number(usage.get(k)) for k in ("input", "output")):
                stats["unmetered_messages"] += 1
                continue
            entry = row.get("id")
            stamp = row.get("timestamp")
            key = (session, entry, stamp) if isinstance(entry, str) and isinstance(stamp, str) else (session, index)
            if key in seen:
                continue
            seen.add(key)
            totals = sessions.setdefault(session, Counter())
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
    return sessions


@dataclass(frozen=True)
class UsageSource:
    source_id: str
    workspace: Path
    runner: str
    phase: str = "research"
    gateway_metered: bool = False
    ledger_owners: tuple[str, ...] = ()
    native_root: Path | None = None

    def __post_init__(self):
        identifier(self.source_id)
        if self.runner not in ("codex", "pi") or self.phase not in ("research", "post_round_u"):
            raise ValueError("Invalid isolated usage source runner or phase")
        if any(not isinstance(owner, str) or not owner for owner in self.ledger_owners):
            raise ValueError("Expected Host ledger owner names")


def _scan_workspace(source: UsageSource) -> tuple[dict, dict[str, Counter]]:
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
    else:
        sessions = _pi(paths, stats)
    for reading in sessions.values():
        totals.update(reading)

    return {
        "source_id": source.source_id, "runner": source.runner, "phase": source.phase,
        "gateway_metered": source.gateway_metered,
        "files": stats["files"], "sessions": len(sessions), "parse_errors": stats["parse_errors"],
        "unmetered_messages": stats["unmetered_messages"], "model_calls": totals["model_calls"],
        **{key: totals[key] for key in _TOKEN_FIELDS},
        **{key: float(totals[key]) if key in totals else None
           for key in ("provider_reported_cost_usd", "estimated_cost_usd")},
    }, sessions


def scan_workspace(source: UsageSource) -> dict:
    """Inspect transcript counters for an explicit isolated workspace."""
    report, _ = _scan_workspace(source)
    return report


def _route(runner: str, request: dict) -> str | None:
    protocol = request.get("protocol", request.get("upstream"))
    if not isinstance(protocol, str):
        return None
    if protocol == _EXTERNAL_PROTOCOLS[runner]:
        return "external"
    if protocol in _GATEWAY_PROTOCOLS:
        return "gateway"
    return None


@dataclass(frozen=True)
class _Invocation:
    number: int
    session: str | None
    route: str | None


def _native_invocations(source: UsageSource) -> dict[str, list[_Invocation]]:
    root = Path(source.native_root).resolve()
    workspace = Path(source.workspace).resolve()
    owners = {}
    for path in (*root.glob("*/SPEC.json"), *root.glob("*/round-*/SPEC.json")):
        if not path.resolve().is_relative_to(root):
            continue
        try:
            spec = read_object(path, "native invocation spec")
        except ValueError:
            continue
        owner = path.relative_to(root).parts[0]
        work = spec.get("workspace")
        if spec.get("owner") != owner or not isinstance(work, str) or Path(work).resolve() != workspace:
            continue
        number = 1
        if path.parent != root / owner:
            suffix = path.parent.name.removeprefix("round-")
            if not suffix.isdecimal():
                continue
            number = int(suffix)
        session = None
        auth = spec.get("auth_mode")
        for filename, field in (("EXIT.json", "session_id"), ("NATIVE_SESSION.json", "actual_session")):
            try:
                receipt = read_object(path.with_name(filename), "native session receipt")
            except ValueError:
                continue
            if receipt.get("auth_mode", auth) != auth:
                auth = None
            value = receipt.get(field)
            if isinstance(value, str) and value:
                session = value
                break
        external = "chatgpt" if source.runner == "codex" else "isolated"
        route = "external" if auth == external else ("gateway" if auth == "gateway" else None)
        owners.setdefault(owner, []).append(_Invocation(number, session, route))
    return owners


def _uncovered(observed: Counter, recorded: Counter) -> tuple[str, Counter]:
    if any(recorded[key] > observed[key] for key in _TOKEN_FIELDS[:2]):
        return "ledger_exceeds_transcript", Counter()
    delta = observed - recorded
    return ("backfilled" if any(delta[key] for key in _TOKEN_FIELDS[:2]) else "already_recorded"), delta


def _legacy_coverage(source: UsageSource, sessions: dict[str, Counter], matching: list[dict]) -> tuple[str, Counter]:
    routes = {_route(source.runner, request) for request in matching}
    if len(sessions) != 1:
        return "ledger_coverage_unresolved", Counter()
    if source.gateway_metered:
        status = "covered_by_gateway" if routes == {"gateway"} else "ledger_coverage_unresolved"
        return (status if matching else "gateway_ledger_missing"), Counter()
    if routes - {"external"}:
        return "ledger_coverage_unresolved", Counter()
    session, observed = next(iter(sessions.items()))
    covered = Counter()
    for request in matching:
        known = _tokens(request.get("usage"))
        if (known is None or request.get("session_id", session) != session
                or request.get("finished") is False or request.get("usage_complete") is False):
            return "ledger_coverage_unresolved", Counter()
        covered.update(known)
    return _uncovered(observed, covered)


def _native_coverage(
    source: UsageSource, report: dict, sessions: dict[str, Counter], matching: list[dict],
    owners: dict[str, list[_Invocation]],
) -> tuple[str, Counter]:
    routes = {session: set() for session in sessions}
    for invocations in owners.values():
        for invocation in invocations:
            if invocation.session in routes:
                routes[invocation.session].add(invocation.route)

    recorded, unresolved, gateway = {}, set(), set()
    for request in matching:
        route = _route(source.runner, request)
        invocation_number = request.get("native_invocation")
        session_id = request.get("session_id")
        invocations = owners.get(request["owner"], ())
        related = [inv.session for inv in invocations if inv.session in sessions]
        if ((invocation_number is not None and (not _number(invocation_number) or invocation_number == 0))
                or (session_id is not None and (not isinstance(session_id, str) or not session_id))):
            unresolved.update(related or sessions)
            continue
        candidates = [
            inv for inv in invocations
            if (invocation_number is None or inv.number == invocation_number)
            and (session_id is None or inv.session in (None, session_id))
            and (route is None or inv.route in (None, route))
        ]
        identities = {(inv.session, inv.route) for inv in candidates}
        if len(identities) != 1 or not route:
            unresolved.update([inv.session for inv in candidates if inv.session in sessions] or related or sessions)
            continue
        session, mode = identities.pop()
        if not session or mode != route:
            unresolved.update(related or sessions)
            continue
        if session not in sessions:
            continue
        known = _tokens(request.get("usage"))
        if known is None or request.get("finished") is False or request.get("usage_complete") is False:
            unresolved.add(session)
        elif route == "gateway":
            gateway.add(session)
        else:
            recorded.setdefault(session, Counter()).update(known)

    statuses, delta = Counter(), Counter()
    for session, observed in sessions.items():
        modes = routes[session]
        if session in unresolved or modes not in ({"gateway"}, {"external"}):
            status = "ledger_coverage_unresolved"
        elif modes == {"gateway"}:
            status = "covered_by_gateway" if session in gateway else "gateway_ledger_missing"
        else:
            status, added = _uncovered(observed, recorded.get(session, Counter()))
            delta.update(added)
        statuses[status] += 1
    report["session_reconciliation"] = dict(statuses)
    for status in ("ledger_coverage_unresolved", "ledger_exceeds_transcript", "gateway_ledger_missing",
                   "backfilled", "already_recorded", "covered_by_gateway"):
        if status in statuses:
            return status, delta
    return "no_usage_observed", delta


def _reconcile(
    source: UsageSource, report: dict, sessions: dict[str, Counter], matching: list[dict],
    owners: dict[str, list[_Invocation]],
) -> Counter:
    if report["parse_errors"] or report["unmetered_messages"]:
        status, delta = "incomplete_transcript", Counter()
    elif not sessions:
        status, delta = "no_usage_observed", Counter()
    elif source.native_root is None:
        status, delta = _legacy_coverage(source, sessions, matching)
    else:
        status, delta = _native_coverage(source, report, sessions, matching, owners)
    report["reconciliation"] = status
    return delta


def _relay_requests(path, turns):
    requests, stats = [], Counter()
    if not Path(path).is_file():
        return requests, stats
    windows = [turn for turn in turns if turn.get("started_at") and turn.get("finished_at")]
    for row in _events(Path(path), stats):
        protocol = _RELAY_PROTOCOLS.get(row.get("path"))
        if protocol is None or row.get("method") != "POST":
            continue
        stamp = row.get("request_started_at")
        if type(stamp) not in (int, float):
            continue
        turn = next((turn for turn in windows if turn["started_at"] <= stamp <= turn["finished_at"]), None)
        if turn is None:
            stats["unattributed_requests"] += 1
            continue
        stream_complete = row.get("stream_complete") is True
        usage = _tokens(row.get("usage"))
        verified = (stream_complete and row.get("status") == 200 and bool(row.get("upstream_response_id"))
                    and bool(row.get("upstream_model")) and usage is not None)
        requests.append({**row, "protocol": protocol, "source": "model_relay", "owner": turn["usage_owner"],
                         "session_id": turn.get("session_id"), "execution_id": turn["execution_id"],
                         "native_invocation": turn["invocation"], "finished": stream_complete,
                         "usage_complete": verified})
    return requests, stats


def _relay_totals(requests):
    totals = Counter()
    for row in requests:
        if row["usage_complete"]:
            totals.update(_tokens(row["usage"]))
    return {**{key: totals[key] for key in _TOKEN_FIELDS}, "request_count": len(requests),
            "completed_requests": sum(row["finished"] for row in requests),
            "verified_requests": sum(row["usage_complete"] for row in requests)}


def _compare_relay(report, matching):
    totals = report["relay"] = _relay_totals(matching)
    comparable = _TOKEN_FIELDS if report["reasoning_output_tokens"] else _TOKEN_FIELDS[:-1]
    report["relay_token_delta"] = {key: totals[key] - report[key] for key in comparable}
    if not matching:
        return "gateway_ledger_missing" if report["model_calls"] else "no_usage_observed"
    if totals["completed_requests"] != totals["request_count"]:
        return "relay_stream_incomplete"
    if totals["verified_requests"] != totals["request_count"]:
        return "relay_usage_unverified"
    if report["parse_errors"] or report["unmetered_messages"]:
        return "incomplete_transcript"
    if (report["runner"] == "pi" and report["model_calls"] != totals["verified_requests"]
            or any(report["relay_token_delta"].values())):
        return "relay_usage_mismatch"
    # This relay observes token usage. It has no price table or provider bill.
    return "reconciled_zero_tariff"


def reconcile_cost(cost: dict, sources: list[UsageSource], *, relay_path=None, relay_turns=()) -> dict:
    """Build a unified reporting snapshot and preserve the original ledger rows."""
    if not isinstance(cost, dict):
        raise ValueError("Expected an object for the Host COST ledger")
    requests = cost.get("requests", [])
    if not isinstance(requests, list) or any(not isinstance(row, dict) for row in requests):
        raise ValueError("Invalid Host COST requests")
    if cost.get("view_only") is True:
        raise ValueError("Use the full Host COST ledger for reconciliation")
    requests = [row for row in requests if row.get("source") != "model_relay"]
    relay, relay_stats = _relay_requests(relay_path, relay_turns) if relay_path is not None else ([], Counter())
    isolated = cost.get("isolated_usage", {})
    if not isinstance(isolated, dict) or not isinstance(original := isolated.get("original_tokens", cost), dict):
        raise ValueError("Invalid Host COST isolated_usage or original_tokens")
    baseline = {key: original.get(key) for key in _TOKEN_FIELDS[:2]}
    if any(value is not None and not _number(value) for value in baseline.values()):
        raise ValueError("Invalid Host COST token totals")
    ids, workspaces, used_owners = set(), set(), set()
    delta, by_phase, reports = Counter(), {}, []
    for source in sources:
        workspace = (Path(source.workspace).resolve(), source.runner)
        invocations = _native_invocations(source) if source.native_root is not None else {}
        owners = set(source.ledger_owners) | invocations.keys()
        if source.source_id in ids or workspace in workspaces or used_owners & owners:
            raise ValueError("Usage source, workspace, and covered ledger owners must be unique")
        ids.add(source.source_id)
        workspaces.add(workspace)
        used_owners.update(owners)
        report, sessions = _scan_workspace(source)
        matching = [request for request in requests
                    if isinstance(request.get("owner"), str) and request["owner"] in owners]
        if relay_path is not None and (bound := [request for request in relay if request["owner"] in owners]):
            report["reconciliation"] = _compare_relay(report, bound)
            added = Counter()
        else:
            added = _reconcile(source, report, sessions, matching, invocations)
        report["added_tokens"] = {key: added[key] for key in _TOKEN_FIELDS[:2]}
        delta.update(added)
        phase = by_phase.setdefault(source.phase, Counter())
        phase.update({key: report[key] for key in (*_TOKEN_FIELDS, "model_calls")})
        reports.append(report)

    merged = dict(cost)
    for key, original_count in baseline.items():
        merged[key] = (original_count or 0) + delta[key] if original_count is not None or delta[key] else None
    if relay_path is not None:
        totals = _relay_totals(relay)
        merged["requests"] = [*requests, *relay]
        merged["relay_usage"] = {**totals, "parse_errors": relay_stats["parse_errors"],
                                 "unattributed_requests": relay_stats["unattributed_requests"]}
        if not requests and all(value is None for value in baseline.values()):
            merged.update({key: totals[key] if totals["verified_requests"] else None for key in _TOKEN_FIELDS})
            merged["request_count"] = totals["request_count"]
    merged["isolated_usage"] = {
        "schema_version": 1, "original_tokens": baseline,
        "added_tokens": {key: delta[key] for key in _TOKEN_FIELDS[:2]},
        "observed_by_phase": {key: dict(value) for key, value in by_phase.items()},
        "sources": reports,
    }
    return merged


def write_backfill(cost_path: Path, target: Path, sources: list[UsageSource], **relay) -> dict:
    """Write the unified ledger to a separate reporting path."""
    cost_path, target = Path(cost_path), Path(target)
    if cost_path.resolve() == target.resolve():
        raise ValueError("Backfill needs a separate reporting path")
    with locked(target.with_name(f".{target.name}.lock")):
        merged = reconcile_cost(read_object(cost_path, "COST ledger"), sources, **relay)
        write_object(target, merged)
    return merged
