"""SQLite-backed atomic USD/token/request budget ledger and pricing table for ModelRelay."""
from contextlib import contextmanager, suppress
from dataclasses import make_dataclass
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
import json, sqlite3, threading, time
from pathlib import Path
from typing import Any, Sequence
from ._host import locked, read_json_safe, write_object
from .quota_routing import DEFAULT_PERSONAL_HYSTERESIS_CREDITS, guard_effort

MILLION = Decimal("1000000")
OUTPUT_FIELDS = {"/v1/messages": "max_tokens", "/v1/responses": "max_output_tokens", "/v1/chat/completions": "max_completion_tokens"}

def default_accepted_upstream_models(model_id):
    if model_id == "phanrouter-deepseek-v4.1-flash-1017":
        return ("deepseek-v4.1-flash-1017", "deepseek-v4-1-flash-261017")
    return tuple(dict.fromkeys([m, m.split("/", 1)[-1]])) if (m := str(model_id or "").strip()) else ()


class RelayError(RuntimeError):
    def __init__(self, code, status=400, *, terminal=False, route_mismatch_reason=None):
        super().__init__(str(code))
        self.code, self.status, self.terminal, self.route_mismatch_reason = str(code), int(status), bool(terminal), route_mismatch_reason
def decimal(value) -> Decimal:
    try:
        d = Decimal(str(value))
    except (InvalidOperation, ValueError) as exc:
        raise ValueError(f"invalid decimal: {value!r}") from exc
    if not d.is_finite() or d < 0:
        raise ValueError(f"decimal must be finite non-negative: {value!r}")
    return d
micro = lambda value: int((decimal(value) * MILLION).quantize(Decimal("1"), rounding=ROUND_HALF_UP))
amount = lambda value: str((Decimal(int(value)) / MILLION).quantize(Decimal("0.000001")))
_PricingBase = make_dataclass("_PricingBase", [("model", str), ("context_window", int), ("max_output_tokens", int), ("input_per_million", str), ("output_per_million", str), ("cached_input_per_million", str | None, None), ("cache_write_per_million", str | None, None), ("image_tokens_upper", int, 0), ("request_overhead_tokens", int, 1024), ("per_item_overhead_tokens", int, 32), ("max_body_bytes", int, 16 * 1024 * 1024), ("accepted_models", tuple, ()), ("allowed_models", tuple, ()), ("service_tier", str, "default")], frozen=True)
class Pricing(_PricingBase):
    allowed_request_models = property(lambda self: frozenset((self.model, *self.allowed_models, *self.accepted_models)))
    allowed_upstream_models = property(lambda self: frozenset((*self.allowed_request_models, *default_accepted_upstream_models(self.model))))
    @property
    def rates(self) -> tuple[Decimal, Decimal, Decimal, Decimal]:
        inp, out = decimal(self.input_per_million), decimal(self.output_per_million)
        return inp, out, (decimal(self.cached_input_per_million) if self.cached_input_per_million is not None else inp), (decimal(self.cache_write_per_million) if self.cache_write_per_million is not None else inp)
    def price(self, input_tokens: int, output_tokens: int, cached: int = 0, cache_written: int = 0) -> int:
        ir, or_, cr, cwr = self.rates
        nc = max(0, int(input_tokens) - max(0, int(cached)) - max(0, int(cache_written)))
        return micro((Decimal(nc) * ir + Decimal(max(0, int(cached))) * cr + Decimal(max(0, int(cache_written))) * cwr + Decimal(max(0, int(output_tokens))) * or_) / MILLION)
    def prepare(self, body: bytes, endpoint: str, *, uncapped_provider: bool = False) -> tuple[bytes, int, str]:
        if len(body) > self.max_body_bytes:
            raise RelayError("body_too_large", 413)
        try:
            doc = json.loads(body.decode("utf-8"))
        except Exception as exc:
            raise RelayError("invalid_json", 400) from exc
        if not isinstance(doc, dict):
            raise RelayError("invalid_body", 400)
        if (req_m := str(doc.get("model") or self.model).strip()) not in self.allowed_request_models:
            raise RelayError("route_mismatch", 409, terminal=True, route_mismatch_reason="model_mismatch")
        guard_effort(doc, req_m)
        doc["model"] = self.model
        if any(t in self.model.lower() for t in ("gpt-5", "gpt-6", "o1", "o3", "o4")) and isinstance(doc.get("reasoning"), dict) and str(doc["reasoning"].get("effort", "")).lower() == "none":
            doc["reasoning"]["effort"] = "low"
        out_cap, field = self.max_output_tokens, OUTPUT_FIELDS.get(endpoint, "max_output_tokens")
        alt = "max_tokens" if endpoint == "/v1/chat/completions" and "max_tokens" in doc and field not in doc else field
        raw_out = doc.get(alt)
        valid = isinstance(raw_out, int) and not isinstance(raw_out, bool) and raw_out > 0
        out_cap = (raw_out if valid else out_cap) if uncapped_provider else (min(out_cap, raw_out) if valid else out_cap)
        if uncapped_provider:
            doc.pop(field, None)
            doc.update(store=False, stream=True, instructions=doc.get("instructions") or "You are a research coding assistant.", include=["reasoning.encrypted_content"])
        else:
            doc[alt] = out_cap
            for k in (field, "max_tokens"):
                if k != alt and isinstance(doc.get(k), int) and not isinstance(doc.get(k), bool) and doc[k] > out_cap:
                    doc[k] = out_cap
        est = self.price(min(self.context_window, max(1, len(body) // 3) + self.request_overhead_tokens), out_cap)
        return json.dumps(doc, ensure_ascii=False).encode("utf-8"), est, req_m
class RequestBudget:
    def __init__(self, path, run_id, deadline, *, max_requests, max_cost_usd, account, account_max_cost_usd, account_max_in_flight, max_in_flight, pricing, fallback_account=None, fallback_account_max_cost_usd=None, subagent_account=None, subagent_account_max_cost_usd=None, alt_worker_account=None, alt_worker_account_max_cost_usd=None, allowed_models=None, subagent_model=None, alt_worker_model=None):
        self.path, self.run_id, self.deadline, self.max_requests, self.max_cost_micro = Path(path), str(run_id), float(deadline), int(max_requests), micro(max_cost_usd)
        self.max_cost = self.max_cost_micro
        self.account, self.fallback_account, self.account_max_in_flight, self.max_in_flight, self.pricing = str(account), (str(fallback_account) if fallback_account else None), int(account_max_in_flight), int(max_in_flight), (Pricing(**pricing) if isinstance(pricing, dict) else pricing)
        self.account_limit = {self.account: micro(account_max_cost_usd), **{str(a): micro(c) for a, c in ((fallback_account, fallback_account_max_cost_usd), (subagent_account, subagent_account_max_cost_usd), (alt_worker_account, alt_worker_account_max_cost_usd)) if a and c is not None}}
        self.allowed_models, self.subagent_model, self.alt_worker_model, self.subagent_account, self.alt_worker_account = tuple(allowed_models or ()), subagent_model, alt_worker_model, subagent_account, alt_worker_account
        self.path.parent.mkdir(parents=True, exist_ok=True)
        binding = json.dumps({"max_requests": self.max_requests, "max_cost": self.max_cost_micro, "account": self.account, "max_in_flight": self.max_in_flight, "model": self.pricing.model}, sort_keys=True)
        with self.transaction() as c:
            c.execute("CREATE TABLE IF NOT EXISTS run_budget (run TEXT PRIMARY KEY, binding TEXT, terminal TEXT)")
            c.execute("CREATE TABLE IF NOT EXISTS reservation (id INTEGER PRIMARY KEY, run TEXT, account TEXT, value INTEGER, phase TEXT, expires REAL)")
            c.execute("CREATE INDEX IF NOT EXISTS reservation_run ON reservation(run)")
            c.execute("CREATE INDEX IF NOT EXISTS reservation_account ON reservation(account)")
            c.execute("CREATE TABLE IF NOT EXISTS account_budget (name TEXT PRIMARY KEY, max_cost INTEGER, max_in_flight INTEGER)")
            for name, cost in self.account_limit.items():
                c.execute("INSERT OR IGNORE INTO account_budget VALUES (?, ?, ?)", (name, cost, self.account_max_in_flight))
                pc, pif = c.execute("SELECT max_cost, max_in_flight FROM account_budget WHERE name=?", (name,)).fetchone()
                if pc != cost:
                    raise ValueError("account budget differs from the persisted account limit")
                if self.account_max_in_flight > pif:
                    c.execute("UPDATE account_budget SET max_in_flight=? WHERE name=?", (self.account_max_in_flight, name))
            c.execute("INSERT OR IGNORE INTO run_budget VALUES (?, ?, NULL)", (self.run_id, binding))
            persisted = c.execute("SELECT binding FROM run_budget WHERE run=?", (self.run_id,)).fetchone()[0]
            if persisted != binding:
                raise ValueError("run budget binding differs from the persisted run budget")
    def read_connection(self) -> sqlite3.Connection:
        c = sqlite3.connect(str(self.path), timeout=30.0, isolation_level=None)
        c.execute("PRAGMA journal_mode=WAL")
        c.execute("PRAGMA busy_timeout=30000")
        return c
    @contextmanager
    def transaction(self):
        for attempt in range(12):
            c = self.read_connection()
            try:
                c.execute("BEGIN IMMEDIATE")
                yield c
                c.execute("COMMIT")
                return
            except sqlite3.OperationalError as exc:
                c.execute("ROLLBACK")
                if any(w in str(exc).lower() for w in ("locked", "busy")) and attempt < 11:
                    time.sleep(min(0.25, 0.01 * (2 ** min(attempt, 5))))
                    continue
                raise
            except Exception:
                c.execute("ROLLBACK")
                raise
            finally:
                c.close()
    def _run_totals(self, c, now: float | None = None):
        ts = time.time() if now is None else float(now)
        return c.execute("SELECT COALESCE(SUM(CASE WHEN phase='reserved' AND expires>? THEN value ELSE 0 END),0), COALESCE(SUM(CASE WHEN phase IN ('spent','settled') THEN value ELSE 0 END),0), COALESCE(SUM(CASE WHEN phase='unknown' OR (phase='reserved' AND expires<=?) THEN value ELSE 0 END),0), COUNT(*), COUNT(CASE WHEN phase='reserved' AND expires>? THEN 1 END) FROM reservation WHERE run=?", (ts, ts, ts, self.run_id)).fetchone()
    def terminal(self, code: str | None = None) -> str | None:
        with self.transaction() as c:
            if code is not None:
                c.execute("UPDATE run_budget SET terminal=COALESCE(terminal,?) WHERE run=?", (str(code), self.run_id))
                return str(code)
            row = c.execute("SELECT terminal FROM run_budget WHERE run=?", (self.run_id,)).fetchone()
            return row[0] if row else None
    def reserve(self, value: int, account: str | None = None, *, ttl_sec: float = 600.0) -> int:
        acc, val, now = str(account or self.account), max(0, int(value)), time.time()
        if now >= self.deadline:
            raise RelayError("deadline_reached", 429, terminal=True)
        with self.transaction() as c:
            c.execute("UPDATE reservation SET phase='unknown' WHERE phase='reserved' AND expires<=?", (now,))
            if (row := c.execute("SELECT terminal FROM run_budget WHERE run=?", (self.run_id,)).fetchone()) and row[0]:
                raise RelayError(row[0], 429, terminal=True)
            r_res, r_sp, r_unk, r_cnt, r_inf = self._run_totals(c, now)
            if r_cnt >= self.max_requests or r_res + r_sp + r_unk + val > self.max_cost_micro:
                raise RelayError("budget_exhausted", 429, terminal=True)
            if r_inf >= self.max_in_flight:
                raise RelayError("max_in_flight_exceeded", 429)
            a_tot, a_inf = c.execute("SELECT COALESCE(SUM(value),0), COUNT(CASE WHEN phase='reserved' THEN 1 END) FROM reservation WHERE account=?", (acc,)).fetchone()
            if a_inf >= self.account_max_in_flight:
                raise RelayError("budget_in_flight", 429)
            if acc in self.account_limit and a_tot + val > self.account_limit[acc]:
                raise RelayError("budget_exhausted", 429, terminal=True)
            return int(c.execute("INSERT INTO reservation (run, account, value, phase, expires) VALUES (?,?,?,?,?)", (self.run_id, acc, val, "reserved", now + max(1.0, float(ttl_sec)))).lastrowid)
    def settle(self, ticket: int, actual: int | None = None) -> None:
        with self.transaction() as c:
            c.execute("UPDATE reservation SET phase='unknown' WHERE id=? AND phase='reserved'", (ticket,)) if actual is None else c.execute("UPDATE reservation SET phase='spent', value=? WHERE id=? AND phase IN ('reserved','unknown')", (max(0, int(actual)), ticket))
    def status(self) -> dict:
        c = self.read_connection()
        try:
            r_res, r_sp, r_unk, r_cnt, r_inf = self._run_totals(c)
            term = row[0] if (row := c.execute("SELECT terminal FROM run_budget WHERE run=?", (self.run_id,)).fetchone()) else None
        finally:
            c.close()
        rem = self.max_cost_micro - (r_res + r_sp + r_unk)
        return {"run_id": self.run_id, "requests": r_cnt, "max_requests": self.max_requests, "in_flight": r_inf, "spent": r_sp / 1_000_000, "reserved": r_res / 1_000_000, "unknown": r_unk / 1_000_000, "remaining": rem / 1_000_000, "cost_usd": amount(r_sp), "reserved_usd": amount(r_res), "unknown_usd": amount(r_unk), "max_cost_usd": amount(self.max_cost_micro), "usd_spent": float(amount(r_sp)), "usd_budget": float(amount(self.max_cost_micro)), "terminal": term, "exhausted": bool(term or r_cnt >= self.max_requests or r_sp + r_unk >= self.max_cost_micro)}


def _count_audit_log_calls(path: Path, *, route_keys: frozenset[str] = frozenset()) -> int:
    if not path.is_file():
        return 0
    total = 0
    try:
        with path.open("r", encoding="utf-8") as f:
            for raw in f:
                line = raw.strip()
                if not line or not line.startswith("{"):
                    continue
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(row, dict):
                    continue
                if "counted_call" in row:
                    if row.get("counted_call") is True:
                        total += 1
                elif "upstream_attempted" in row:
                    if row.get("upstream_attempted") is True:
                        total += 1
                elif "requested_model" in row:
                    if row.get("ok") is True or bool(row.get("channel")):
                        total += 1
                elif route_keys and str(row.get("route") or "") in route_keys:
                    total += 1
    except OSError:
        return 0
    return total


class SharedCallBudget:
    """Shared per-run call cap, concurrency gate, resume counter, and personal-quota guard for alt_worker + advisor."""

    def __init__(
        self,
        *,
        max_calls_per_run: int,
        max_concurrent_calls: int,
        state_path: Path | str | None = None,
        audit_logs: Sequence[Path | str] = (),
        route_keys: Sequence[str] = (),
        quota_cache: Any = None,
        personal_reserve_credits: int | None = None,
        personal_reserve_explicit: bool = True,
        personal_hysteresis_credits: int = DEFAULT_PERSONAL_HYSTERESIS_CREDITS,
        personal_route_key: str = "alt_worker",
    ) -> None:
        if isinstance(max_calls_per_run, bool) or not isinstance(max_calls_per_run, int) or max_calls_per_run < 1:
            raise ValueError(f"max_calls_per_run must be >= 1, got {max_calls_per_run!r}")
        if isinstance(max_concurrent_calls, bool) or not isinstance(max_concurrent_calls, int) or max_concurrent_calls < 1:
            raise ValueError(f"max_concurrent_calls must be >= 1, got {max_concurrent_calls!r}")
        self.max_calls_per_run = int(max_calls_per_run)
        self.max_concurrent_calls = int(max_concurrent_calls)
        self.state_path = Path(state_path).expanduser() if state_path is not None else None
        self.audit_logs = tuple(dict.fromkeys(Path(p).expanduser() for p in (audit_logs or ()) if p is not None))
        self.route_keys = frozenset(str(k).strip() for k in (route_keys or ()) if str(k or "").strip())
        self.quota_cache = quota_cache
        self.personal_reserve_credits = int(personal_reserve_credits) if personal_reserve_credits is not None else None
        self.personal_reserve_explicit = bool(personal_reserve_explicit)
        self.personal_hysteresis_credits = int(personal_hysteresis_credits)
        self.personal_route_key = str(personal_route_key or "alt_worker").strip() or "alt_worker"
        self._lock = threading.RLock()
        self._in_flight = 0
        self._calls_used = self._recover_persisted_calls()

    def _lock_path(self) -> Path | None:
        return self.state_path.with_suffix(self.state_path.suffix + ".lock") if self.state_path is not None else None

    def _recover_persisted_calls(self) -> int:
        persisted = 0
        if self.state_path is not None:
            doc = read_json_safe(self.state_path)
            if isinstance(doc, dict):
                raw = doc.get("shared_calls_used")
                if isinstance(raw, int) and not isinstance(raw, bool) and raw > 0:
                    persisted = raw
        from_logs = sum(_count_audit_log_calls(p, route_keys=self.route_keys) for p in self.audit_logs)
        return max(persisted, from_logs)

    def _persist_calls_unlocked(self) -> None:
        if self.state_path is None:
            return
        lp = self._lock_path()
        assert lp is not None
        with suppress(OSError), locked(lp):
            cur = read_json_safe(self.state_path, {})
            doc = dict(cur) if isinstance(cur, dict) else {}
            prev = doc.get("shared_calls_used")
            prev_i = prev if (isinstance(prev, int) and not isinstance(prev, bool) and prev >= 0) else 0
            doc["shared_calls_used"] = max(prev_i, self._calls_used)
            doc["updated_at"] = round(time.time(), 3)
            write_object(self.state_path, doc, mode=0o600)

    @property
    def calls_used(self) -> int:
        with self._lock:
            return self._calls_used

    @property
    def in_flight(self) -> int:
        with self._lock:
            return self._in_flight

    def acquire(self) -> None:
        with self._lock:
            if (self._calls_used + self._in_flight) >= self.max_calls_per_run:
                raise RelayError("route_call_limit_exceeded", 429)
            if self._in_flight >= self.max_concurrent_calls:
                raise RelayError("route_concurrency_limit_exceeded", 429)
            self._in_flight += 1

    def release(self, *, count_call: bool) -> int:
        with self._lock:
            self._in_flight = max(0, self._in_flight - 1)
            if count_call:
                self._calls_used += 1
                self._persist_calls_unlocked()
            return self._calls_used

    def check_personal_quota(self, *, has_backup: bool = False) -> tuple[bool, str | None, dict[str, Any] | None]:
        if self.quota_cache is None:
            return True, None, None
        return self.quota_cache.should_use_personal(
            reserve_credits=self.personal_reserve_credits,
            reserve_explicit=self.personal_reserve_explicit,
            hysteresis_credits=self.personal_hysteresis_credits,
            route_key=self.personal_route_key,
            has_backup=has_backup,
        )

    def record_personal_failure(self, *, status: int | None = None, summary: str | None = None, is_connection_error: bool = False) -> Any:
        if self.quota_cache is None:
            return None
        return self.quota_cache.record_failure(status=status, summary=summary, is_connection_error=is_connection_error)

    def status(self) -> dict[str, int]:
        with self._lock:
            used, inf = self._calls_used, self._in_flight
        return {
            "calls_used": used,
            "in_flight": inf,
            "remaining_calls": max(0, self.max_calls_per_run - used),
            "max_calls_per_run": self.max_calls_per_run,
            "max_concurrent_calls": self.max_concurrent_calls,
        }
