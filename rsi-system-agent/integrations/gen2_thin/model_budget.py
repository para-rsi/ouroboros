"""Transactional cache-miss reservation across all runs sharing one account."""

from contextlib import contextmanager
from dataclasses import asdict, dataclass
from decimal import Decimal, InvalidOperation, ROUND_CEILING, ROUND_FLOOR
import json
import random
import re
import sqlite3
import time

MILLION = Decimal(1_000_000)
SQLITE_TIMEOUT_SEC = 30.0
SQLITE_BUSY_TIMEOUT_MS = 30_000
SQLITE_LOCK_MAX_RETRIES = 8
SQLITE_LOCK_BASE_DELAY_SEC = 0.05
SQLITE_LOCK_MAX_DELAY_SEC = 2.5


def _is_sqlite_lock_error(exc: sqlite3.OperationalError) -> bool:
    msg = str(exc).lower()
    return "locked" in msg or "busy" in msg


def _lock_retry_delay(attempt: int) -> float:
    base = min(SQLITE_LOCK_MAX_DELAY_SEC, SQLITE_LOCK_BASE_DELAY_SEC * (2 ** attempt))
    return base + random.uniform(0.0, min(0.05, base))
OUTPUT_FIELDS = {"/v1/responses": "max_output_tokens", "/v1/messages": "max_tokens",
                 "/v1/chat/completions": "max_completion_tokens"}


def default_accepted_upstream_models(model_id: str) -> tuple[str, ...]:
    """Return known canonical upstream model IDs emitted by routers for a requested alias."""
    if not isinstance(model_id, str) or not model_id:
        return ()
    # PhanRouter routes like `phanrouter-PR-O-6.2-sol` emit `response.model="gpt-6.2-sol"` on /v1/responses.
    match = re.fullmatch(r"phanrouter-PR-O-([0-9][A-Za-z0-9._-]*)", model_id)
    if match:
        return (f"gpt-{match.group(1)}",)
    return ()


def _model_rejects_none_reasoning_effort(model_id: str | None) -> bool:
    """Return True for models whose upstream API rejects reasoning.effort='none' (e.g. gpt-6.2-astra)."""
    if not isinstance(model_id, str):
        return False
    tail = model_id.strip().lower().rsplit("/", 1)[-1]
    return tail == "gpt-6.2-astra" or (tail.startswith("gpt-6") and "-astra" in tail)


class RelayError(ValueError):
    def __init__(self, code, status=400, *, terminal=False, route_mismatch_reason=None):
        super().__init__(code)
        self.code, self.status, self.terminal = code, status, terminal
        self.route_mismatch_reason = route_mismatch_reason


def decimal(value):
    try:
        result = Decimal(str(value))
    except InvalidOperation:
        raise ValueError("invalid pricing or budget") from None
    if not result.is_finite() or result < 0:
        raise ValueError("expect nonnegative finite pricing and budget")
    return result


def micro(value):
    return int((decimal(value) * MILLION).to_integral_value(rounding=ROUND_FLOOR))


def amount(value):
    return int(value.to_integral_value(rounding=ROUND_CEILING))


@dataclass(frozen=True)
class Pricing:
    model: str
    context_window: int
    max_output_tokens: int
    input_per_million: str
    output_per_million: str
    cached_input_per_million: str | None = None
    cache_write_per_million: str | None = None
    image_tokens_upper: int = 0
    request_overhead_tokens: int = 1024
    per_item_overhead_tokens: int = 32
    max_body_bytes: int = 16 * 1024 * 1024
    accepted_models: tuple = ()
    allowed_models: tuple = ()
    service_tier: str = "default"

    def __post_init__(self):
        if isinstance(self.accepted_models, list):
            object.__setattr__(self, "accepted_models", tuple(self.accepted_models))
        if isinstance(self.allowed_models, list):
            object.__setattr__(self, "allowed_models", tuple(self.allowed_models))
        if (not isinstance(self.accepted_models, tuple)
                or not all(isinstance(m, str) and m for m in self.accepted_models)
                or not isinstance(self.allowed_models, tuple)
                or not all(isinstance(m, str) and m for m in self.allowed_models)):
            raise ValueError("accepted_models and allowed_models must be non-empty model strings")
        if not self.model or self.service_tier not in {"default", "priority"}:
            raise ValueError("model and explicit pricing tier required")
        for number in (self.context_window, self.max_output_tokens, self.max_body_bytes,
                       self.request_overhead_tokens, self.per_item_overhead_tokens, self.image_tokens_upper):
            if type(number) is not int or number < 0:
                raise ValueError("invalid model bounds")
        if not 0 < self.max_output_tokens <= self.context_window or not self.max_body_bytes:
            raise ValueError("invalid model context/output bounds")
        for rate in self.rates:
            decimal(rate)

    @property
    def allowed_request_models(self) -> frozenset[str]:
        return frozenset((self.model, *self.allowed_models))

    @property
    def allowed_upstream_models(self) -> frozenset[str]:
        return frozenset((self.model, *self.allowed_models, *self.accepted_models))

    @property
    def rates(self):
        return tuple(decimal(value) for value in (
            self.input_per_million, self.output_per_million,
            self.input_per_million if self.cached_input_per_million is None else self.cached_input_per_million,
            self.input_per_million if self.cache_write_per_million is None else self.cache_write_per_million,
        ))

    def price(self, input_tokens, output_tokens, cached=0, cache_written=0):
        plain, output, read, write = self.rates
        return amount((input_tokens - cached - cache_written) * plain + output_tokens * output +
                      cached * read + cache_written * write)

    def prepare(self, body, endpoint, *, uncapped_provider=False):
        try:
            request = json.loads(body)
            requested_model = request.get("model")
            if not isinstance(requested_model, str) or requested_model not in self.allowed_request_models:
                raise RelayError("route_mismatch", 409, terminal=True, route_mismatch_reason="model_mismatch")
            if (request.get("stream") is not True or request.get("n", 1) != 1
                    or request.get("best_of", 1) != 1 or request.get("previous_response_id")
                    or request.get("conversation") or request.get("service_tier") not in
                    (None, self.service_tier) or request.get("background")):
                raise ValueError
            # Pi's tools are executed locally. Provider tools can add metered work beyond the reserved request.
            if any(tool.get("type", "function") not in ("function", "custom")
                   for tool in request.get("tools", [])):
                raise ValueError
            field = OUTPUT_FIELDS[endpoint]
            if endpoint == "/v1/chat/completions" and "max_tokens" in request:
                if field in request:
                    raise ValueError
                field = "max_tokens"
            output = request.setdefault(field, self.max_output_tokens)
            if type(output) is not int or not 0 < output <= self.max_output_tokens:
                raise ValueError
            if endpoint == "/v1/messages":
                thinking = request.get("thinking") or {}
                if thinking.get("budget_tokens", 0) >= output:
                    raise ValueError
            if endpoint in ("/v1/responses", "/v1/chat/completions") and _model_rejects_none_reasoning_effort(requested_model):
                reasoning = request.get("reasoning")
                if isinstance(reasoning, dict):
                    effort = reasoning.get("effort")
                    if isinstance(effort, str) and effort.strip().lower() == "none":
                        reasoning["effort"] = "low"
                reasoning_effort = request.get("reasoning_effort")
                if isinstance(reasoning_effort, str) and reasoning_effort.strip().lower() == "none":
                    request["reasoning_effort"] = "low"
            if endpoint == "/v1/chat/completions":
                request["stream_options"] = {"include_usage": True}
            if endpoint in ("/v1/responses", "/v1/chat/completions") and not uncapped_provider:
                request["service_tier"] = self.service_tier
            if uncapped_provider:
                request.pop(field)
                request["store"] = False
                request["instructions"] = request.get("instructions") or "You are a research coding assistant."
                request["include"] = ["reasoning.encrypted_content"]
                # This provider can decline a request-side output limit. Reserve the full
                # route context for output, including any hidden reasoning tokens.
                output = self.context_window
            images = 0
            pending = [request]
            items = 0
            while pending:
                value = pending.pop()
                if isinstance(value, dict):
                    items += 1
                    content = value.get("type")
                    if content in {"input_file", "file", "input_audio", "audio", "video", "input_video",
                                   "document", "file_url"}:
                        raise ValueError
                    if content in {"image", "image_url", "input_image"}:
                        if not self.image_tokens_upper:
                            raise ValueError
                        # Do not let the upstream fetch remote image URLs or resolve uploaded files.
                        image = value.get("image_url", value.get("source"))
                        if isinstance(image, dict):
                            image = image.get("url") or (image.get("data") if image.get("type") == "base64" else None)
                            inline = bool(image and (image.startswith("data:image/") or content == "image"))
                        else:
                            inline = isinstance(image, str) and image.startswith("data:image/")
                        if not inline or value.get("file_id"):
                            raise ValueError
                        images += 1
                    pending.extend(value.values())
                elif isinstance(value, list):
                    pending.extend(value)
            prepared = json.dumps(request, separators=(",", ":"), allow_nan=False).encode()
            if len(prepared) > self.max_body_bytes:
                raise RelayError("request_too_large", 413)
        except RelayError:
            raise
        except (AttributeError, ValueError, TypeError, KeyError, RecursionError):
            raise RelayError("invalid_budget_request") from None
        # Estimate text tokens from request bytes and framing, and reserve each image at its configured upper bound.
        input_tokens = min(self.context_window, max(len(body), len(prepared)) + self.request_overhead_tokens
                           + items * self.per_item_overhead_tokens + images * self.image_tokens_upper)
        plain, price_out, cached, written = self.rates
        maximum = amount(input_tokens * max(plain, cached, written) + output * price_out)
        return prepared, maximum, input_tokens, output


class RequestBudget:
    def __init__(self, path, run_id, deadline, *, max_requests, max_cost_usd, account,
                 account_max_cost_usd, account_max_in_flight, max_in_flight, pricing,
                 fallback_account=None, fallback_account_max_cost_usd=None,
                 subagent_account=None, subagent_account_max_cost_usd=None,
                 alt_worker_account=None, alt_worker_account_max_cost_usd=None,
                 allowed_models=None, subagent_model=None, alt_worker_model=None):
        self.path, self.run_id, self.deadline = path, run_id, deadline
        pricing_doc = dict(pricing)
        extra_allowed = list(pricing_doc.get("allowed_models") or ())
        if allowed_models:
            if not isinstance(allowed_models, (list, tuple)):
                raise ValueError("allowed_models must be a list of model IDs")
            extra_allowed.extend(allowed_models)
        if subagent_model:
            if not isinstance(subagent_model, str):
                raise ValueError("subagent_model must be a string")
            extra_allowed.append(subagent_model)
        if alt_worker_model:
            if not isinstance(alt_worker_model, str):
                raise ValueError("alt_worker_model must be a string")
            extra_allowed.append(alt_worker_model)
        if extra_allowed:
            deduped = []
            for m in extra_allowed:
                if m not in deduped:
                    deduped.append(m)
            pricing_doc["allowed_models"] = tuple(deduped)
        self.pricing = Pricing(**pricing_doc)
        self.max_requests, self.max_in_flight = max_requests, max_in_flight
        self.max_cost = micro(max_cost_usd)
        self.account_limit = {account: micro(account_max_cost_usd)}
        if fallback_account:
            self.account_limit[fallback_account] = micro(fallback_account_max_cost_usd)
        if subagent_account:
            self.account_limit[subagent_account] = micro(subagent_account_max_cost_usd)
        if alt_worker_account:
            self.account_limit[alt_worker_account] = micro(alt_worker_account_max_cost_usd)
        self.account, self.fallback_account, self.subagent_account = account, fallback_account, subagent_account
        self.alt_worker_account = alt_worker_account
        self.account_in_flight = account_max_in_flight
        if not all(type(n) is int and n > 0 for n in (max_requests, max_in_flight, account_max_in_flight)):
            raise ValueError("request and in-flight limits must be positive integers")
        binding = json.dumps([deadline, max_requests, max_in_flight, self.max_cost, self.account_limit,
                              account_max_in_flight, asdict(self.pricing)], sort_keys=True)
        self._ensure_wal()
        with self.transaction() as db:
            db.execute("CREATE TABLE IF NOT EXISTS run_budget (run TEXT PRIMARY KEY, binding TEXT, terminal TEXT)")
            db.execute("""CREATE TABLE IF NOT EXISTS reservation (
                id INTEGER PRIMARY KEY, run TEXT, account TEXT, value INTEGER, phase TEXT, expires REAL)""")
            db.execute("CREATE INDEX IF NOT EXISTS reservation_run ON reservation(run)")
            db.execute("CREATE INDEX IF NOT EXISTS reservation_account ON reservation(account)")
            db.execute("CREATE TABLE IF NOT EXISTS account_budget (name TEXT PRIMARY KEY, max_cost INTEGER, max_in_flight INTEGER)")
            for name, cost in self.account_limit.items():
                db.execute("INSERT OR IGNORE INTO account_budget VALUES (?, ?, ?)", (name, cost, account_max_in_flight))
                persisted_cost, persisted_in_flight = db.execute(
                    "SELECT max_cost,max_in_flight FROM account_budget WHERE name=?", (name,)
                ).fetchone()
                if persisted_cost != cost:
                    raise ValueError("account budget differs from the persisted account limit")
                if account_max_in_flight > persisted_in_flight:
                    db.execute("UPDATE account_budget SET max_in_flight=? WHERE name=?", (account_max_in_flight, name))
            db.execute("INSERT OR IGNORE INTO run_budget VALUES (?, ?, NULL)", (run_id, binding))
            if db.execute("SELECT binding FROM run_budget WHERE run=?", (run_id,)).fetchone()[0] != binding:
                raise ValueError("run model budget differs from the persisted contract")

    def _connect(self):
        db = sqlite3.connect(self.path, timeout=SQLITE_TIMEOUT_SEC, isolation_level=None)
        try:
            db.execute(f"PRAGMA busy_timeout={SQLITE_BUSY_TIMEOUT_MS}")
            db.execute("PRAGMA synchronous=NORMAL")
            db.execute("PRAGMA temp_store=MEMORY")
        except Exception:
            db.close()
            raise
        return db

    def _ensure_wal(self):
        for attempt in range(SQLITE_LOCK_MAX_RETRIES + 1):
            db = self._connect()
            try:
                mode = db.execute("PRAGMA journal_mode").fetchone()
                if not mode or str(mode[0]).lower() != "wal":
                    db.execute("PRAGMA journal_mode=WAL")
                return
            except sqlite3.OperationalError as exc:
                if not _is_sqlite_lock_error(exc) or attempt >= SQLITE_LOCK_MAX_RETRIES:
                    raise
                time.sleep(_lock_retry_delay(attempt))
            finally:
                db.close()

    @contextmanager
    def transaction(self):
        db = None
        for attempt in range(SQLITE_LOCK_MAX_RETRIES + 1):
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                db = conn
                break
            except sqlite3.OperationalError as exc:
                conn.close()
                if not _is_sqlite_lock_error(exc) or attempt >= SQLITE_LOCK_MAX_RETRIES:
                    raise
                time.sleep(_lock_retry_delay(attempt))
            except Exception:
                conn.close()
                raise
        try:
            yield db
            db.execute("COMMIT")
        except BaseException:
            try:
                if db.in_transaction:
                    db.execute("ROLLBACK")
            except sqlite3.Error:
                pass
            raise
        finally:
            db.close()

    @contextmanager
    def read_connection(self):
        db = self._connect()
        try:
            yield db
        finally:
            db.close()

    def reserve(self, value, account):
        now = time.time()
        with self.transaction() as db:
            db.execute("UPDATE reservation SET phase='unknown' WHERE phase='reserved' AND expires<=?", (now,))
            requests, total, active = db.execute(
                "SELECT count(*), coalesce(sum(value),0), count(CASE WHEN phase='reserved' THEN 1 END) "
                "FROM reservation WHERE run=?", (self.run_id,)).fetchone()
            account_total, account_active = db.execute(
                "SELECT coalesce(sum(value),0), count(CASE WHEN phase='reserved' THEN 1 END) "
                "FROM reservation WHERE account=?", (account,)).fetchone()
            terminal = db.execute("SELECT terminal FROM run_budget WHERE run=?", (self.run_id,)).fetchone()[0]
            if terminal:
                reason = "run_budget_terminal" if terminal == "route_mismatch" else None
                raise RelayError(terminal, 429, terminal=True, route_mismatch_reason=reason)
            if (now >= self.deadline or requests >= self.max_requests or total + value > self.max_cost
                    or account_total + value > self.account_limit[account]):
                raise RelayError("budget_exhausted", 429, terminal=True)
            if active >= self.max_in_flight or account_active >= self.account_in_flight:
                raise RelayError("budget_in_flight", 429)
            return db.execute("INSERT INTO reservation (run,account,value,phase,expires) VALUES (?,?,?,?,?)",
                              (self.run_id, account, value, "reserved", self.deadline + 120)).lastrowid

    def settle(self, ticket, actual=None):
        with self.transaction() as db:
            if actual is None:
                db.execute("UPDATE reservation SET phase='unknown' WHERE id=? AND phase='reserved'", (ticket,))
            else:
                db.execute("UPDATE reservation SET phase='spent',value=? WHERE id=? AND phase IN ('reserved','unknown')",
                           (actual, ticket))

    def terminal(self, code):
        with self.transaction() as db:
            db.execute("UPDATE run_budget SET terminal=coalesce(terminal,?) WHERE run=?", (code, self.run_id))

    def status(self):
        for attempt in range(SQLITE_LOCK_MAX_RETRIES + 1):
            try:
                with self.read_connection() as db:
                    rows = dict(db.execute("SELECT phase, sum(value) FROM reservation WHERE run=? GROUP BY phase",
                                           (self.run_id,)))
                    count = db.execute("SELECT count(*) FROM reservation WHERE run=?", (self.run_id,)).fetchone()[0]
                    terminal = db.execute("SELECT terminal FROM run_budget WHERE run=?", (self.run_id,)).fetchone()[0]
                return {**{key: rows.get(key, 0) / 1_000_000 for key in ("spent", "reserved", "unknown")},
                        "remaining": (self.max_cost - sum(rows.values())) / 1_000_000,
                        "requests": count, "max_requests": self.max_requests, "terminal": terminal}
            except sqlite3.OperationalError as exc:
                if not _is_sqlite_lock_error(exc) or attempt >= SQLITE_LOCK_MAX_RETRIES:
                    raise
                time.sleep(_lock_retry_delay(attempt))
