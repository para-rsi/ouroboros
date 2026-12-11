"""Non-AGY OpenAI-compatible HTTP client for GPU03 gateway with strict security & budget guards.

Uses pure Python stdlib (`urllib.request` with `ProxyHandler({})` to bypass proxies on intranet
endpoints and `_NoRedirectHandler` to fail-closed on 3xx redirects so `Authorization` headers
can never leak cross-origin), redacts secrets from all errors/reasons, enforces hard response
byte caps and total wall-clock deadlines on all HTTP paths, and reserves conservative pre-call
budget estimates fail-closed before sending requests.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re
import threading
import time
from typing import Any
import urllib.error
import urllib.parse
import urllib.request

from . import DEFAULT_ENV_FILE, DEFAULT_GATEWAY_BASE_URL, DEFAULT_MAX_COST_USD

# Conservative upper-bound USD per 1M tokens (input, output) for budget protection.
_MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "phanrouter-deepseek-v4.1-flash-1017": (0.30, 1.20),
    "phanrouter-PR-O-6.2-sol": (1.50, 6.00),
}
_DEFAULT_PRICING_PER_1M: tuple[float, float] = (1.50, 6.00)
DEFAULT_MAX_RESPONSE_BYTES = 4 * 1024 * 1024  # 4 MiB hard cap

_FENCED_JSON_RE = re.compile(r"```(?:json)?\s*(\{.*?\}|\[.*?\])\s*```", re.DOTALL | re.IGNORECASE)
_SECRET_SCRUB_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(?i)(authorization\s*[:=]\s*(?:bearer|basic)\s+)[^\s,;\]}&\"']+"), r"\1[REDACTED]"),
    (re.compile(r"(?i)\b((?:bearer|basic)\s+)[A-Za-z0-9._~+/=-]{6,}"), r"\1[REDACTED]"),
    (re.compile(r"(?<![A-Za-z0-9_])(?:sk|pk|rk)-(?:proj-|ant-|live-|test-|or-|svcacct-)?[A-Za-z0-9_-]{10,}"), "[REDACTED_KEY]"),
    (re.compile(r"(?i)(\b(?:api[_-]?key|token|secret|password|passwd)\s*[:=]\s*[\"']?)[^\s\"',;\]}&]+"), r"\1[REDACTED]"),
    (re.compile(r"([a-z][a-z0-9+.-]*://)([^/\s:@\"']+(?::[^/\s@\"']+)?)@", re.IGNORECASE), r"\1[REDACTED]@"),
)


class BudgetExceededError(RuntimeError):
    """Raised before sending an LLM request when the estimated cost cap would be breached."""


class RedirectBlockedError(RuntimeError):
    """Raised fail-closed when the gateway attempts an HTTP 3xx redirect."""


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Fail-closed redirect blocker preventing cross-origin Authorization leakage."""

    def redirect_request(  # type: ignore[override]
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> None:
        raise urllib.error.HTTPError(
            req.full_url,
            code,
            f"HTTP {code} redirect blocked fail-closed",
            headers,
            fp,
        )


def redact_secret_text(text: str, *, api_key: str = "", max_chars: int = 240) -> str:
    """Scrub API keys, auth headers, and token literals from HTTP error/reason strings."""
    out = str(text or "")
    if api_key:
        out = out.replace(api_key, "[REDACTED_API_KEY]")
        quoted = urllib.parse.quote(api_key, safe="")
        if quoted and quoted != api_key:
            out = out.replace(quoted, "[REDACTED_API_KEY]")
    for pat, repl in _SECRET_SCRUB_PATTERNS:
        out = pat.sub(repl, out)
    out = re.sub(r"[\r\n\t]+", " ", out).strip()
    if len(out) > max_chars:
        out = out[:max_chars] + "...[truncated]"
    return out


def load_gateway_api_key(
    env_file: str | Path = DEFAULT_ENV_FILE,
    env_var: str = "KAGGLE_PHANROUTER_API_KEY",
) -> str:
    """Read gateway API key from env or local secret env file without ever printing it."""
    val = os.environ.get(env_var, "").strip()
    if val:
        return val
    p = Path(env_file).expanduser()
    if p.is_file() and not p.is_symlink():
        for raw_line in p.read_text(encoding="utf-8", errors="replace").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[len("export ") :].strip()
            if line.startswith(f"{env_var}="):
                candidate = line.split("=", 1)[1].strip().strip("'\"")
                if candidate:
                    return candidate
    raise RuntimeError(f"Gateway API key {env_var} not found in environment or {p}")


def estimate_cost_usd(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    in_rate, out_rate = _MODEL_PRICING_PER_1M.get(model, _DEFAULT_PRICING_PER_1M)
    return (max(0, prompt_tokens) * in_rate + max(0, completion_tokens) * out_rate) / 1_000_000.0


def extract_json_payload(text: str) -> Any:
    """Robustly parse a JSON object/array from raw or markdown-fenced LLM output."""
    cleaned = (text or "").strip()
    if not cleaned:
        raise ValueError("Empty LLM response; expected JSON payload")
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    m = _FENCED_JSON_RE.search(cleaned)
    if m:
        return json.loads(m.group(1))

    # Balanced brace/bracket extraction fallback.
    for open_ch, close_ch in (("{", "}"), ("[", "]")):
        start = cleaned.find(open_ch)
        if start < 0:
            continue
        depth = 0
        in_str = False
        esc = False
        for i in range(start, len(cleaned)):
            ch = cleaned[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == open_ch:
                depth += 1
            elif ch == close_ch:
                depth -= 1
                if depth == 0:
                    candidate = cleaned[start : i + 1]
                    try:
                        return json.loads(candidate)
                    except json.JSONDecodeError:
                        break
    raise ValueError(f"Failed to parse JSON from LLM output (len={len(cleaned)})")


@dataclass
class UsageLedger:
    """Thread-safe token, latency, reservation, and estimated USD cost tracker."""

    max_cost_usd: float = DEFAULT_MAX_COST_USD
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    estimated_cost_usd: float = 0.0
    total_latency_s: float = 0.0
    by_model: dict[str, dict[str, Any]] = field(default_factory=dict)
    _reserved_cost_usd: float = field(default=0.0, repr=False, compare=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)

    def check_budget(self, *, estimated_additional_cost_usd: float = 0.0) -> None:
        add = max(0.0, float(estimated_additional_cost_usd))
        with self._lock:
            projected = self.estimated_cost_usd + self._reserved_cost_usd + add
            if self.estimated_cost_usd >= self.max_cost_usd or projected > self.max_cost_usd:
                raise BudgetExceededError(
                    f"Projected cost ${projected:.4f} (spent=${self.estimated_cost_usd:.4f}, "
                    f"reserved=${self._reserved_cost_usd:.4f}, next_est=${add:.4f}) "
                    f"exceeds budget cap ${self.max_cost_usd:.2f}"
                )

    def reserve_budget(self, *, model: str, estimated_prompt_tokens: int, max_completion_tokens: int) -> float:
        est = estimate_cost_usd(model, estimated_prompt_tokens, max_completion_tokens)
        with self._lock:
            projected = self.estimated_cost_usd + self._reserved_cost_usd + est
            if self.estimated_cost_usd >= self.max_cost_usd or projected > self.max_cost_usd:
                raise BudgetExceededError(
                    f"Projected cost ${projected:.4f} (spent=${self.estimated_cost_usd:.4f}, "
                    f"reserved=${self._reserved_cost_usd:.4f}, next_est=${est:.4f}) "
                    f"exceeds budget cap ${self.max_cost_usd:.2f}"
                )
            self._reserved_cost_usd += est
        return est

    def release_budget(self, reserved_usd: float) -> None:
        with self._lock:
            self._reserved_cost_usd = max(0.0, self._reserved_cost_usd - max(0.0, float(reserved_usd)))

    def record(self, *, model: str, prompt_tokens: int, completion_tokens: int, latency_s: float) -> float:
        cost = estimate_cost_usd(model, prompt_tokens, completion_tokens)
        with self._lock:
            self.calls += 1
            self.prompt_tokens += prompt_tokens
            self.completion_tokens += completion_tokens
            self.total_tokens += prompt_tokens + completion_tokens
            self.estimated_cost_usd += cost
            self.total_latency_s += latency_s
            slot = self.by_model.setdefault(
                model,
                {
                    "calls": 0,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "total_tokens": 0,
                    "estimated_cost_usd": 0.0,
                    "latency_s": 0.0,
                },
            )
            slot["calls"] += 1
            slot["prompt_tokens"] += prompt_tokens
            slot["completion_tokens"] += completion_tokens
            slot["total_tokens"] += prompt_tokens + completion_tokens
            slot["estimated_cost_usd"] = round(slot["estimated_cost_usd"] + cost, 6)
            slot["latency_s"] = round(slot["latency_s"] + latency_s, 3)
        return cost

    def snapshot(self) -> dict[str, Any]:
        """Capture current cumulative ledger counters to compute exact stage deltas."""
        return self.to_dict()

    def delta_since(self, before: dict[str, Any]) -> dict[str, Any]:
        """Return non-overlapping stage delta since `before = ledger.snapshot()`."""
        now = self.to_dict()
        b_models = before.get("by_model") or {}
        delta_models: dict[str, dict[str, Any]] = {}
        for m, cur in (now.get("by_model") or {}).items():
            prev = b_models.get(m) or {}
            d_calls = int(cur.get("calls", 0)) - int(prev.get("calls", 0))
            if d_calls <= 0:
                continue
            delta_models[m] = {
                "calls": d_calls,
                "prompt_tokens": max(0, int(cur.get("prompt_tokens", 0)) - int(prev.get("prompt_tokens", 0))),
                "completion_tokens": max(0, int(cur.get("completion_tokens", 0)) - int(prev.get("completion_tokens", 0))),
                "total_tokens": max(0, int(cur.get("total_tokens", 0)) - int(prev.get("total_tokens", 0))),
                "estimated_cost_usd": round(
                    max(0.0, float(cur.get("estimated_cost_usd", 0.0)) - float(prev.get("estimated_cost_usd", 0.0))),
                    6,
                ),
                "latency_s": round(
                    max(0.0, float(cur.get("latency_s", 0.0)) - float(prev.get("latency_s", 0.0))),
                    3,
                ),
            }
        return {
            "usage_scope": "stage_delta",
            "calls": max(0, int(now["calls"]) - int(before.get("calls", 0))),
            "prompt_tokens": max(0, int(now["prompt_tokens"]) - int(before.get("prompt_tokens", 0))),
            "completion_tokens": max(0, int(now["completion_tokens"]) - int(before.get("completion_tokens", 0))),
            "total_tokens": max(0, int(now["total_tokens"]) - int(before.get("total_tokens", 0))),
            "estimated_cost_usd": round(
                max(0.0, float(now["estimated_cost_usd"]) - float(before.get("estimated_cost_usd", 0.0))),
                6,
            ),
            "max_cost_usd": now["max_cost_usd"],
            "total_latency_s": round(
                max(0.0, float(now["total_latency_s"]) - float(before.get("total_latency_s", 0.0))),
                3,
            ),
            "by_model": delta_models,
        }

    def to_dict(self) -> dict[str, Any]:
        with self._lock:
            return {
                "usage_scope": "cumulative",
                "calls": self.calls,
                "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens,
                "total_tokens": self.total_tokens,
                "estimated_cost_usd": round(self.estimated_cost_usd, 6),
                "max_cost_usd": self.max_cost_usd,
                "total_latency_s": round(self.total_latency_s, 3),
                "by_model": json.loads(json.dumps(self.by_model)),
            }


@dataclass
class ChatResult:
    model: str
    content: str
    prompt_tokens: int
    completion_tokens: int
    latency_s: float
    estimated_cost_usd: float
    finish_reason: str = ""


class GatewayLLMClient:
    """Direct-intranet OpenAI-compatible client for GPU03 gateway (zero proxy, no redirects, non-AGY)."""

    def __init__(
        self,
        *,
        base_url: str = DEFAULT_GATEWAY_BASE_URL,
        api_key: str | None = None,
        env_file: str | Path = DEFAULT_ENV_FILE,
        timeout_s: float = 120.0,
        total_timeout_s: float | None = None,
        max_response_bytes: int = DEFAULT_MAX_RESPONSE_BYTES,
        max_retries: int = 2,
        max_cost_usd: float = DEFAULT_MAX_COST_USD,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self._api_key = api_key if api_key is not None else load_gateway_api_key(env_file=env_file)
        self.timeout_s = max(0.05, float(timeout_s))
        self.total_timeout_s = max(0.05, float(total_timeout_s) if total_timeout_s is not None else self.timeout_s)
        self.max_response_bytes = max(1024, int(max_response_bytes))
        self.max_retries = max(0, int(max_retries))
        self.ledger = UsageLedger(max_cost_usd=float(max_cost_usd))
        # Direct connection bypassing proxies AND blocking 3xx redirects fail-closed.
        self._opener = urllib.request.build_opener(
            urllib.request.ProxyHandler({}),
            _NoRedirectHandler(),
        )

    def _read_bounded_json(self, req: urllib.request.Request, *, deadline: float) -> dict[str, Any]:
        remaining = deadline - time.monotonic()
        if remaining <= 0.0:
            raise TimeoutError("Gateway wall-clock deadline exceeded")
        per_req_timeout = min(self.timeout_s, remaining)
        with self._opener.open(req, timeout=per_req_timeout) as resp:
            chunks: list[bytes] = []
            total = 0
            while True:
                if time.monotonic() > deadline:
                    raise TimeoutError("Gateway wall-clock deadline exceeded while reading response")
                to_read = min(65536, self.max_response_bytes - total + 1)
                chunk = resp.read(to_read)
                if not chunk:
                    break
                total += len(chunk)
                if total > self.max_response_bytes:
                    raise RuntimeError(
                        f"Gateway response exceeded max_response_bytes limit ({self.max_response_bytes} bytes)"
                    )
                chunks.append(chunk)
        raw_text = b"".join(chunks).decode("utf-8", errors="replace")
        parsed = json.loads(raw_text)
        if not isinstance(parsed, dict):
            raise ValueError("Gateway JSON response must be an object")
        return parsed

    def list_models(self) -> list[str]:
        deadline = time.monotonic() + min(15.0, self.total_timeout_s)
        req = urllib.request.Request(
            f"{self.base_url}/models",
            headers={"Authorization": f"Bearer {self._api_key}"},
            method="GET",
        )
        try:
            data = self._read_bounded_json(req, deadline=deadline)
        except urllib.error.HTTPError as exc:
            safe_reason = redact_secret_text(str(exc.reason), api_key=self._api_key)
            if 300 <= exc.code < 400:
                raise RedirectBlockedError(f"Gateway HTTP {exc.code}: {safe_reason}") from None
            raise RuntimeError(f"Gateway HTTP {exc.code}: {safe_reason}") from None
        except (urllib.error.URLError, TimeoutError, OSError, ValueError, RuntimeError) as exc:
            safe_msg = redact_secret_text(f"{type(exc).__name__}: {exc}", api_key=self._api_key)
            raise RuntimeError(f"Gateway list_models error: {safe_msg}") from None
        return [str(m.get("id")) for m in (data.get("data") or []) if isinstance(m, dict) and m.get("id")]

    def chat(
        self,
        *,
        model: str,
        messages: list[dict[str, str]],
        temperature: float = 0.0,
        max_tokens: int = 1024,
        response_format_json: bool = False,
    ) -> ChatResult:
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if response_format_json:
            payload["response_format"] = {"type": "json_object"}
        raw_body = json.dumps(payload, ensure_ascii=False).encode("utf-8")

        est_prompt_tokens = max(1, len(raw_body) // 3)
        reserved = self.ledger.reserve_budget(
            model=model,
            estimated_prompt_tokens=est_prompt_tokens,
            max_completion_tokens=max(0, int(max_tokens)),
        )
        deadline = time.monotonic() + self.total_timeout_s
        last_err: Exception | None = None
        try:
            for attempt in range(self.max_retries + 1):
                if time.monotonic() >= deadline:
                    raise TimeoutError("Gateway wall-clock deadline exceeded")
                t0 = time.monotonic()
                req = urllib.request.Request(
                    f"{self.base_url}/chat/completions",
                    data=raw_body,
                    headers={
                        "Authorization": f"Bearer {self._api_key}",
                        "Content-Type": "application/json",
                    },
                    method="POST",
                )
                try:
                    body = self._read_bounded_json(req, deadline=deadline)
                    latency = time.monotonic() - t0
                    choices = body.get("choices") or []
                    if not choices:
                        raise RuntimeError("Gateway response missing choices")
                    msg = choices[0].get("message") or {}
                    content = msg.get("content")
                    if content is None:
                        content = msg.get("reasoning_content") or ""
                    usage = body.get("usage") or {}
                    pt = int(usage.get("prompt_tokens") or 0)
                    ct = int(usage.get("completion_tokens") or 0)
                    cost = self.ledger.record(model=model, prompt_tokens=pt, completion_tokens=ct, latency_s=latency)
                    return ChatResult(
                        model=model,
                        content=str(content),
                        prompt_tokens=pt,
                        completion_tokens=ct,
                        latency_s=round(latency, 3),
                        estimated_cost_usd=cost,
                        finish_reason=str(choices[0].get("finish_reason") or ""),
                    )
                except urllib.error.HTTPError as exc:
                    safe_reason = redact_secret_text(str(exc.reason), api_key=self._api_key)
                    if 300 <= exc.code < 400:
                        raise RedirectBlockedError(f"Gateway HTTP {exc.code}: {safe_reason}") from None
                    last_err = RuntimeError(f"Gateway HTTP {exc.code}: {safe_reason}")
                    if exc.code == 400 and response_format_json and attempt == 0:
                        payload.pop("response_format", None)
                        raw_body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                        continue
                    if exc.code not in (429, 500, 502, 503, 504) or attempt >= self.max_retries:
                        raise last_err from None
                    remaining = deadline - time.monotonic()
                    if remaining <= 0.05:
                        raise TimeoutError("Gateway wall-clock deadline exceeded before retry") from None
                    time.sleep(min(1.5 * (attempt + 1), max(0.0, remaining - 0.05)))
                except (urllib.error.URLError, TimeoutError, OSError, ValueError, RuntimeError) as exc:
                    safe_msg = redact_secret_text(f"{type(exc).__name__}: {exc}", api_key=self._api_key)
                    last_err = RuntimeError(f"Gateway request error: {safe_msg}")
                    # Never retry hard response size limit breaches or wall-clock deadline timeouts
                    if isinstance(exc, TimeoutError) or "max_response_bytes" in str(exc) or attempt >= self.max_retries:
                        raise last_err from None
                    remaining = deadline - time.monotonic()
                    if remaining <= 0.05:
                        raise RuntimeError("Gateway wall-clock deadline exceeded before retry") from None
                    time.sleep(min(1.5 * (attempt + 1), max(0.0, remaining - 0.05)))
            raise RuntimeError(f"Gateway call failed after retries: {last_err}")
        finally:
            self.ledger.release_budget(reserved)
