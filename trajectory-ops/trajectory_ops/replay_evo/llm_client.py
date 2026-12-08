"""Non-AGY OpenAI-compatible HTTP client for GPU03 gateway with strict budget guard.

Uses pure Python stdlib (`urllib.request` with `ProxyHandler({})` to bypass proxies
on intranet endpoints), never logs or serializes API keys, tracks exact token usage
and conservative USD cost estimates, and fails closed if `max_cost_usd` is exceeded.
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
import urllib.request

from . import DEFAULT_ENV_FILE, DEFAULT_GATEWAY_BASE_URL, DEFAULT_MAX_COST_USD

# Conservative upper-bound USD per 1M tokens (input, output) for budget protection.
_MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "phanrouter-deepseek-v4.1-flash-1017": (0.30, 1.20),
    "phanrouter-PR-O-6.2-sol": (1.50, 6.00),
}
_DEFAULT_PRICING_PER_1M: tuple[float, float] = (1.50, 6.00)

_FENCED_JSON_RE = re.compile(r"```(?:json)?\s*(\{.*?\}|\[.*?\])\s*```", re.DOTALL | re.IGNORECASE)


class BudgetExceededError(RuntimeError):
    """Raised before sending an LLM request when the estimated cost cap would be breached."""


def load_gateway_api_key(
    env_file: str | Path = DEFAULT_ENV_FILE,
    env_var: str = "KAGGLE_PHANROUTER_API_KEY",
) -> str:
    """Read gateway API key from env or local secret env file without ever printing it."""
    val = os.environ.get(env_var, "").strip()
    if val:
        return val
    p = Path(env_file).expanduser()
    if p.is_file():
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
    """Thread-safe token, latency, and estimated USD cost tracker."""

    max_cost_usd: float = DEFAULT_MAX_COST_USD
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    estimated_cost_usd: float = 0.0
    total_latency_s: float = 0.0
    by_model: dict[str, dict[str, Any]] = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)

    def check_budget(self) -> None:
        with self._lock:
            if self.estimated_cost_usd >= self.max_cost_usd:
                raise BudgetExceededError(
                    f"Estimated cost ${self.estimated_cost_usd:.4f} reached budget cap ${self.max_cost_usd:.2f}"
                )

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

    def to_dict(self) -> dict[str, Any]:
        with self._lock:
            return {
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
    """Direct-intranet OpenAI-compatible client for GPU03 gateway (zero proxy, non-AGY)."""

    def __init__(
        self,
        *,
        base_url: str = DEFAULT_GATEWAY_BASE_URL,
        api_key: str | None = None,
        env_file: str | Path = DEFAULT_ENV_FILE,
        timeout_s: float = 90.0,
        max_retries: int = 2,
        max_cost_usd: float = DEFAULT_MAX_COST_USD,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self._api_key = api_key if api_key is not None else load_gateway_api_key(env_file=env_file)
        self.timeout_s = float(timeout_s)
        self.max_retries = max(0, int(max_retries))
        self.ledger = UsageLedger(max_cost_usd=float(max_cost_usd))
        # Direct connection bypassing any HTTP(S)_PROXY env vars for intranet gateway.
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def list_models(self) -> list[str]:
        req = urllib.request.Request(
            f"{self.base_url}/models",
            headers={"Authorization": f"Bearer {self._api_key}"},
            method="GET",
        )
        with self._opener.open(req, timeout=min(15.0, self.timeout_s)) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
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
        self.ledger.check_budget()
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if response_format_json:
            payload["response_format"] = {"type": "json_object"}
        raw_body = json.dumps(payload, ensure_ascii=False).encode("utf-8")

        last_err: Exception | None = None
        for attempt in range(self.max_retries + 1):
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
                with self._opener.open(req, timeout=self.timeout_s) as resp:
                    body = json.loads(resp.read().decode("utf-8", errors="replace"))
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
                last_err = RuntimeError(f"Gateway HTTP {exc.code}: {exc.reason}")
                # Retry only on 429 or 5xx, or strip response_format on 400.
                if exc.code == 400 and response_format_json and attempt == 0:
                    payload.pop("response_format", None)
                    raw_body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                    continue
                if exc.code not in (429, 500, 502, 503, 504) or attempt >= self.max_retries:
                    raise last_err from None
                time.sleep(1.5 * (attempt + 1))
            except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
                last_err = RuntimeError(f"Gateway request error: {type(exc).__name__}: {exc}")
                if attempt >= self.max_retries:
                    raise last_err from None
                time.sleep(1.5 * (attempt + 1))
        raise RuntimeError(f"Gateway call failed after retries: {last_err}")
