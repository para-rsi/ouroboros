"""Host-owned JSONL synthesis with a per-run budget and workspace-only files."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from decimal import Decimal
from http.client import HTTPConnection, HTTPSConnection, HTTPException
import json
import math
import os
from pathlib import Path, PurePosixPath
import stat
from threading import BoundedSemaphore, Lock
import time
from urllib.parse import urlsplit
from uuid import uuid4

DEFAULT_BATCH_LLM = {
    "enabled": False,
    "endpoint_url": "http://172.28.4.3:4000/v1/chat/completions",
    "model": "qwen4-35b-a3b",
    "api_key_file": "",
    "max_requests_per_run": 500,
    "max_tokens_per_run": 2_000_000,
    "max_cost_usd": 5.0,
    "max_concurrency": 4,
    "timeout_sec": 120,
}
# Host allowance for the internal synthesis route, per prompt or generated token.
TOKEN_COST_USD = Decimal("0.0000025")
_MAX_LINE_BYTES = 1024**2


class BatchLLMError(ValueError):
    def __init__(self, code, message, status=400):
        super().__init__(message)
        self.code, self.status = code, status


def resolve_batch_llm(raw):
    if not isinstance(raw, dict) or set(raw) - DEFAULT_BATCH_LLM.keys():
        raise ValueError("batch_llm must contain only supported settings")
    config = {**DEFAULT_BATCH_LLM, **raw}
    if type(config["enabled"]) is not bool:
        raise ValueError("batch_llm.enabled must be boolean")
    for key in ("endpoint_url", "model", "api_key_file"):
        value = config[key]
        if not isinstance(value, str) or (key != "api_key_file" and not value.strip()):
            raise ValueError(f"batch_llm.{key} must be a string")
    endpoint = urlsplit(config["endpoint_url"])
    if (endpoint.scheme not in {"http", "https"} or not endpoint.hostname or endpoint.username is not None
            or endpoint.fragment or not endpoint.path or endpoint.port == 0):
        raise ValueError("batch_llm.endpoint_url must be an HTTP(S) endpoint without user information")
    for key in ("max_requests_per_run", "max_tokens_per_run", "max_concurrency"):
        value = config[key]
        if type(value) is not int or value < (1 if key == "max_concurrency" else 0):
            raise ValueError(f"batch_llm.{key} must be a valid integer limit")
    for key in ("max_cost_usd", "timeout_sec"):
        value = config[key]
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0 or (key == "timeout_sec" and value == 0):
            raise ValueError(f"batch_llm.{key} must be a valid numeric limit")
    return config


@contextmanager
def _workspace_parent(root, name):
    if not isinstance(name, str) or not name or "\x00" in name:
        raise BatchLLMError("batch_llm_invalid_path", "workspace path is required")
    path = PurePosixPath(name)
    if path.is_absolute() and path.is_relative_to("/work"):
        path = path.relative_to("/work")
    if path.is_absolute() or not path.parts or ".." in path.parts:
        raise BatchLLMError("batch_llm_invalid_path", "path must be inside /work")
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    fd = os.open(root, flags)
    try:
        for part in path.parts[:-1]:
            next_fd = os.open(part, flags, dir_fd=fd)
            os.close(fd)
            fd = next_fd
        yield fd, path.name
    finally:
        os.close(fd)


class BatchLLM:
    """Reserve worst-case request allowance before fan-out and settle trusted usage."""

    def __init__(self, run, work, config, *, deadline=float("inf"), clock=time.time):
        self.work = Path(work)
        self.config = config
        self.deadline, self.clock = deadline, clock
        self.ledger = Path(run) / "batch_llm_ledger.jsonl"
        self.lock = Lock()
        self.limit = BoundedSemaphore(config["max_concurrency"])
        self.used_requests = self.used_tokens = 0
        self.budget = Decimal(str(config["max_cost_usd"]))
        self.overrun = False
        # A reservation left without settlement after a crash remains charged.
        if self.ledger.is_file():
            with self.ledger.open(encoding="utf-8") as stream:
                for line in stream:
                    row = json.loads(line)
                    self.used_requests += row["requests_delta"]
                    self.used_tokens += row["tokens_delta"]
                    self.overrun |= row.get("usage_overrun", False)

    def _event(self, batch_id, event, requests, tokens, **fields):
        row = dict(batch_id=batch_id, event=event, at=self.clock(), requests_delta=requests,
                   tokens_delta=tokens, cost_delta_usd=str(TOKEN_COST_USD * tokens), **fields)
        with self.ledger.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        self.used_requests += requests
        self.used_tokens += tokens

    def status(self):
        with self.lock:
            return dict(ok=True, enabled=True, model=self.config["model"],
                        requests_used=self.used_requests, tokens_used=self.used_tokens,
                        cost_usd=float(TOKEN_COST_USD * self.used_tokens), usd_per_million_tokens=float(TOKEN_COST_USD * 1_000_000),
                        max_requests_per_run=self.config["max_requests_per_run"],
                        max_tokens_per_run=self.config["max_tokens_per_run"],
                        max_cost_usd=self.config["max_cost_usd"], max_concurrency=self.config["max_concurrency"],
                        usage_overrun=self.overrun)

    def _reserve(self, batch_id, requests, tokens):
        with self.lock:
            if self.overrun:
                raise BatchLLMError("batch_llm_usage_overrun", "upstream exceeded its reserved token allowance", 429)
            checks = (
                (self.used_requests + requests > self.config["max_requests_per_run"], "requests"),
                (self.used_tokens + tokens > self.config["max_tokens_per_run"], "tokens"),
                (TOKEN_COST_USD * (self.used_tokens + tokens) > self.budget, "cost"),
            )
            for exceeded, cap in checks:
                if exceeded:
                    raise BatchLLMError(f"batch_llm_{cap}_limit", f"batch LLM {cap} budget exceeded", 429)
            self._event(batch_id, "reserved", requests, tokens)

    def _infer(self, identity, prompt, system, temperature, max_tokens, json_mode, reserved, key):
        messages = ([{"role": "system", "content": system}] if system else [])
        messages.append({"role": "user", "content": prompt})
        request = dict(model=self.config["model"], messages=messages, temperature=temperature, max_tokens=max_tokens)
        if json_mode:
            request["response_format"] = {"type": "json_object"}
        headers = {"Content-Type": "application/json"}
        if key:
            headers["Authorization"] = f"Bearer {key}"
        endpoint = urlsplit(self.config["endpoint_url"])
        transport = HTTPSConnection if endpoint.scheme == "https" else HTTPConnection
        path = endpoint.path + (f"?{endpoint.query}" if endpoint.query else "")
        with self.limit:
            remaining = self.deadline - self.clock()
            if remaining <= 0 or self.overrun:
                return {"id": identity, "ok": False, "error": "batch_llm_stopped"}, 0, False, False
            conn = transport(endpoint.hostname, endpoint.port, timeout=min(self.config["timeout_sec"], remaining))
            try:
                conn.request("POST", path, body=json.dumps(request).encode(), headers=headers)
                with conn.getresponse() as response:
                    if response.status != 200:
                        return {"id": identity, "ok": False, "error": f"upstream_http_{response.status}"}, reserved, True, False
                    data = json.loads(response.read(8 * _MAX_LINE_BYTES))
                usage = data["usage"]
                used = usage.get("total_tokens")
                if used is None:
                    used = usage["prompt_tokens"] + usage["completion_tokens"]
                if type(used) is not int or used < 0:
                    raise ValueError
                if used > reserved:
                    with self.lock:
                        self.overrun = True
                    return {"id": identity, "ok": False, "error": "batch_llm_usage_overrun"}, used, True, True
                text = data["choices"][0]["message"]["content"]
                if not isinstance(text, str):
                    raise ValueError
            except (OSError, HTTPException, ValueError, KeyError, IndexError, TypeError, AttributeError):
                return {"id": identity, "ok": False, "error": "batch_llm_upstream_error"}, reserved, True, False
            finally:
                conn.close()
        return {"id": identity, "ok": True, "text": text, "usage": {"total_tokens": used}}, used, True, False

    def _read_inputs(self, fd, filename, system, max_tokens):
        raw = os.open(filename, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=fd)
        with os.fdopen(raw, "rb") as stream:
            if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                raise BatchLLMError("batch_llm_invalid_path", "input must be a workspace JSONL file")
            rows = []
            system_size = len(system.encode())
            total_reserved = 0
            while line := stream.readline(_MAX_LINE_BYTES + 1):
                if len(line) > _MAX_LINE_BYTES:
                    raise BatchLLMError("batch_llm_invalid_input", "JSONL line exceeds 1 MiB")
                if not line.strip():
                    continue
                if len(rows) >= self.config["max_requests_per_run"]:
                    raise BatchLLMError("batch_llm_requests_limit", "batch LLM requests budget exceeded", 429)
                try:
                    row = json.loads(line)
                    prompt = row["prompt"]
                    identity = row.get("id", len(rows) + 1)
                    if not isinstance(prompt, str) or not prompt or type(identity) not in (str, int):
                        raise ValueError
                    # UTF-8 bytes bound the supported route's byte-fallback tokenizer.
                    reserved = len(prompt.encode()) + system_size + 128 + max_tokens
                except (ValueError, AttributeError, KeyError, TypeError):
                    raise BatchLLMError("batch_llm_invalid_input", "each JSONL row requires a prompt and optional string or integer id") from None
                total_reserved += reserved
                if total_reserved > self.config["max_tokens_per_run"]:
                    raise BatchLLMError("batch_llm_tokens_limit", "batch LLM tokens budget exceeded", 429)
                rows.append((identity, prompt, reserved))
        if not rows:
            raise BatchLLMError("batch_llm_invalid_input", "input JSONL has no prompts")
        return rows

    def run(self, payload):
        system = payload.get("system", "")
        temperature = payload.get("temperature", 0.0)
        max_tokens = payload.get("max_tokens", 512)
        json_mode = payload.get("json_mode", False)
        if (not isinstance(system, str) or type(max_tokens) is not int or max_tokens < 1
                or type(json_mode) is not bool or type(temperature) not in (int, float)
                or not 0 <= temperature <= 2):
            raise BatchLLMError("batch_llm_invalid_options", "invalid synthesis options")
        if self.clock() >= self.deadline:
            raise BatchLLMError("batch_llm_deadline", "research deadline has passed", 403)
        try:
            with _workspace_parent(self.work, payload.get("input")) as (source_fd, source_name):
                rows = self._read_inputs(source_fd, source_name, system, max_tokens)
            with _workspace_parent(self.work, payload.get("output")) as (output_fd, output_name):
                return self._write_batch(rows, output_fd, output_name, system, temperature, max_tokens, json_mode)
        except (OSError, UnicodeError):
            raise BatchLLMError("batch_llm_workspace_error", "batch JSONL must use readable and writable workspace files") from None

    def _write_batch(self, rows, fd, filename, system, temperature, max_tokens, json_mode):
        key = None
        if self.config["api_key_file"]:
            from .model_relay import read_single_line_key_file
            try:
                key = read_single_line_key_file(self.config["api_key_file"])
            except (ValueError, OSError):
                raise BatchLLMError("batch_llm_key_unavailable", "batch LLM key is unavailable", 503) from None
        batch_id = uuid4().hex
        pending = sum(row[2] for row in rows)
        temporary = f".batch-llm-{batch_id}.jsonl"
        raw = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644, dir_fd=fd)
        try:
            with os.fdopen(raw, "w", encoding="utf-8") as out:
                self._reserve(batch_id, len(rows), pending)

                def run_row(row):
                    identity, prompt, reserved = row
                    return self._infer(identity, prompt, system, temperature, max_tokens, json_mode, reserved, key)

                used = sent = failed = 0
                overrun = False
                with ThreadPoolExecutor(max_workers=min(len(rows), self.config["max_concurrency"])) as pool:
                    for result, tokens, attempted, exceeded in pool.map(run_row, rows):
                        used += tokens
                        sent += attempted
                        failed += not result["ok"]
                        overrun |= exceeded
                        out.write(json.dumps(result, ensure_ascii=False) + "\n")
            with self.lock:
                self._event(batch_id, "settled", sent - len(rows), used - pending,
                            failed=failed, usage_overrun=overrun)
            os.replace(temporary, filename, src_dir_fd=fd, dst_dir_fd=fd)
        finally:
            try:
                os.unlink(temporary, dir_fd=fd)
            except FileNotFoundError:
                pass
        return dict(ok=failed == 0, batch_id=batch_id, requests=sent, failed=failed,
                    tokens=used, cost_usd=float(TOKEN_COST_USD * used), output=filename,
                    **({"http_status": 502, "error_code": "batch_llm_partial_failure"} if failed else {}))
