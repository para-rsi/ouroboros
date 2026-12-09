"""Pure-plumbing SSE stream usage accounting and disconnect cancellation."""

from __future__ import annotations

from contextlib import contextmanager, suppress
import json
import os
import select
import socket
from threading import Event, Thread

MAX_EVENT = 1024 * 1024


def _counts(usage, fields, details) -> tuple[dict[str, int], bool]:
    result: dict[str, int] = {}
    invalid = False
    for key, source in fields.items():
        if source in usage and usage[source] is not None:
            value = usage[source]
            if type(value) is int and value >= 0:
                result[key] = value
            else:
                invalid = True
    for key, (section, name) in details.items():
        if section in usage and usage[section] is not None:
            doc = usage[section]
            if not isinstance(doc, dict):
                invalid = True
                continue
            if name in doc and doc[name] is not None:
                value = doc[name]
                if type(value) is int and value >= 0:
                    result[key] = value
                else:
                    invalid = True
    return result, invalid


class StreamUsage:
    """Read accounting fields from an SSE stream without delaying forwarding."""

    def __init__(self, endpoint: str):
        self.endpoint = endpoint
        self.tail = b""
        self.data: list[bytes] = []
        self.size = 0
        self.skipping = self.completed = self.chat_finished = self.chat_usage = False
        self.usage_invalid = False
        self.generated_output = False
        self.event = self.response_id = self.model = None
        self.seen_models: set[str] = set()
        self.usage: dict[str, int] = {}
        self._anthropic_raw_input: int | None = None
        self._anthropic_cache_read: int = 0
        self._anthropic_cache_write: int = 0
        self._anthropic_delta_output_seen: bool = False

    def has_model_mismatch(self, accepted_models) -> bool:
        return any(m not in accepted_models for m in self.seen_models)

    def feed(self, chunk: bytes) -> None:
        *lines, self.tail = (self.tail + chunk).split(b"\n")
        for line in lines:
            if not self.skipping and self.size + len(line) > MAX_EVENT:
                self.skipping = True
                self.data.clear()
            if line.rstrip(b"\r") == b"":
                if self.data and not self.skipping:
                    self._event(b"\n".join(self.data))
                self.data.clear()
                self.size, self.skipping, self.event = 0, False, None
            elif not self.skipping:
                field, _, value = line.rstrip(b"\r").partition(b":")
                self.size += len(line)
                if field == b"data":
                    self.data.append(value.removeprefix(b" "))
                elif field == b"event":
                    self.event = value.strip().decode(errors="replace")
        if len(self.tail) > MAX_EVENT:
            self.tail = b""
            self.skipping = True
            self.data.clear()

    def _event(self, data: bytes) -> None:
        if data == b"[DONE]":
            if self.endpoint == "/v1/chat/completions":
                self.completed = self.chat_finished
            return
        try:
            event = json.loads(data)
        except (ValueError, RecursionError):
            return
        if not isinstance(event, dict):
            return
        kind = str(event.get("type") or self.event or "")
        if self.endpoint == "/v1/responses":
            if kind.startswith((
                "response.output_",
                "response.content_",
                "response.function_call",
                "response.reasoning",
                "response.refusal",
                "response.text",
                "response.audio",
            )):
                self.generated_output = True
            doc = event.get("response")
            if isinstance(doc, dict):
                self._identifiers(doc)
                if isinstance(doc.get("output"), list) and len(doc["output"]) > 0:
                    self.generated_output = True
                if kind == "response.completed" and doc.get("status") in (None, "completed"):
                    self.generated_output = True
                    if "usage" in doc and doc.get("usage") is not None:
                        self._openai(doc.get("usage"))
                    self.completed = True
        elif self.endpoint == "/v1/chat/completions":
            self._identifiers(event)
            if isinstance(event.get("choices"), list):
                for choice in event["choices"]:
                    if not isinstance(choice, dict):
                        continue
                    if choice.get("finish_reason"):
                        self.chat_finished = True
                        self.generated_output = True
                    for container_key in ("delta", "message"):
                        part = choice.get(container_key)
                        if isinstance(part, dict) and any(
                            part.get(k)
                            for k in ("content", "reasoning", "reasoning_content", "refusal", "tool_calls", "function_call")
                        ):
                            self.generated_output = True
            if "usage" in event and event.get("usage") is not None:
                self._openai(event.get("usage"), chat=True)
            self.chat_usage = (not self.usage_invalid) and "input_tokens" in self.usage and "output_tokens" in self.usage
        elif kind == "message_start" and isinstance(event.get("message"), dict):
            self._identifiers(event["message"])
            self._anthropic(event["message"].get("usage"), final_delta=False)
        elif kind in ("content_block_start", "content_block_delta", "content_block_stop"):
            self.generated_output = True
        elif kind == "message_delta":
            self.generated_output = True
            self._anthropic(event.get("usage"), final_delta=True)
        elif kind == "message_stop":
            self.generated_output = True
            if not self._anthropic_delta_output_seen:
                self.usage_invalid = True
            self.completed = True

    def _identifiers(self, doc: dict) -> None:
        if isinstance(doc.get("id"), str) and doc["id"]:
            self.response_id = doc["id"]
        if isinstance(doc.get("model"), str) and doc["model"]:
            self.model = doc["model"]
            self.seen_models.add(doc["model"])

    def _openai(self, usage, *, chat: bool = False) -> None:
        if not isinstance(usage, dict):
            self.usage_invalid = True
            return
        source, target = ("prompt", "completion") if chat else ("input", "output")
        counts, invalid = _counts(
            usage,
            {"input_tokens": f"{source}_tokens", "output_tokens": f"{target}_tokens"},
            {
                "cached_input_tokens": (f"{source}_tokens_details", "cached_tokens"),
                "cache_write_input_tokens": (f"{source}_tokens_details", "cache_write_tokens"),
                "reasoning_output_tokens": (f"{target}_tokens_details", "reasoning_tokens"),
            },
        )
        if invalid:
            self.usage_invalid = True
            return
        self.usage.update(counts)

    def _anthropic(self, usage, *, final_delta: bool = False) -> None:
        if final_delta:
            if not isinstance(usage, dict) or "output_tokens" not in usage or usage.get("output_tokens") is None:
                self.usage_invalid = True
                return
        if usage is None:
            return
        if not isinstance(usage, dict):
            self.usage_invalid = True
            return
        counts, invalid = _counts(
            usage,
            {
                "input_tokens": "input_tokens",
                "output_tokens": "output_tokens",
                "cached_input_tokens": "cache_read_input_tokens",
                "cache_write_input_tokens": "cache_creation_input_tokens",
            },
            {},
        )
        if invalid:
            self.usage_invalid = True
            return
        if "input_tokens" in counts:
            self._anthropic_raw_input = counts["input_tokens"]
        if "cached_input_tokens" in counts:
            self._anthropic_cache_read = counts["cached_input_tokens"]
            self.usage["cached_input_tokens"] = self._anthropic_cache_read
        if "cache_write_input_tokens" in counts:
            self._anthropic_cache_write = counts["cache_write_input_tokens"]
            self.usage["cache_write_input_tokens"] = self._anthropic_cache_write
        if "output_tokens" in counts:
            self.usage["output_tokens"] = counts["output_tokens"]
            if final_delta:
                self._anthropic_delta_output_seen = True
        if self._anthropic_raw_input is not None:
            self.usage["input_tokens"] = (
                self._anthropic_raw_input + self._anthropic_cache_read + self._anthropic_cache_write
            )

    def receipt(self, cancelled: bool, *, http_complete: bool = True) -> dict:
        unterminated = bool(self.tail.strip() or self.data)
        complete = bool(
            not cancelled
            and http_complete
            and not unterminated
            and (self.completed or (self.chat_finished and self.chat_usage))
        )
        return {
            "upstream_response_id": self.response_id,
            "upstream_model": self.model,
            "usage": self.usage or None,
            "stream_complete": complete,
        }


@contextmanager
def cancel_on_disconnect(downstream, response):
    """Interrupt a stalled upstream read if the downstream connection closes."""
    cancelled = Event()
    stop, wake = socket.socketpair()
    with socket.socket(fileno=os.dup(response.fileno())) as upstream, stop, wake:
        poll = select.poll()
        poll.register(downstream, select.POLLHUP | select.POLLERR)
        poll.register(stop, select.POLLIN)

        def watch():
            if downstream.fileno() in dict(poll.poll()):
                cancelled.set()
                with suppress(OSError):
                    upstream.shutdown(socket.SHUT_RDWR)

        thread = Thread(target=watch, daemon=True)
        thread.start()
        try:
            yield cancelled
        finally:
            wake.sendall(b"x")
            thread.join()
