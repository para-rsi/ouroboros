"""Pure-plumbing SSE stream usage accounting and disconnect cancellation."""

from __future__ import annotations

from contextlib import contextmanager, suppress
import json
import os
import select
import socket
from threading import Event, Thread

MAX_EVENT = 1024 * 1024


def _counts(usage, fields, details):
    result = {key: usage.get(source) for key, source in fields.items()}
    for key, (section, name) in details.items():
        doc = usage.get(section)
        result[key] = doc.get(name) if isinstance(doc, dict) else None
    return {key: value for key, value in result.items() if type(value) is int and value >= 0}


class StreamUsage:
    """Read accounting fields from an SSE stream without delaying forwarding."""

    def __init__(self, endpoint: str):
        self.endpoint = endpoint
        self.tail = b""
        self.data: list[bytes] = []
        self.size = 0
        self.skipping = self.completed = self.chat_finished = self.chat_usage = False
        self.event = self.response_id = self.model = None
        self.usage: dict[str, int] = {}
        self._anthropic_raw_input: int | None = None
        self._anthropic_cache_read: int = 0
        self._anthropic_cache_write: int = 0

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
        kind = event.get("type") or self.event
        if self.endpoint == "/v1/responses":
            doc = event.get("response")
            if isinstance(doc, dict):
                self._identifiers(doc)
                if kind == "response.completed" and doc.get("status") in (None, "completed"):
                    self._openai(doc.get("usage"))
                    self.completed = True
        elif self.endpoint == "/v1/chat/completions":
            self._identifiers(event)
            if isinstance(event.get("choices"), list):
                self.chat_finished |= any(
                    isinstance(choice, dict) and bool(choice.get("finish_reason"))
                    for choice in event["choices"]
                )
            self._openai(event.get("usage"), chat=True)
            self.chat_usage = "input_tokens" in self.usage and "output_tokens" in self.usage
        elif kind == "message_start" and isinstance(event.get("message"), dict):
            self._identifiers(event["message"])
            self._anthropic(event["message"].get("usage"))
        elif kind == "message_delta":
            self._anthropic(event.get("usage"))
        elif kind == "message_stop":
            self.completed = True

    def _identifiers(self, doc: dict) -> None:
        if isinstance(doc.get("id"), str) and doc["id"]:
            self.response_id = doc["id"]
        if isinstance(doc.get("model"), str) and doc["model"]:
            self.model = doc["model"]

    def _openai(self, usage, *, chat: bool = False) -> None:
        if isinstance(usage, dict):
            source, target = ("prompt", "completion") if chat else ("input", "output")
            self.usage.update(
                _counts(
                    usage,
                    {"input_tokens": f"{source}_tokens", "output_tokens": f"{target}_tokens"},
                    {
                        "cached_input_tokens": (f"{source}_tokens_details", "cached_tokens"),
                        "cache_write_input_tokens": (f"{source}_tokens_details", "cache_write_tokens"),
                        "reasoning_output_tokens": (f"{target}_tokens_details", "reasoning_tokens"),
                    },
                )
            )

    def _anthropic(self, usage) -> None:
        if isinstance(usage, dict):
            counts = _counts(
                usage,
                {
                    "input_tokens": "input_tokens",
                    "output_tokens": "output_tokens",
                    "cached_input_tokens": "cache_read_input_tokens",
                    "cache_write_input_tokens": "cache_creation_input_tokens",
                },
                {},
            )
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
            if self._anthropic_raw_input is not None:
                self.usage["input_tokens"] = (
                    self._anthropic_raw_input + self._anthropic_cache_read + self._anthropic_cache_write
                )

    def receipt(self, cancelled: bool) -> dict:
        if self.tail and not self.skipping:
            self.feed(b"\n\n")
        complete = bool(not cancelled and (self.completed or (self.chat_finished and self.chat_usage)))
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
