"""SSE streaming token-usage accumulator and client-disconnect helpers for ModelRelay."""
import json, select

MAX_EVENT = 4 * 1024 * 1024


def _counts(usage: dict | None) -> tuple[int, int, int, int]:
    if not isinstance(usage, dict):
        return 0, 0, 0, 0
    inp = int(usage.get("input_tokens") or usage.get("prompt_tokens") or 0)
    out = int(usage.get("output_tokens") or usage.get("completion_tokens") or 0)
    details = usage.get("input_tokens_details") or usage.get("prompt_tokens_details") or {}
    cached = int(usage.get("cache_read_input_tokens") or usage.get("cached_input_tokens")
                 or details.get("cached_tokens") or 0)
    cwrite = int(usage.get("cache_creation_input_tokens") or usage.get("cache_write_input_tokens")
                 or usage.get("cache_write_tokens") or details.get("cache_write_tokens") or 0)
    return max(0, inp), max(0, out), max(0, cached), max(0, cwrite)


class StreamUsage:
    def __init__(self):
        self.buf, self.events = bytearray(), 0
        self.pending = bytearray()
        self.anthropic = {}
        self.input_tokens = self.output_tokens = self.cached_tokens = self.cache_write_tokens = self.reasoning_tokens = 0
        self.model = self.error = self.response_id = None

    def feed(self, chunk: bytes) -> None:
        if not chunk:
            return
        self.buf.extend(chunk)
        while b"\n" in self.buf:
            idx = self.buf.index(b"\n")
            line = bytes(self.buf[:idx]).strip()
            del self.buf[: idx + 1]
            if not line:
                self.pending.clear()
            if not line.startswith(b"data:"):
                continue
            payload = line[5:].strip()
            if payload == b"[DONE]":
                continue
            # SSE can split a JSON event over several data lines.
            if self.pending:
                self.pending.extend(b"\n")
            self.pending.extend(payload)
            try:
                obj = json.loads(self.pending)
            except ValueError:
                if len(self.pending) > MAX_EVENT:
                    self.pending.clear()
                continue
            self.pending.clear()
            if isinstance(obj, dict):
                self.observe(obj)

    def observe(self, obj: dict) -> None:
        self.events += 1
        kind = obj.get("type")
        doc = obj.get("response") or obj.get("message") or obj
        if not isinstance(doc, dict):
            doc = obj
        self.model = self.model or doc.get("model")
        self.response_id = self.response_id or doc.get("id")
        if kind in ("error", "response.failed"):
            err = obj.get("error") or doc.get("error") or obj
            self.error = str(err.get("message") if isinstance(err, dict) else err)[:300]
        usage = doc.get("usage") or obj.get("usage")
        if not isinstance(usage, dict):
            return
        if kind in ("message_start", "message_delta") or doc.get("type") == "message":
            self.anthropic.update(usage)
            usage = self.anthropic
        inp, out, cached, writes = _counts(usage)
        if self.anthropic:
            # Anthropic excludes both cache buckets from input_tokens.
            inp += cached + writes
        self.input_tokens = max(self.input_tokens, inp)
        self.output_tokens = max(self.output_tokens, out)
        self.cached_tokens = max(self.cached_tokens, cached)
        self.cache_write_tokens = max(self.cache_write_tokens, writes)
        details = usage.get("output_tokens_details") or usage.get("completion_tokens_details") or {}
        self.reasoning_tokens = max(self.reasoning_tokens, int(details.get("reasoning_tokens") or 0))

    def finalize(self) -> dict:
        if self.buf:
            self.feed(b"\n")
        return {"input_tokens": self.input_tokens, "output_tokens": self.output_tokens, "cached_tokens": self.cached_tokens, "cache_write_tokens": self.cache_write_tokens, "reasoning_tokens": self.reasoning_tokens, "events": self.events, "model": self.model, "error": self.error, "response_id": self.response_id}

def cancel_on_disconnect(client_sock, upstream_conn) -> bool:
    if client_sock is not None:
        try:
            if select.select([client_sock], [], [], 0.0)[0] and not client_sock.recv(1, 2):
                upstream_conn.close()
                return True
        except OSError:
            pass
    return False
