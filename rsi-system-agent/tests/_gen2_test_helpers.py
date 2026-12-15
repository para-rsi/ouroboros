"""Shared isolated test fixtures for Gen 2 Unix socket, SSE stream, and scripted Docker turns."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess

from integrations.gen2_thin.model_relay import UnixHTTPConnection

PI_NODE_24 = Path("/mnt/zt/disk4/runtimes/node-v24.21.0/bin/node")
PI_ROOT = Path("/mnt/zt/disk4/runtimes/pi-1.8.0")
HAS_PI_JITI = PI_NODE_24.is_file() and (PI_ROOT / "node_modules/jiti").is_dir()


class FakeClock:
    def __init__(self, start: float = 1_750_000_000.0):
        self.now = float(start)

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += float(seconds)


def jiti_bootstrap_js() -> str:
    return f"""
const {{ createJiti }} = require({json.dumps(str(PI_ROOT / "node_modules/jiti"))});
const jiti = createJiti({json.dumps(str(PI_ROOT / "package.json"))}, {{
  interopDefault: true,
  alias: {{
    "@earendil-works/pi-coding-agent": {json.dumps(str(PI_ROOT / "node_modules/@earendil-works/pi-coding-agent/dist/index.js"))},
    "@earendil-works/pi-ai": {json.dumps(str(PI_ROOT / "node_modules/@earendil-works/pi-ai/dist/index.js"))},
    "typebox": {json.dumps(str(PI_ROOT / "node_modules/typebox/build/index.mjs"))},
  }},
}});
"""


def isolated_node_env(tmp_path: Path, extra: dict[str, str] | None = None) -> dict[str, str]:
    home = tmp_path / "isolated_home"
    home.mkdir(parents=True, exist_ok=True)
    env = {
        "PATH": "/usr/local/bin:/usr/bin:/bin",
        "HOME": str(home),
        "TMPDIR": str(tmp_path),
        "NO_PROXY": "127.0.0.1,localhost",
        "PI_OFFLINE": "1",
        "PI_SKIP_VERSION_CHECK": "1",
    }
    if extra:
        env.update(extra)
    return env


JS_CHECK_TRUNCATION_NON_OVERLAP = """
function checkTruncationNonOverlap(orig, head, tail) {
  const origBytes = Buffer.byteLength(orig, "utf-8");
  const headEnd = Buffer.byteLength(head, "utf-8");
  const tailStart = origBytes - Buffer.byteLength(tail, "utf-8");
  const headComplete = head.split("\\n").filter((l) => /^\\d{3}$/.test(l));
  const tailComplete = tail.split("\\n").filter((l) => /^\\d{3}$/.test(l));
  const headSet = new Set(headComplete);
  return {
    startsWithHead: orig.startsWith(head),
    endsWithTail: orig.endsWith(tail),
    headEnd,
    tailStart,
    rangesDisjoint: headEnd <= tailStart,
    headLineCount: headComplete.length,
    tailLineCount: tailComplete.length,
    completeOverlapCount: tailComplete.filter((l) => headSet.has(l)).length,
  };
}
"""


def run_node_driver(
    tmp_path: Path,
    name: str,
    source: str,
    *,
    extra_env: dict[str, str] | None = None,
    timeout: int = 25,
) -> dict:
    driver = tmp_path / name
    driver.write_text(source, encoding="utf-8")
    res = subprocess.run(
        [str(PI_NODE_24), str(driver)],
        env=isolated_node_env(tmp_path, extra_env),
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    assert res.returncode == 0, f"{name} failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    return json.loads(res.stdout.strip().splitlines()[-1])


def unix_http(sock_path: Path, method: str, target: str, body: dict | None = None) -> tuple[int, dict]:
    conn = UnixHTTPConnection(sock_path, timeout=10)
    try:
        headers = {}
        raw = b""
        if body is not None:
            raw = json.dumps(body).encode("utf-8")
            headers["Content-Type"] = "application/json"
            headers["Content-Length"] = str(len(raw))
        conn.request(method, target, body=raw if body is not None else None, headers=headers)
        resp = conn.getresponse()
        return resp.status, json.loads(resp.read().decode("utf-8"))
    finally:
        conn.close()


def post_unix(
    sock: Path,
    endpoint: str,
    payload: dict,
    extra_headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, str], bytes]:
    conn = UnixHTTPConnection(sock, timeout=10)
    raw = json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json", "Content-Length": str(len(raw)), **(extra_headers or {})}
    try:
        conn.request("POST", endpoint, raw, headers)
        resp = conn.getresponse()
        return resp.status, {k.lower(): v for k, v in resp.getheaders()}, resp.read()
    finally:
        conn.close()


class FakeProc:
    def __init__(self, rc: int = 0):
        self._rc = rc

    def poll(self):
        return self._rc

    def wait(self, timeout=None):
        return self._rc

    def terminate(self):
        pass


class StubStreamResponse:
    def __init__(
        self,
        status: int,
        chunks: list[bytes],
        *,
        headers: dict[str, str] | None = None,
        on_mid_read=None,
    ):
        self.status = status
        self._chunks = list(chunks)
        self._headers = {k.lower(): v for k, v in (headers or {"content-type": "text/event-stream"}).items()}
        self._on_mid_read = on_mid_read
        self._read_count = 0

    def getheader(self, name, default=None):
        return self._headers.get(name.lower(), default)

    def isclosed(self):
        return not self._chunks

    def read(self, n: int = -1):
        data = b"".join(self._chunks)
        self._chunks.clear()
        return data if n < 0 else data[:n]

    def read1(self, n: int):
        self._read_count += 1
        if self._on_mid_read is not None and self._read_count == 2:
            self._on_mid_read()
        return self._chunks.pop(0) if self._chunks else b""

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self._chunks.clear()


class ScriptedTurnDocker:
    def __init__(
        self,
        run_dir: Path,
        session_id: str,
        turns: list[dict],
        *,
        container_id: str = "a" * 64,
        session_prefix: str = "2026-12-06T06-00-00-000Z",
        default_text_prefix: str = "Milestone",
    ):
        self.run_dir = run_dir
        self.session_id = session_id
        self.turns = list(turns)
        self.commands: list[list[str]] = []
        self.image = "gen2-dev:full"
        self.image_profile = "full"
        self.cuda_source = Path("/usr/local/cuda-12.9")
        self._container_id = container_id
        self._session_prefix = session_prefix
        self._default_text_prefix = default_text_prefix
        self._turn_idx = 0

    def worker_user(self):
        return 1005, 1005

    def resolve_python_env(self):
        return Path("/mnt/zt/local/runtimes/ml-py311-full")

    def resolve_cuda_source(self):
        return self.cuda_source

    def stage_scratch(self, run_id):
        p = self.run_dir / "scratch"
        p.mkdir(parents=True, exist_ok=True)
        return p

    def active_jobs(self, container):
        return []

    def create(self, name, command, **kwargs):
        self.commands.append(list(command))
        return self._container_id

    def attach(self, container, log):
        turn = self.turns[self._turn_idx]
        self._turn_idx += 1
        sessions_dir = self.run_dir / "work/.pi/sessions"
        sessions_dir.mkdir(parents=True, exist_ok=True)
        session_file = sessions_dir / f"{self._session_prefix}_{self.session_id}.jsonl"
        with session_file.open("a", encoding="utf-8") as sf:
            sf.write(json.dumps({"type": "turn", "turn": self._turn_idx}) + "\n")
        events = []
        for i in range(turn.get("tool_calls", 0)):
            events.append({"type": "tool_execution_start", "toolName": "bash", "args": {"command": f"echo {i}"}})
            events.append({
                "type": "tool_execution_end",
                "toolName": "bash",
                "isError": False,
                "result": {"content": [{"type": "text", "text": "ok"}]},
            })
        events.append({
            "type": "message_end",
            "message": {
                "role": "assistant",
                "stopReason": "stop",
                "content": [{"type": "text", "text": turn.get("text", f"{self._default_text_prefix} {self._turn_idx}")}],
            },
        })
        for ev in events:
            log.write((json.dumps(ev) + "\n").encode("utf-8"))
        log.flush()
        if hook := turn.get("on_run"):
            hook()
        return FakeProc(rc=turn.get("rc", 0))

    def stop(self, container):
        return "not_running"

    def remove(self, container):
        pass
