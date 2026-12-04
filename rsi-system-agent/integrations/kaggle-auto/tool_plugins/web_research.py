"""Declarative Host MCP ToolPlugin wrapping local `web-research` (127.0.0.1:18795).

Mounted via `CONFIG.mcp.tool_plugins` so sandboxed Outer Agent U can invoke Host-side
deep web research without ever receiving `~/.config/web-research-gateway/token` or
`KAGGLE_*` credentials inside the namespace.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
import time
import uuid

from rsi_agent.tool_plugins.base import (
    S,
    ToolPlugin,
    read_json_or_empty,
    schema,
    wait_file_response,
    write_json_atomic,
)

DEFAULT_WEB_RESEARCH_BIN = Path("/home/zengzhitao/.local/bin/web-research")
DEFAULT_WEB_RESEARCH_URL = "http://127.0.0.1:18795"
DEFAULT_WEB_RESEARCH_TOKEN_FILE = Path.home() / ".config/web-research-gateway/token"
DEFAULT_RESEARCH_REPORT_DIR = Path.home() / "research"  # gateway syncs finished reports here on this Host
WEB_RESEARCH_TOOLS = frozenset({"web_research"})
_PROVIDERS = ("chatgpt_dr", "chatgpt_pro", "gemini_dr")
SLOW_DR_PROVIDERS = frozenset({"chatgpt_dr", "gemini_dr"})
SLOW_DR_MIN_REMAINING_SEC = 600.0
CALL_MAX_WAIT_SEC, HANDOFF_RESERVE_SEC = 960.0, 240.0
# Sandbox-side wait window per call; `tools.request` caps generic calls at 300s, too short for slow DR.
CALL_WINDOW_SEC = CALL_MAX_WAIT_SEC + HANDOFF_RESERVE_SEC
REPORT_INLINE_MAX_BYTES = 60000
SLOW_DR_BLOCKED_ERROR = (
    "Remaining turn budget < 600s; slow Deep Research blocked to protect handoff closeout. "
    "Use chatgpt_pro or finish handoff now."
)


def call_timeout_for(remaining: float) -> float:
    """Single blocking wait: at most 16 min, always leaving 4 min of turn budget for handoff closeout."""
    return min(CALL_MAX_WAIT_SEC, max(5.0, float(remaining) - HANDOFF_RESERVE_SEC))


def _safe_slug(raw: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", str(raw or "").strip()).strip("-.") or "outer-u"


def _scrub_token(text: str, token_file: Path) -> str:
    out = str(text or "")
    try:
        if token_file.is_file():
            tok = token_file.read_text(encoding="utf-8", errors="ignore").strip()
            if tok and len(tok) >= 6:
                out = out.replace(tok, "[REDACTED_TOKEN]")
    except OSError:
        pass
    return out


def _failed(error: str) -> dict:
    return {"ok": False, "timed_out": False, "quota_consumed": False, "error": error}


def _inline_report(result: dict, token_file: Path, report_dir: Path) -> dict:
    """Attach the synced report text: the sandbox cannot read the Host report directory."""
    raw = str(result.get("gpu16_path") or result.get("local_path") or "")
    local = raw.split(":", 1)[1] if ":" in raw else raw
    if not local:
        return result
    try:
        path = Path(local).expanduser()
        if path.is_symlink() or not path.is_file() or path.suffix.lower() != ".md":
            return result
        resolved = path.resolve()
        if not resolved.is_relative_to(Path(report_dir).expanduser().resolve()):
            return result
        data = resolved.read_bytes()
    except OSError:
        return result
    text = _scrub_token(data[:REPORT_INLINE_MAX_BYTES].decode("utf-8", errors="ignore"), token_file)
    return {**result, "report_markdown": text, "report_truncated": len(data) > REPORT_INLINE_MAX_BYTES}


def execute_web_research_call(
    arguments: dict,
    *,
    binary: Path = DEFAULT_WEB_RESEARCH_BIN,
    gateway_url: str = DEFAULT_WEB_RESEARCH_URL,
    token_file: Path = DEFAULT_WEB_RESEARCH_TOKEN_FILE,
    timeout: float = 300.0,
    report_dir: Path = DEFAULT_RESEARCH_REPORT_DIR,
) -> dict:
    """Host-side blocking executor for `web_research` MCP requests (token stays on Host, KAGGLE_* stripped)."""
    prompt = str(arguments.get("prompt") or "").strip()
    if not prompt:
        return _failed("prompt is required")
    provider = str(arguments.get("provider") or "chatgpt_pro").strip()
    if provider not in _PROVIDERS:
        return _failed(f"unsupported provider: {provider}")
    if not binary.is_file():
        return _failed(f"web-research binary not found: {binary}")
    if not token_file.is_file():
        return _failed("web-research gateway token file missing on host")

    wait_sec = max(5.0, float(timeout))
    slug = _safe_slug(str(arguments.get("slug") or "outer-u"))
    cmd = [
        str(binary), "--url", str(gateway_url), "--token-file", str(token_file),
        "run", "--provider", provider, "--slug", slug, "--prompt", prompt, "--json",
        # Block until a terminal state; the gateway-side cap (5..60 min) tracks our own wait.
        "--wait", "--max-minutes", str(max(5, min(60, math.ceil(wait_sec / 60.0)))),
    ]
    if arguments.get("model"):
        cmd.extend(["--model", str(arguments["model"])])
    if arguments.get("thinking"):
        cmd.extend(["--thinking", str(arguments["thinking"])])

    env = {k: v for k, v in os.environ.items() if not k.upper().startswith("KAGGLE_")}
    env["WEB_RESEARCH_GATEWAY_URL"] = str(gateway_url)
    env["WEB_RESEARCH_TOKEN_FILE"] = str(token_file)
    try:
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=wait_sec, check=False)
    except subprocess.TimeoutExpired:
        return {"ok": False, "timed_out": True, "quota_consumed": "unknown_possibly_consumed",
                "error": "web-research request timed out; do not auto-retry"}

    stdout_clean = _scrub_token(proc.stdout, token_file)
    stderr_clean = _scrub_token(proc.stderr, token_file)
    parsed = None
    try:
        parsed = json.loads(stdout_clean) if stdout_clean.strip() else None
    except ValueError:
        parsed = None
    if isinstance(parsed, dict) and proc.returncode == 0:
        parsed = _inline_report(parsed, token_file, report_dir)
    # `--wait` exits 2 when an accepted job ends in a non-done terminal state: the charge is then unknown.
    quota_consumed: bool | str = proc.returncode == 0
    if proc.returncode == 2:
        quota_consumed = "unknown_possibly_consumed"
    return {
        "ok": proc.returncode == 0,
        "timed_out": False,
        "quota_consumed": quota_consumed,
        "returncode": proc.returncode,
        "result": parsed if parsed is not None else (stdout_clean[:4000] if stdout_clean else None),
        "stderr": stderr_clean[-500:] if stderr_clean else "",
    }


def _serve_request(req: dict, resp_path: Path, **call_kwargs) -> None:
    rid = str(req.get("id") or "")
    arguments = req.get("arguments") or {}
    try:
        provider = str(arguments.get("provider") or "chatgpt_pro").strip()
        remaining = float(req.get("deadline_epoch") or (time.time() + 300.0)) - time.time()
        if provider in SLOW_DR_PROVIDERS and remaining < SLOW_DR_MIN_REMAINING_SEC:
            res = _failed(SLOW_DR_BLOCKED_ERROR)  # refused before the gateway: no quota charged
        else:
            res = execute_web_research_call(arguments, timeout=call_timeout_for(remaining), **call_kwargs)
    except Exception as exc:  # noqa: BLE001 - always answer so the sandbox never waits out its window
        res = _failed(f"web-research host error: {type(exc).__name__}")
    write_json_atomic(resp_path, {"id": rid, **res})


def serve_workspace(
    workspace: Path,
    *,
    binary: Path = DEFAULT_WEB_RESEARCH_BIN,
    gateway_url: str = DEFAULT_WEB_RESEARCH_URL,
    token_file: Path = DEFAULT_WEB_RESEARCH_TOKEN_FILE,
    poll_interval: float = 0.2,
    once: bool = False,
    report_dir: Path = DEFAULT_RESEARCH_REPORT_DIR,
) -> int:
    """Host-side file-queue responder for `WebResearchToolPlugin`.

    Calls block for up to 16 minutes, so long-running mode serves each request on its own thread and
    keeps the heartbeat fresh; `once` serves pending requests synchronously.
    """
    folder = Path(workspace).resolve() / "artifacts" / "web-research-mcp"
    folder.mkdir(parents=True, exist_ok=True)
    heartbeat = folder / "service.json"
    call_kwargs = {"binary": binary, "gateway_url": gateway_url, "token_file": token_file, "report_dir": report_dir}
    inflight: dict[str, threading.Thread] = {}
    processed = 0
    while True:
        write_json_atomic(heartbeat, {"status": "running", "pid": os.getpid(), "checked_epoch": time.time()})
        for rid in [r for r, t in inflight.items() if not t.is_alive()]:
            inflight.pop(rid)
        for req_path in sorted(folder.glob("req-*.json")):
            req = read_json_or_empty(req_path)
            rid = str(req.get("id") or "")
            if not rid or rid in inflight:
                continue
            resp_path = folder / f"resp-{rid}.json"
            if resp_path.exists():
                continue
            if once:
                _serve_request(req, resp_path, **call_kwargs)
            else:
                worker = threading.Thread(target=_serve_request, args=(req, resp_path), kwargs=call_kwargs, daemon=True)
                inflight[rid] = worker
                worker.start()
            processed += 1
        if once:
            return processed
        time.sleep(poll_interval)


def _turn_deadline_epoch(workspace: Path, fallback: float) -> float:
    """Full turn deadline from the same sources as the MCP client's `tools.deadline`."""
    ends: list[float] = []
    for rel, key in (
        ("control/BASELINE_SUPPORT.json", "deadline_epoch"),
        ("control/CLOCK.json", "research_deadline_epoch"),
        (".engine/research-window.json", "research_deadline_epoch"),
    ):
        try:
            value = read_json_or_empty(Path(workspace) / rel).get(key)
        except (OSError, ValueError, AttributeError):
            continue
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            ends.append(float(value))
    try:
        ends.append(float(os.environ["RSI_NATIVE_DEADLINE_EPOCH"]))
    except (KeyError, ValueError):
        pass
    return min(ends) if ends else float(fallback)


class WebResearchToolPlugin(ToolPlugin):
    name = "web_research"

    def tool_schemas(self):
        return [{
            "name": "web_research",
            "description": (
                "Host-mediated web research via the local web-research gateway; the gateway token stays on Host. "
                "Providers: chatgpt_pro (fastest; shares the ChatGPT 10/day quota with chatgpt_dr), "
                "gemini_dr (deep multi-citation research, 5-15 min, 20/day), "
                "chatgpt_dr (deepest and slowest, 5-15 min, shares ChatGPT 10/day). "
                "One call blocks up to min(960s, remaining turn budget - 240s); with < 600s left, "
                "chatgpt_dr/gemini_dr are refused without charging quota. Timeouts are never auto-retried; "
                "each receipt reports timed_out and quota_consumed (true/false/unknown_possibly_consumed) "
                "and carries the synced report as report_markdown when available."
            ),
            "inputSchema": schema(
                {
                    "prompt": S,
                    "provider": {"type": "string", "enum": list(_PROVIDERS)},
                    "slug": S,
                    "model": S,
                    "thinking": S,
                },
                ["prompt"],
            ),
        }]

    def check_health(self, workspace, active_caps, requested_tool=None):
        needs = bool(WEB_RESEARCH_TOOLS.intersection(active_caps)) if requested_tool is None else requested_tool in WEB_RESEARCH_TOOLS
        if needs:
            svc = read_json_or_empty(Path(workspace) / "artifacts/web-research-mcp/service.json")
            if svc.get("status") != "running" or time.time() - float(svc.get("checked_epoch") or 0) > 15:
                raise ValueError("The registered web-research Host MCP service is not running")

    def invoke(self, workspace, tool, args, deadline):
        if tool not in WEB_RESEARCH_TOOLS:
            raise ValueError(f"Unsupported tool: {tool}")
        # `tools.request` caps every call at 300s; widen to the per-call window, bounded by the turn deadline,
        # so the Host can apply the 600s slow-DR guard and the 960s wait cap against the real remaining budget.
        end = max(float(deadline), min(_turn_deadline_epoch(workspace, deadline), time.time() + CALL_WINDOW_SEC))
        rid = uuid.uuid4().hex
        folder = Path(workspace) / "artifacts/web-research-mcp"
        write_json_atomic(folder / f"req-{rid}.json", {
            "id": rid, "tool": tool, "arguments": dict(args or {}),
            "deadline_epoch": end, "created_epoch": time.time(),
        })
        return wait_file_response(folder / f"resp-{rid}.json", end, request_id=rid)

    def host_services(self, workspace, settings, binding, host_source, active_caps):
        if not (set(active_caps) & WEB_RESEARCH_TOOLS):
            return []
        binary = str(settings.get("web_research_bin") or DEFAULT_WEB_RESEARCH_BIN)
        gateway_url = str(settings.get("web_research_url") or DEFAULT_WEB_RESEARCH_URL)
        token_file = str(settings.get("web_research_token_file") or os.environ.get("WEB_RESEARCH_TOKEN_FILE") or DEFAULT_WEB_RESEARCH_TOKEN_FILE)
        py_cmd = str(settings.get("research_service_python") or sys.executable)
        return [{
            "name": "web-research",
            "command": [
                py_cmd, "-m", "rsi_agent.tool_plugins.web_research",
                "--serve", "--workspace", str(workspace),
                "--binary", binary, "--gateway-url", gateway_url, "--token-file", token_file,
            ],
            "heartbeat": str(Path(workspace) / "artifacts/web-research-mcp/service.json"),
            "pythonpath": settings.get("tool_plugins_pythonpath") or settings.get("research_service_pythonpath"),
            "environment_file": settings.get("host_environment_file"),
        }]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--serve", action="store_true", required=True)
    ap.add_argument("--workspace", type=Path, required=True)
    ap.add_argument("--binary", type=Path, default=DEFAULT_WEB_RESEARCH_BIN)
    ap.add_argument("--gateway-url", default=DEFAULT_WEB_RESEARCH_URL)
    ap.add_argument("--token-file", type=Path, default=DEFAULT_WEB_RESEARCH_TOKEN_FILE)
    ap.add_argument("--once", action="store_true")
    args = ap.parse_args(argv)
    serve_workspace(args.workspace, binary=args.binary, gateway_url=args.gateway_url, token_file=args.token_file, once=args.once)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
