"""Declarative Host MCP ToolPlugin wrapping local `web-research` (127.0.0.1:18795).

Mounted via `CONFIG.mcp.tool_plugins` so sandboxed Outer Agent U can invoke Host-side
deep web research without ever receiving `~/.config/web-research-gateway/token` or
`KAGGLE_*` credentials inside the namespace.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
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
WEB_RESEARCH_TOOLS = frozenset({"web_research"})
_PROVIDERS = ("chatgpt_dr", "chatgpt_pro", "gemini_dr")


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


def execute_web_research_call(
    arguments: dict,
    *,
    binary: Path = DEFAULT_WEB_RESEARCH_BIN,
    gateway_url: str = DEFAULT_WEB_RESEARCH_URL,
    token_file: Path = DEFAULT_WEB_RESEARCH_TOKEN_FILE,
    timeout: float = 300.0,
) -> dict:
    """Host-side executor for `web_research` MCP requests (token stays on Host, KAGGLE_* stripped)."""
    prompt = str(arguments.get("prompt") or "").strip()
    if not prompt:
        return {"ok": False, "error": "prompt is required"}
    provider = str(arguments.get("provider") or "chatgpt_pro").strip()
    if provider not in _PROVIDERS:
        return {"ok": False, "error": f"unsupported provider: {provider}"}
    if not binary.is_file():
        return {"ok": False, "error": f"web-research binary not found: {binary}"}
    if not token_file.is_file():
        return {"ok": False, "error": "web-research gateway token file missing on host"}

    slug = _safe_slug(str(arguments.get("slug") or "outer-u"))
    cmd = [
        str(binary), "--url", str(gateway_url), "--token-file", str(token_file),
        "run", "--provider", provider, "--slug", slug, "--prompt", prompt, "--json",
    ]
    if arguments.get("model"):
        cmd.extend(["--model", str(arguments["model"])])
    if arguments.get("thinking"):
        cmd.extend(["--thinking", str(arguments["thinking"])])

    env = {k: v for k, v in os.environ.items() if not k.upper().startswith("KAGGLE_")}
    env["WEB_RESEARCH_GATEWAY_URL"] = str(gateway_url)
    env["WEB_RESEARCH_TOKEN_FILE"] = str(token_file)
    try:
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=max(5.0, float(timeout)), check=False)
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": "web-research request timed out"}

    stdout_clean = _scrub_token(proc.stdout, token_file)
    stderr_clean = _scrub_token(proc.stderr, token_file)
    parsed = None
    try:
        parsed = json.loads(stdout_clean) if stdout_clean.strip() else None
    except ValueError:
        parsed = None
    return {
        "ok": proc.returncode == 0,
        "returncode": proc.returncode,
        "result": parsed if parsed is not None else (stdout_clean[:4000] if stdout_clean else None),
        "stderr": stderr_clean[-500:] if stderr_clean else "",
    }


def serve_workspace(
    workspace: Path,
    *,
    binary: Path = DEFAULT_WEB_RESEARCH_BIN,
    gateway_url: str = DEFAULT_WEB_RESEARCH_URL,
    token_file: Path = DEFAULT_WEB_RESEARCH_TOKEN_FILE,
    poll_interval: float = 0.2,
    once: bool = False,
) -> int:
    """Host-side file-queue responder for `WebResearchToolPlugin`."""
    folder = Path(workspace).resolve() / "artifacts" / "web-research-mcp"
    folder.mkdir(parents=True, exist_ok=True)
    heartbeat = folder / "service.json"
    processed = 0
    while True:
        write_json_atomic(heartbeat, {"status": "running", "pid": os.getpid(), "checked_epoch": time.time()})
        for req_path in sorted(folder.glob("req-*.json")):
            req = read_json_or_empty(req_path)
            rid = str(req.get("id") or "")
            if not rid:
                continue
            resp_path = folder / f"resp-{rid}.json"
            if resp_path.exists():
                continue
            deadline = float(req.get("deadline_epoch") or (time.time() + 300.0))
            rem = max(5.0, min(600.0, deadline - time.time()))
            res = execute_web_research_call(
                req.get("arguments") or {},
                binary=binary, gateway_url=gateway_url, token_file=token_file, timeout=rem,
            )
            write_json_atomic(resp_path, {"id": rid, **res})
            processed += 1
        if once:
            return processed
        time.sleep(poll_interval)


class WebResearchToolPlugin(ToolPlugin):
    name = "web_research"

    def tool_schemas(self):
        return [{
            "name": "web_research",
            "description": "Run Host-mediated deep web research via local web-research gateway (127.0.0.1:18795); token remains strictly on Host.",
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
        rid = uuid.uuid4().hex
        folder = Path(workspace) / "artifacts/web-research-mcp"
        write_json_atomic(folder / f"req-{rid}.json", {
            "id": rid, "tool": tool, "arguments": dict(args or {}),
            "deadline_epoch": deadline, "created_epoch": time.time(),
        })
        return wait_file_response(folder / f"resp-{rid}.json", deadline, request_id=rid)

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
