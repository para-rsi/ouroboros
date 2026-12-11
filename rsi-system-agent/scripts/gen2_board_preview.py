#!/usr/bin/env python3
"""Lightweight read-only Gen 2 Board preview HTTP server (zero external deps)."""

from __future__ import annotations

import argparse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
import urllib.parse

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "integrations")]

from integrations.gen2_thin.board_adapter import discover_gen2_run_dirs, load_gen2_board_overview, parse_gen2_run
from integrations.gen2_thin.boundary import STATE

INDEX_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Gen 2 Read-Only Board Preview</title>
<style>
  body { font-family: system-ui, -apple-system, sans-serif; margin: 20px; background: #0f172a; color: #e2e8f0; }
  h1 { margin: 0 0 12px 0; font-size: 20px; }
  table { border-collapse: collapse; width: 100%; background: #1e293b; border-radius: 6px; overflow: hidden; }
  th, td { padding: 8px 10px; border-bottom: 1px solid #334155; text-align: left; font-size: 13px; }
  th { background: #0b1220; color: #94a3b8; }
  tr:hover { background: #263449; cursor: pointer; }
  pre { background: #0b1220; padding: 12px; border-radius: 6px; overflow: auto; max-height: 360px; font-size: 12px; }
  .pill { padding: 2px 7px; border-radius: 999px; font-size: 11px; background: #334155; }
</style>
</head>
<body>
  <h1>Gen 2 Thin Runs (Read-Only Preview)</h1>
  <div id="runs">Loading...</div>
  <div id="detail" style="margin-top: 18px;"></div>
<script>
async function loadOverview() {
  const res = await fetch('/api/overview');
  const data = await res.json();
  if (!data.runs.length) { document.getElementById('runs').innerHTML = '<p>No Gen 2 runs discovered.</p>'; return; }
  let html = '<table><thead><tr><th>Run ID</th><th>Phase</th><th>Best Dev</th><th>Cost USD</th><th>Unread Notes</th><th>Final Selection</th></tr></thead><tbody>';
  for (const r of data.runs) {
    html += `<tr onclick="loadRun('${encodeURIComponent(r.run_id)}')"><td>${r.run_id}</td><td><span class="pill">${r.phase}</span></td><td>${r.best_local_score ?? '-'}</td><td>${r.spent_usd ?? '-'}</td><td>${r.unread_notes_count}</td><td>${r.final_selection_status}</td></tr>`;
  }
  html += '</tbody></table>';
  document.getElementById('runs').innerHTML = html;
}
async function loadRun(id) {
  const res = await fetch('/api/run?id=' + id);
  const data = await res.json();
  document.getElementById('detail').innerHTML =
    `<h2>${data.run_id}</h2>` +
    `<h3>LIVE_PROGRESS.log</h3><pre>${(data.live_progress_tail || []).join('\\n')}</pre>` +
    `<h3>COST_SUMMARY.json</h3><pre>${JSON.stringify(data.cost_summary || {}, null, 2)}</pre>` +
    `<h3>INBOX.md</h3><pre>${data.inbox_md || '(empty)'}</pre>` +
    `<h3>TRAJECTORY.md</h3><pre>${data.trajectory_md || '(not archived yet)'}</pre>`;
}
loadOverview();
</script>
</body>
</html>
"""


class Gen2BoardPreviewServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, server_address, *, state_root: Path | None, runs_roots: tuple[Path, ...], run_dirs: tuple[Path, ...]):
        self.state_root = state_root
        self.runs_roots = runs_roots
        self.run_dirs = run_dirs
        super().__init__(server_address, Gen2BoardPreviewHandler)


class Gen2BoardPreviewHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *_):
        return

    def _send(self, status: int, body: bytes, content_type: str):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, status: int, payload: dict):
        body = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
        self._send(status, body, "application/json; charset=utf-8")

    def do_GET(self):
        parsed = urllib.parse.urlsplit(self.path)
        path = parsed.path
        query = urllib.parse.parse_qs(parsed.query)
        srv: Gen2BoardPreviewServer = self.server  # type: ignore[assignment]

        if path == "/":
            self._send(HTTPStatus.OK, INDEX_HTML.encode("utf-8"), "text/html; charset=utf-8")
            return
        if path == "/api/health":
            self._send_json(HTTPStatus.OK, {"ok": True, "service": "gen2-board-preview", "read_only": True})
            return
        if path == "/api/overview":
            payload = load_gen2_board_overview(
                state_root=srv.state_root,
                runs_roots=srv.runs_roots,
                explicit_run_dirs=srv.run_dirs,
            )
            self._send_json(HTTPStatus.OK, payload)
            return
        if path == "/api/run":
            run_id = (query.get("id") or [""])[0].strip()
            if not run_id:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "missing_run_id"})
                return
            for run_dir, priv_dir in discover_gen2_run_dirs(
                state_root=srv.state_root,
                runs_roots=srv.runs_roots,
                explicit_run_dirs=srv.run_dirs,
            ):
                detail = parse_gen2_run(run_dir, private_dir=priv_dir)
                if detail["run_id"] == run_id or run_dir.name == run_id:
                    self._send_json(HTTPStatus.OK, detail)
                    return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "run_not_found"})
            return
        self._send_json(HTTPStatus.NOT_FOUND, {"error": "not_found"})


def create_preview_server(
    *,
    host: str = "127.0.0.1",
    port: int = 0,
    state_root: Path | None = STATE,
    runs_roots: tuple[Path, ...] = (),
    run_dirs: tuple[Path, ...] = (),
) -> Gen2BoardPreviewServer:
    return Gen2BoardPreviewServer(
        (host, port),
        state_root=state_root,
        runs_roots=runs_roots,
        run_dirs=run_dirs,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--state-root", type=Path, default=STATE)
    parser.add_argument("--no-state-root", action="store_true")
    parser.add_argument("--runs-root", type=Path, action="append", default=[])
    parser.add_argument("--run-dir", type=Path, action="append", default=[])
    args = parser.parse_args()
    srv = create_preview_server(
        host=args.host,
        port=args.port,
        state_root=None if args.no_state_root else args.state_root,
        runs_roots=tuple(args.runs_root),
        run_dirs=tuple(args.run_dir),
    )
    addr, port = srv.server_address
    print(f"Gen 2 read-only board preview listening on http://{addr}:{port}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
