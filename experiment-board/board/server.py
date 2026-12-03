"""Read-only HTTP server exposing JSON REST APIs and static ESM frontend."""

from __future__ import annotations

import json
import mimetypes
import urllib.parse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from board.cache import BoardStateStore
from board.config import BoardConfig

_EXTRA_MIME = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".mjs": "application/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".ico": "image/x-icon",
}


class ExperimentBoardHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        server_address: Tuple[str, int],
        store: BoardStateStore,
        web_dir: Path,
    ) -> None:
        self.store = store
        self.web_dir = web_dir.resolve()
        super().__init__(server_address, ExperimentBoardHandler)


class ExperimentBoardHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        # Keep systemd journal concise; errors still surface via stderr when needed.
        return

    def _send_bytes(
        self,
        status: int,
        body: bytes,
        content_type: str,
        head_only: bool = False,
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-cache")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        if not head_only and body:
            self.wfile.write(body)

    def _send_json(self, status: int, payload: Dict[str, Any], head_only: bool = False) -> None:
        body = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
        self._send_bytes(status, body, "application/json; charset=utf-8", head_only=head_only)

    def _handle_api(self, path: str, query: Dict[str, list[str]], head_only: bool) -> None:
        store: BoardStateStore = self.server.store  # type: ignore[attr-defined]

        if path == "/api/health":
            self._send_json(HTTPStatus.OK, store.get_health(), head_only=head_only)
            return

        if path == "/api/overview":
            window = (query.get("window") or ["7d"])[0]
            sum_comp = (query.get("summary_comp") or [""])[0].strip()
            if sum_comp:
                sum_ref = (query.get("summary_refresh") or ["0"])[0].strip().lower() in {"1", "true", "yes"}
                store.get_competition_summary(sum_comp, refresh=sum_ref)
            self._send_json(HTTPStatus.OK, store.get_overview(window=window), head_only=head_only)
            return

        if path == "/api/compare":
            window = (query.get("window") or ["all"])[0]
            self._send_json(HTTPStatus.OK, store.get_compare(window=window), head_only=head_only)
            return

        if path == "/api/evolution":
            window = (query.get("window") or ["all"])[0]
            self._send_json(HTTPStatus.OK, store.get_evolution(window=window), head_only=head_only)
            return

        if path == "/api/mlebench":
            self._send_json(HTTPStatus.OK, store.get_mlebench(), head_only=head_only)
            return

        if path == "/api/bench-ledger":
            benchmark = (query.get("benchmark") or [""])[0].strip() or None
            purity = (query.get("purity") or [""])[0].strip() or None
            campaign = (query.get("campaign") or [""])[0].strip() or None
            q_val = (query.get("q") or [""])[0].strip() or None
            self._send_json(
                HTTPStatus.OK,
                store.get_bench_ledger(
                    benchmark=benchmark,
                    purity=purity,
                    campaign=campaign,
                    q=q_val,
                ),
                head_only=head_only,
            )
            return

        if path == "/api/harvest/jobs":
            self._send_json(HTTPStatus.OK, store.get_harvest_jobs(), head_only=head_only)
            return

        if path == "/api/run/research":
            run_id = (query.get("id") or [""])[0].strip()
            filename = (query.get("file") or [""])[0].strip()
            if not run_id:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "run_not_found"}, head_only=head_only)
                return
            data, err = store.get_run_research_report(run_id=run_id, filename=filename)
            if err == "run_not_found" or err == "report_not_found":
                self._send_json(HTTPStatus.NOT_FOUND, {"error": err}, head_only=head_only)
                return
            if err == "invalid_research_filename":
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": err}, head_only=head_only)
                return
            if err:
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": err}, head_only=head_only)
                return
            self._send_json(HTTPStatus.OK, data or {}, head_only=head_only)
            return

        if path == "/api/summary":
            comp = (query.get("competition") or [""])[0].strip()
            if not comp:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "missing_competition"}, head_only=head_only)
                return
            refresh_raw = (query.get("refresh") or ["0"])[0].strip().lower()
            force = refresh_raw in {"1", "true", "yes"}
            item = store.get_competition_summary(comp, refresh=force)
            if item is None:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "competition_not_found"}, head_only=head_only)
                return
            self._send_json(HTTPStatus.OK, item, head_only=head_only)
            return

        if path == "/api/run":
            run_id = (query.get("id") or [""])[0].strip()
            if not run_id:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "run_not_found"}, head_only=head_only)
                return
            detail = store.get_run_detail(run_id)
            if detail is None:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "run_not_found"}, head_only=head_only)
                return
            self._send_json(HTTPStatus.OK, detail, head_only=head_only)
            return

        if path == "/api/run/logs":
            run_id = (query.get("id") or [""])[0].strip()
            if not run_id:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "run_not_found"}, head_only=head_only)
                return
            source = (query.get("source") or ["events"])[0]
            tail_raw = (query.get("tail") or ["120"])[0]
            try:
                tail = int(tail_raw)
            except ValueError:
                tail = 120
            data, err = store.get_run_logs(run_id=run_id, source=source, tail=tail)
            if err == "run_not_found":
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "run_not_found"}, head_only=head_only)
                return
            if err == "invalid_log_source":
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "invalid_log_source"}, head_only=head_only)
                return
            self._send_json(HTTPStatus.OK, data or {}, head_only=head_only)
            return

        if path.startswith("/api/runs/"):
            rest = path[len("/api/runs/") :]
            if rest.endswith("/logs"):
                raw_id = rest[: -len("/logs")]
                run_id = urllib.parse.unquote(raw_id).strip("/")
                if not run_id or "/" in run_id:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "run_not_found"}, head_only=head_only)
                    return
                source = (query.get("source") or ["events"])[0]
                tail_raw = (query.get("tail") or ["120"])[0]
                try:
                    tail = int(tail_raw)
                except ValueError:
                    tail = 120
                data, err = store.get_run_logs(run_id=run_id, source=source, tail=tail)
                if err == "run_not_found":
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "run_not_found"}, head_only=head_only)
                    return
                if err == "invalid_log_source":
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "invalid_log_source"}, head_only=head_only)
                    return
                self._send_json(HTTPStatus.OK, data or {}, head_only=head_only)
                return

            run_id = urllib.parse.unquote(rest).strip("/")
            if not run_id or "/" in run_id:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "run_not_found"}, head_only=head_only)
                return
            detail = store.get_run_detail(run_id)
            if detail is None:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "run_not_found"}, head_only=head_only)
                return
            self._send_json(HTTPStatus.OK, detail, head_only=head_only)
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": "not_found"}, head_only=head_only)

    def _serve_static(self, raw_path: str, head_only: bool) -> None:
        web_root: Path = self.server.web_dir  # type: ignore[attr-defined]
        rel = urllib.parse.unquote(raw_path)
        if rel in {"/", "/web", "/web/"}:
            rel_path = "index.html"
        elif rel.startswith("/web/"):
            rel_path = rel[len("/web/") :]
        else:
            rel_path = rel.lstrip("/")

        if not rel_path:
            rel_path = "index.html"

        # Reject any obvious backslash or null-byte tricks before resolve()
        if "\\" in rel_path or "\x00" in rel_path:
            self._send_json(HTTPStatus.FORBIDDEN, {"error": "forbidden"}, head_only=head_only)
            return

        candidate = (web_root / rel_path).resolve()
        try:
            candidate.relative_to(web_root)
        except ValueError:
            self._send_json(HTTPStatus.FORBIDDEN, {"error": "forbidden"}, head_only=head_only)
            return

        if not candidate.is_file():
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "not_found"}, head_only=head_only)
            return

        suffix = candidate.suffix.lower()
        ctype = _EXTRA_MIME.get(suffix) or mimetypes.guess_type(str(candidate))[0] or "application/octet-stream"
        try:
            body = candidate.read_bytes()
        except OSError:
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "read_error"}, head_only=head_only)
            return
        self._send_bytes(HTTPStatus.OK, body, ctype, head_only=head_only)

    def _dispatch(self, head_only: bool = False) -> None:
        parsed = urllib.parse.urlsplit(self.path)
        path = parsed.path or "/"
        query = urllib.parse.parse_qs(parsed.query, keep_blank_values=False)

        if path.startswith("/api/"):
            self._handle_api(path, query, head_only=head_only)
            return
        self._serve_static(path, head_only=head_only)

    def do_GET(self) -> None:
        self._dispatch(head_only=False)

    def do_HEAD(self) -> None:
        self._dispatch(head_only=True)

    def _reject_write(self) -> None:
        self._send_json(HTTPStatus.METHOD_NOT_ALLOWED, {"error": "method_not_allowed"})

    def do_POST(self) -> None:
        parsed = urllib.parse.urlsplit(self.path)
        path = parsed.path or "/"
        if path != "/api/harvest/submit":
            self._reject_write()
            return

        store: BoardStateStore = self.server.store  # type: ignore[attr-defined]
        raw_len = self.headers.get("Content-Length") or "0"
        try:
            length = int(raw_len)
        except ValueError:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "invalid_content_length"})
            return
        if length < 0 or length > 16384:
            self._send_json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": "payload_too_large"})
            return
        try:
            raw_body = self.rfile.read(length) if length > 0 else b"{}"
            body = json.loads(raw_body.decode("utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "invalid_json"})
            return
        if not isinstance(body, dict):
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "invalid_json"})
            return

        job, err, status_code = store.submit_harvest(
            competition=str(body.get("competition") or ""),
            run_id=str(body.get("run_id") or ""),
            candidate_id=str(body.get("candidate_id") or "") or None,
            retry=bool(body.get("retry")),
        )
        if err:
            resp: Dict[str, Any] = {"ok": False, "error": err}
            if job is not None:
                resp["job"] = job
            self._send_json(status_code, resp)
            return
        self._send_json(status_code, {"ok": True, "job": job})

    def do_PUT(self) -> None:
        self._reject_write()

    def do_DELETE(self) -> None:
        self._reject_write()

    def do_PATCH(self) -> None:
        self._reject_write()


def create_server(
    config: Optional[BoardConfig] = None,
    store: Optional[BoardStateStore] = None,
) -> ExperimentBoardHTTPServer:
    cfg = config or BoardConfig.from_env()
    st = store or BoardStateStore(cfg)
    return ExperimentBoardHTTPServer((cfg.host, cfg.port), st, cfg.web_dir)
