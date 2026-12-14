"""Read-only HTTP server exposing JSON REST APIs and static ESM frontend."""

from __future__ import annotations

import gzip
import hmac
import ipaddress
import json
import mimetypes
import socket
import urllib.parse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from board.bundle_inspector import inspect_launcher_bundle, read_launcher_bundle_file
from board.cache import BoardStateStore
from board.experiments import ExperimentIndex
from board.config import BoardConfig, is_loopback_host, load_operator_token
from board.quota import PhanthyQuotaService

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
        self.experiments = ExperimentIndex()
        self.phanthy_quota = PhanthyQuotaService()
        if hasattr(store, "_launcher") and store._launcher is not None:
            store._launcher.phanthy_quota_provider = lambda: self.phanthy_quota
        self.web_dir = web_dir.resolve()
        raw_host = str(server_address[0] if server_address else "")
        clean_host = raw_host.strip("[]")
        self.bind_host = clean_host
        self.loopback_only = is_loopback_host(clean_host)
        try:
            if clean_host and ipaddress.ip_address(clean_host).version == 6:
                self.address_family = socket.AF_INET6
                server_address = (clean_host, int(server_address[1]))
        except ValueError:
            pass
        super().__init__(server_address, ExperimentBoardHandler)


class ExperimentBoardHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        # Keep systemd journal concise; errors still surface via stderr when needed.
        return

    def _client_accepts_gzip(self) -> bool:
        raw = (self.headers.get("Accept-Encoding") or "").lower()
        if "gzip" not in raw:
            return False
        for part in raw.split(","):
            tokens = [t.strip() for t in part.split(";") if t.strip()]
            if not tokens or tokens[0] != "gzip":
                continue
            q_zero = False
            for param in tokens[1:]:
                clean_p = param.replace(" ", "")
                if clean_p.startswith("q="):
                    try:
                        if float(clean_p[2:]) <= 0.0:
                            q_zero = True
                    except ValueError:
                        pass
            if not q_zero:
                return True
        return False

    def _send_bytes(
        self,
        status: int,
        body: bytes,
        content_type: str,
        head_only: bool = False,
        no_store: bool = False,
    ) -> None:
        use_gzip = (
            len(body) >= 1024
            and content_type.startswith(("application/json", "application/javascript", "text/", "image/svg+xml"))
            and self._client_accepts_gzip()
        )
        wire_body = gzip.compress(body, compresslevel=5) if use_gzip else body
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        if use_gzip:
            self.send_header("Content-Encoding", "gzip")
            self.send_header("Vary", "Accept-Encoding")
        self.send_header("Content-Length", str(len(wire_body)))
        if no_store:
            self.send_header("Cache-Control", "no-store, max-age=0")
            self.send_header("Pragma", "no-cache")
        else:
            self.send_header("Cache-Control", "no-cache")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Content-Security-Policy", "frame-ancestors 'none'")
        self.end_headers()
        if not head_only and wire_body:
            self.wfile.write(wire_body)

    @staticmethod
    def _parse_opt_bool_query(raw: str) -> Optional[bool]:
        val = (raw or "").strip().lower()
        if val in {"1", "true", "yes", "on"}:
            return True
        if val in {"0", "false", "no", "off"}:
            return False
        return None

    @staticmethod
    def _parse_memory_query(raw: str) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
        txt = (raw or "").strip()
        if not txt:
            return None, None
        try:
            doc = json.loads(txt)
        except ValueError:
            return None, "invalid_memory_query"
        if not isinstance(doc, dict):
            return None, "invalid_memory_query"
        return doc, None

    @staticmethod
    def _refresh_gen2_runs_from_store(store: Any) -> list[Dict[str, Any]]:
        if hasattr(store, "_lock") and hasattr(store, "_refresh_gen2_locked") and hasattr(store, "_clock"):
            now = store._clock()
            with store._lock:
                return list(store._refresh_gen2_locked(now))
        return []

    def _send_bundle_error(self, err: str, *, head_only: bool = False) -> None:
        if err.startswith("invalid_") or err == "binary_file_not_readable":
            status = HTTPStatus.BAD_REQUEST
        elif err == "forbidden_path":
            status = HTTPStatus.FORBIDDEN
        elif err.endswith("_not_found"):
            status = HTTPStatus.NOT_FOUND
        else:
            status = HTTPStatus.INTERNAL_SERVER_ERROR
        self._send_json(status, {"error": err}, head_only=head_only)

    def _send_json(self, status: int, payload: Dict[str, Any], head_only: bool = False) -> None:
        body = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
        self._send_bytes(status, body, "application/json; charset=utf-8", head_only=head_only)

    def _resolve_operator_token(self) -> Optional[str]:
        store: BoardStateStore = self.server.store  # type: ignore[attr-defined]
        cfg = store.config
        return load_operator_token(
            getattr(cfg, "operator_token", None),
            getattr(cfg, "operator_token_file", None),
        )

    def _is_peer_loopback(self) -> bool:
        peer_ip = ""
        if isinstance(self.client_address, tuple) and self.client_address:
            peer_ip = str(self.client_address[0] or "")
        return is_loopback_host(peer_ip)

    def _get_operator_auth_state(self) -> Dict[str, bool]:
        loopback_only = bool(getattr(self.server, "loopback_only", False))
        expected = self._resolve_operator_token()
        configured = bool(expected)
        if loopback_only and self._is_peer_loopback():
            return {
                "auth_required": False,
                "loopback_only": True,
                "configured": configured,
                "unlocked": True,
            }
        provided = (self.headers.get("X-RSI-Operator-Token") or "").strip()
        token_ok = bool(
            expected
            and provided
            and hmac.compare_digest(provided.encode("utf-8"), expected.encode("utf-8"))
        )
        return {
            "auth_required": True,
            "loopback_only": False,
            "configured": configured,
            "unlocked": token_ok,
        }

    def _check_operator_auth(self) -> Tuple[bool, bool]:
        st = self._get_operator_auth_state()
        return st["configured"], st["unlocked"]

    @staticmethod
    def _normalize_host_port(host_header: str, default_port: int) -> Optional[Tuple[str, int]]:
        raw = (host_header or "").strip()
        if not raw or "/" in raw or "\\" in raw or "@" in raw or " " in raw:
            return None
        try:
            parsed = urllib.parse.urlsplit(f"http://{raw}")
            hostname = (parsed.hostname or "").lower()
            if not hostname:
                return None
            port = parsed.port if parsed.port is not None else default_port
            return hostname, port
        except ValueError:
            return None

    def _validate_loopback_host_header(self) -> Optional[Tuple[int, str]]:
        """In loopback-only mode, reject any non-local Host header to block DNS rebinding."""
        if not bool(getattr(self.server, "loopback_only", False)):
            return None
        raw_host = (self.headers.get("Host") or "").strip()
        if not raw_host:
            return HTTPStatus.FORBIDDEN, "invalid_host_header"
        server_port = int(getattr(self.server, "server_port", 0) or 0)
        host_norm = self._normalize_host_port(raw_host, 80)
        if host_norm is None:
            return HTTPStatus.FORBIDDEN, "invalid_host_header"
        hostname, port = host_norm
        if hostname not in {"127.0.0.1", "localhost", "::1"}:
            return HTTPStatus.FORBIDDEN, "invalid_host_header"
        if server_port > 0 and port != server_port:
            return HTTPStatus.FORBIDDEN, "invalid_host_header"
        return None

    def _enforce_operator_read_auth(self, head_only: bool = False) -> bool:
        """Require operator token for protected launcher GET endpoints when non-loopback."""
        auth_state = self._get_operator_auth_state()
        if not auth_state["auth_required"]:
            return True
        if not auth_state["configured"]:
            self._send_json(
                HTTPStatus.SERVICE_UNAVAILABLE,
                {"ok": False, "error": "operator_auth_not_configured"},
                head_only=head_only,
            )
            return False
        if not auth_state["unlocked"]:
            self._send_json(
                HTTPStatus.UNAUTHORIZED,
                {"ok": False, "error": "operator_auth_required"},
                head_only=head_only,
            )
            return False
        return True

    def _validate_same_origin(self) -> Optional[Tuple[int, str]]:
        sec_fetch = (self.headers.get("Sec-Fetch-Site") or "").strip().lower()
        if sec_fetch and sec_fetch not in {"same-origin", "none"}:
            return HTTPStatus.FORBIDDEN, "cross_site_forbidden"

        origin = (self.headers.get("Origin") or "").strip()
        if origin:
            if origin.lower() == "null":
                return HTTPStatus.FORBIDDEN, "origin_forbidden"
            try:
                parsed = urllib.parse.urlsplit(origin)
                origin_port = parsed.port if parsed.port is not None else 80
            except ValueError:
                return HTTPStatus.FORBIDDEN, "origin_invalid"
            if parsed.scheme != "http" or not parsed.hostname or parsed.path not in {"", "/"} or parsed.query or parsed.fragment:
                return HTTPStatus.FORBIDDEN, "origin_mismatch"
            host_norm = self._normalize_host_port(self.headers.get("Host") or "", 80)
            if host_norm is None:
                return HTTPStatus.FORBIDDEN, "host_mismatch"
            if (parsed.hostname.lower(), origin_port) != host_norm:
                return HTTPStatus.FORBIDDEN, "origin_mismatch"
        return None

    def _validate_json_content_type(self) -> Optional[Tuple[int, str]]:
        raw_ct = (self.headers.get("Content-Type") or "").strip()
        if not raw_ct:
            return HTTPStatus.UNSUPPORTED_MEDIA_TYPE, "unsupported_media_type"
        parts = [p.strip() for p in raw_ct.split(";")]
        media = parts[0].lower()
        if media != "application/json":
            return HTTPStatus.UNSUPPORTED_MEDIA_TYPE, "unsupported_media_type"
        for param in parts[1:]:
            if not param:
                continue
            if "=" not in param:
                return HTTPStatus.UNSUPPORTED_MEDIA_TYPE, "unsupported_media_type"
            k, _, v = param.partition("=")
            if k.strip().lower() == "charset" and v.strip().strip('"').lower() not in {"utf-8", "utf8"}:
                return HTTPStatus.UNSUPPORTED_MEDIA_TYPE, "unsupported_charset"
        return None

    def _handle_api(self, path: str, query: Dict[str, list[str]], head_only: bool) -> None:
        store: BoardStateStore = self.server.store  # type: ignore[attr-defined]

        if path in ("/health", "/api/health"):
            self._send_json(HTTPStatus.OK, store.get_health(), head_only=head_only)
            return

        if path in ("/api/experiments", "/api/experiments/detail"):
            code, payload = self.server.experiments.query(store.config, path.endswith("/detail"), query)
            self._send_json(code, payload, head_only=head_only)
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

        if path == "/api/lines":
            self._send_json(HTTPStatus.OK, store.get_lines(), head_only=head_only)
            return

        if path == "/api/gen2/notes":
            run_id = (query.get("run_id") or query.get("id") or [""])[0].strip()
            data, err = store.get_gen2_notes(run_id)
            if err == "invalid_run_id":
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": err}, head_only=head_only)
                return
            if err == "forbidden_path":
                self._send_json(HTTPStatus.FORBIDDEN, {"error": err}, head_only=head_only)
                return
            if err in {"run_not_found", "notes_not_found"}:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": err}, head_only=head_only)
                return
            if err:
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": err}, head_only=head_only)
                return
            self._send_json(HTTPStatus.OK, data or {}, head_only=head_only)
            return

        if path == "/api/gen2/bundle":
            run_id = (query.get("run_id") or query.get("id") or [""])[0].strip()
            data, err = store.get_gen2_bundle(run_id)
            if err:
                self._send_bundle_error(err, head_only=head_only)
                return
            self._send_json(HTTPStatus.OK, data or {}, head_only=head_only)
            return

        if path == "/api/gen2/bundle/file":
            run_id = (query.get("run_id") or query.get("id") or [""])[0].strip()
            section_id = (query.get("section") or [""])[0].strip()
            rel_path = (query.get("path") or [""])[0].strip()
            data, err = store.get_gen2_bundle_file(run_id, section_id, rel_path)
            if err:
                self._send_bundle_error(err, head_only=head_only)
                return
            self._send_json(HTTPStatus.OK, data or {}, head_only=head_only)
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

        if path == "/api/quota/phanthy":
            force_raw = (query.get("force") or ["0"])[0].strip().lower()
            force_refresh = force_raw in {"1", "true", "yes"}
            svc: PhanthyQuotaService = getattr(self.server, "phanthy_quota", None) or PhanthyQuotaService()
            snap = svc.get_snapshot(force_refresh=force_refresh)
            body = json.dumps(snap, ensure_ascii=False, allow_nan=False).encode("utf-8")
            self._send_bytes(
                HTTPStatus.OK,
                body,
                "application/json; charset=utf-8",
                head_only=head_only,
                no_store=True,
            )
            return

        if path == "/api/launcher/auth":
            self._send_json(
                HTTPStatus.OK,
                self._get_operator_auth_state(),
                head_only=head_only,
            )
            return

        if path == "/api/launcher/catalog":
            if not self._enforce_operator_read_auth(head_only=head_only):
                return
            refresh_raw = (query.get("refresh") or ["0"])[0].strip().lower()
            refresh_machines = refresh_raw in {"1", "true", "yes"}
            self._send_json(
                HTTPStatus.OK,
                store.get_launcher_catalog(refresh_machines=refresh_machines),
                head_only=head_only,
            )
            return

        if path == "/api/launcher/bundle":
            if not self._enforce_operator_read_auth(head_only=head_only):
                return
            target_id = (query.get("target_id") or [""])[0].strip()
            startpoint_id = (query.get("startpoint_id") or [""])[0].strip() or None
            default_skills = self._parse_opt_bool_query((query.get("default_skills") or [""])[0])
            tree_enabled = self._parse_opt_bool_query((query.get("tree_enabled") or [""])[0])
            tree_source_id = (query.get("tree_source_id") or [""])[0].strip() or None
            isolate_cache = self._parse_opt_bool_query((query.get("isolate_cache") or [""])[0])
            dev_brief_id = (query.get("dev_brief_id") or [""])[0].strip() or None
            mem_spec, mem_q_err = self._parse_memory_query((query.get("memory") or [""])[0])
            if mem_q_err:
                self._send_bundle_error(mem_q_err, head_only=head_only)
                return
            if mem_spec is not None and hasattr(store, "_launcher"):
                gen2_runs = self._refresh_gen2_runs_from_store(store)
                data, err = inspect_launcher_bundle(
                    store._launcher,
                    gen2_runs=gen2_runs,
                    default_skills_dir=Path(getattr(store.config, "default_skills_dir", "/mnt/zt/disk4/runtimes/rsi-skills-2.0.0")),
                    target_id=target_id,
                    startpoint_id=startpoint_id,
                    default_skills=default_skills,
                    tree_enabled=tree_enabled,
                    dev_brief_id=dev_brief_id,
                    tree_source_id=tree_source_id,
                    isolate_cache=isolate_cache,
                    memory_spec=mem_spec,
                )
            else:
                data, err = store.get_launcher_bundle(
                    target_id=target_id,
                    startpoint_id=startpoint_id,
                    default_skills=default_skills,
                    tree_enabled=tree_enabled,
                    dev_brief_id=dev_brief_id,
                    tree_source_id=tree_source_id,
                    isolate_cache=isolate_cache,
                )
            if err:
                self._send_bundle_error(err, head_only=head_only)
                return
            self._send_json(HTTPStatus.OK, data or {}, head_only=head_only)
            return

        if path == "/api/launcher/bundle/file":
            if not self._enforce_operator_read_auth(head_only=head_only):
                return
            target_id = (query.get("target_id") or [""])[0].strip()
            section_id = (query.get("section") or [""])[0].strip()
            rel_path = (query.get("path") or [""])[0].strip()
            startpoint_id = (query.get("startpoint_id") or [""])[0].strip() or None
            default_skills = self._parse_opt_bool_query((query.get("default_skills") or [""])[0])
            tree_enabled = self._parse_opt_bool_query((query.get("tree_enabled") or [""])[0])
            tree_source_id = (query.get("tree_source_id") or [""])[0].strip() or None
            isolate_cache = self._parse_opt_bool_query((query.get("isolate_cache") or [""])[0])
            dev_brief_id = (query.get("dev_brief_id") or [""])[0].strip() or None
            mem_spec, mem_q_err = self._parse_memory_query((query.get("memory") or [""])[0])
            if mem_q_err:
                self._send_bundle_error(mem_q_err, head_only=head_only)
                return
            if mem_spec is not None and hasattr(store, "_launcher"):
                gen2_runs = self._refresh_gen2_runs_from_store(store)
                data, err = read_launcher_bundle_file(
                    store._launcher,
                    gen2_runs=gen2_runs,
                    default_skills_dir=Path(getattr(store.config, "default_skills_dir", "/mnt/zt/disk4/runtimes/rsi-skills-2.0.0")),
                    target_id=target_id,
                    section_id=section_id,
                    rel_path=rel_path,
                    startpoint_id=startpoint_id,
                    default_skills=default_skills,
                    tree_enabled=tree_enabled,
                    dev_brief_id=dev_brief_id,
                    tree_source_id=tree_source_id,
                    isolate_cache=isolate_cache,
                    memory_spec=mem_spec,
                )
            else:
                data, err = store.get_launcher_bundle_file(
                    target_id=target_id,
                    section_id=section_id,
                    rel_path=rel_path,
                    startpoint_id=startpoint_id,
                    default_skills=default_skills,
                    tree_enabled=tree_enabled,
                    dev_brief_id=dev_brief_id,
                    tree_source_id=tree_source_id,
                    isolate_cache=isolate_cache,
                )
            if err:
                self._send_bundle_error(err, head_only=head_only)
                return
            self._send_json(HTTPStatus.OK, data or {}, head_only=head_only)
            return

        if path == "/api/launcher/context-reset":
            if not self._enforce_operator_read_auth(head_only=head_only):
                return
            run_id = (query.get("run_id") or query.get("id") or [""])[0].strip()
            gen2_runs = self._refresh_gen2_runs_from_store(store)
            res, err, status_code = store._launcher.context_reset(
                run_id=run_id,
                action="status",
                gen2_runs=gen2_runs,
            )
            if err or res is None:
                self._send_json(status_code, {"ok": False, "error": err or "context_reset_status_failed"}, head_only=head_only)
                return
            self._send_json(status_code, res, head_only=head_only)
            return

        if path == "/api/launcher/jobs":
            if not self._enforce_operator_read_auth(head_only=head_only):
                return
            self._send_json(HTTPStatus.OK, store.get_launcher_jobs(), head_only=head_only)
            return

        if path == "/api/launcher/plans":
            if not self._enforce_operator_read_auth(head_only=head_only):
                return
            self._send_json(HTTPStatus.OK, store.get_launcher_plans(), head_only=head_only)
            return

        if path == "/api/launcher/views":
            if not self._enforce_operator_read_auth(head_only=head_only):
                return
            self._send_json(HTTPStatus.OK, store.get_launcher_views(), head_only=head_only)
            return

        if path == "/api/launcher/templates":
            if not self._enforce_operator_read_auth(head_only=head_only):
                return
            self._send_json(HTTPStatus.OK, store.get_launcher_templates(), head_only=head_only)
            return

        if path == "/api/launcher/alerts":
            if not self._enforce_operator_read_auth(head_only=head_only):
                return
            self._send_json(HTTPStatus.OK, store.get_launcher_alerts(), head_only=head_only)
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
            if rest.endswith("/ai-summary"):
                raw_id = rest[: -len("/ai-summary")]
                run_id = urllib.parse.unquote(raw_id)
                if not run_id or "/" in run_id or "\\" in run_id or ".." in run_id or "\x00" in run_id:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "invalid_run_id"}, head_only=head_only)
                    return
                data, err, status_code = store.get_run_ai_summary(run_id)
                if err or data is None:
                    self._send_json(status_code, {"error": err or "run_not_found"}, head_only=head_only)
                    return
                self._send_json(status_code, data, head_only=head_only)
                return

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
        no_store_static = suffix in {".html", ".js", ".mjs", ".css"}
        self._send_bytes(HTTPStatus.OK, body, ctype, head_only=head_only, no_store=no_store_static)

    def _dispatch(self, head_only: bool = False) -> None:
        host_err = self._validate_loopback_host_header()
        if host_err is not None:
            self.close_connection = True
            self._send_json(host_err[0], {"ok": False, "error": host_err[1]}, head_only=head_only)
            return
        parsed = urllib.parse.urlsplit(self.path)
        path = parsed.path or "/"
        query = urllib.parse.parse_qs(parsed.query, keep_blank_values=False)

        if path == "/health" or path.startswith("/api/"):
            self._handle_api(path, query, head_only=head_only)
            return
        self._serve_static(path, head_only=head_only)

    def do_GET(self) -> None:
        self._dispatch(head_only=False)

    def do_HEAD(self) -> None:
        self._dispatch(head_only=True)

    def _reject_write(self) -> None:
        self.close_connection = True
        self._send_json(HTTPStatus.METHOD_NOT_ALLOWED, {"error": "method_not_allowed"})

    def _read_json_body(self, max_bytes: int = 16384) -> Tuple[Optional[Dict[str, Any]], Optional[Tuple[int, str]]]:
        raw_len = self.headers.get("Content-Length") or "0"
        try:
            length = int(raw_len)
        except ValueError:
            self.close_connection = True
            return None, (HTTPStatus.BAD_REQUEST, "invalid_content_length")
        if length < 0 or length > max_bytes:
            self.close_connection = True
            return None, (HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "payload_too_large")
        try:
            raw_body = self.rfile.read(length) if length > 0 else b"{}"
            if len(raw_body) != length and length > 0:
                self.close_connection = True
                return None, (HTTPStatus.BAD_REQUEST, "incomplete_body")
            body = json.loads(raw_body.decode("utf-8"))
        except (socket.timeout, TimeoutError):
            self.close_connection = True
            return None, (HTTPStatus.REQUEST_TIMEOUT, "request_timeout")
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            self.close_connection = True
            return None, (HTTPStatus.BAD_REQUEST, "invalid_json")
        if not isinstance(body, dict):
            self.close_connection = True
            return None, (HTTPStatus.BAD_REQUEST, "invalid_json")
        return body, None

    def do_POST(self) -> None:
        host_err = self._validate_loopback_host_header()
        if host_err is not None:
            self.close_connection = True
            self._send_json(host_err[0], {"ok": False, "error": host_err[1]})
            return
        parsed = urllib.parse.urlsplit(self.path)
        path = parsed.path or "/"
        allowed_post = {
            "/api/harvest/submit",
            "/api/launcher/preflight",
            "/api/launcher/start",
            "/api/launcher/note",
            "/api/launcher/stop",
            "/api/launcher/context-reset",
            "/api/launcher/auth/verify",
            "/api/launcher/views",
            "/api/launcher/views/delete",
            "/api/launcher/templates",
            "/api/launcher/templates/delete",
            "/api/launcher/alerts/read",
            "/api/overview/running-ai-summary",
        }
        is_run_ai_summary_post = path.startswith("/api/runs/") and path.endswith("/ai-summary")
        if path not in allowed_post and not is_run_ai_summary_post:
            self._reject_write()
            return

        # Enforce read timeout on all write requests
        try:
            self.connection.settimeout(15.0)
        except OSError:
            pass

        # 1. Strict Content-Type: application/json
        ct_err = self._validate_json_content_type()
        if ct_err is not None:
            self.close_connection = True
            self._send_json(ct_err[0], {"ok": False, "error": ct_err[1]})
            return

        # 2. Strict Same-Origin / Sec-Fetch-Site check
        origin_err = self._validate_same_origin()
        if origin_err is not None:
            self.close_connection = True
            self._send_json(origin_err[0], {"ok": False, "error": origin_err[1]})
            return

        # 3. Loopback-exempt vs fail-closed operator token authentication
        auth_state = self._get_operator_auth_state()
        if auth_state["auth_required"]:
            if not auth_state["configured"]:
                self.close_connection = True
                self._send_json(
                    HTTPStatus.SERVICE_UNAVAILABLE,
                    {"ok": False, "error": "operator_auth_not_configured"},
                )
                return
            if not auth_state["unlocked"]:
                self.close_connection = True
                self._send_json(
                    HTTPStatus.UNAUTHORIZED,
                    {"ok": False, "error": "operator_auth_required"},
                )
                return

        store: BoardStateStore = self.server.store  # type: ignore[attr-defined]
        max_bytes = 65536 if path in {
            "/api/launcher/preflight",
            "/api/launcher/start",
            "/api/launcher/views",
            "/api/launcher/templates",
        } else 16384
        body, read_err = self._read_json_body(max_bytes=max_bytes)
        if read_err is not None or body is None:
            status_code, err_code = read_err or (HTTPStatus.BAD_REQUEST, "invalid_json")
            self.close_connection = True
            self._send_json(status_code, {"ok": False, "error": err_code})
            return

        if path == "/api/overview/running-ai-summary":
            try:
                self.connection.settimeout(90.0)
            except OSError:
                pass
            res, err, status_code = store.generate_overview_running_ai_summary(
                refresh=bool(body.get("refresh", False)),
            )
            if err or res is None:
                self._send_json(status_code, {"ok": False, "error": err or "ai_summary_upstream_failed"})
                return
            self._send_json(status_code, res)
            return

        if is_run_ai_summary_post:
            raw_id = path[len("/api/runs/") : -len("/ai-summary")]
            run_id = urllib.parse.unquote(raw_id)
            if not run_id or "/" in run_id or "\\" in run_id or ".." in run_id or "\x00" in run_id:
                self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "invalid_run_id"})
                return
            try:
                self.connection.settimeout(90.0)
            except OSError:
                pass
            res, err, status_code = store.generate_run_ai_summary(
                run_id,
                refresh=bool(body.get("refresh", False)),
            )
            if err or res is None:
                self._send_json(status_code, {"ok": False, "error": err or "ai_summary_upstream_failed"})
                return
            self._send_json(status_code, res)
            return

        if path == "/api/launcher/auth/verify":
            self._send_json(HTTPStatus.OK, {"ok": True, **auth_state})
            return

        if path == "/api/launcher/views":
            res, err, status_code = store.save_launcher_view(body)
            if err or res is None:
                self._send_json(status_code, {"ok": False, "error": err or "save_view_failed"})
                return
            self._send_json(status_code, res)
            return

        if path == "/api/launcher/views/delete":
            res, err, status_code = store.delete_launcher_view(body)
            if err or res is None:
                self._send_json(status_code, {"ok": False, "error": err or "delete_view_failed"})
                return
            self._send_json(status_code, res)
            return

        if path == "/api/launcher/templates":
            res, err, status_code = store.save_launcher_template(body)
            if err or res is None:
                self._send_json(status_code, {"ok": False, "error": err or "save_template_failed"})
                return
            self._send_json(status_code, res)
            return

        if path == "/api/launcher/templates/delete":
            res, err, status_code = store.delete_launcher_template(body)
            if err or res is None:
                self._send_json(status_code, {"ok": False, "error": err or "delete_template_failed"})
                return
            self._send_json(status_code, res)
            return

        if path == "/api/launcher/alerts/read":
            res, err, status_code = store.mark_launcher_alerts_read(body)
            if err or res is None:
                self._send_json(status_code, {"ok": False, "error": err or "alerts_read_failed"})
                return
            self._send_json(status_code, res)
            return

        if path == "/api/harvest/submit":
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
            return

        if path == "/api/launcher/preflight":
            plan, err, status_code = store.preflight_launcher(body)
            if err or plan is None:
                self._send_json(status_code, {"ok": False, "error": err or "preflight_failed"})
                return
            self._send_json(status_code, plan)
            return

        if path == "/api/launcher/start":
            res, err, status_code = store.start_launcher(body)
            if err:
                resp = {"ok": False, "error": err}
                if isinstance(res, dict):
                    if "preflight" in res:
                        resp["preflight"] = res["preflight"]
                    else:
                        resp["job"] = res
                self._send_json(status_code, resp)
                return
            self._send_json(status_code, {"ok": True, "job": res})
            return

        if path == "/api/launcher/note":
            # Server strictly derives sender="owner"; client-supplied sender is ignored.
            res, err, status_code = store.send_launcher_note(
                run_id=str(body.get("run_id") or ""),
                text=str(body.get("text") or ""),
                sender="owner",
            )
            if err or res is None:
                self._send_json(status_code, {"ok": False, "error": err or "note_failed"})
                return
            self._send_json(status_code, res)
            return

        if path == "/api/launcher/context-reset":
            action_raw = str(body.get("action") or "").strip().lower()
            if action_raw not in ("request", "cancel"):
                self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "invalid_context_reset_action"})
                return
            gen2_runs = self._refresh_gen2_runs_from_store(store)
            res, err, status_code = store._launcher.context_reset(
                run_id=str(body.get("run_id") or ""),
                action=action_raw,
                request_id=str(body.get("request_id") or "") or None,
                gen2_runs=gen2_runs,
            )
            if err or res is None:
                self._send_json(status_code, {"ok": False, "error": err or "context_reset_failed"})
                return
            self._send_json(status_code, res)
            return

        if path == "/api/launcher/stop":
            res, err, status_code = store.stop_launcher_run(
                run_id=str(body.get("run_id") or ""),
                confirm=body.get("confirm") is True,
                reason=str(body.get("reason") or "owner_board_stop"),
            )
            if err or res is None:
                self._send_json(status_code, {"ok": False, "error": err or "stop_failed"})
                return
            self._send_json(status_code, res)
            return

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
