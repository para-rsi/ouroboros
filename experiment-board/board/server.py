"""HTTP server exposing JSON REST APIs and static ESM frontend."""

from __future__ import annotations

import contextlib, gzip, hmac, ipaddress, json, mimetypes, socket, urllib.parse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from board.cache import BoardStateStore
from board.config import BoardConfig, is_loopback_host, load_operator_token
from board.ouroboros import inspect_launcher_bundle, read_launcher_bundle_file
from board.ledger import ExperimentIndex
from board.pi_ultra import PiUltraStatusService
from board.quota import PhanthyQuotaService

_MIME = {".html": "text/html; charset=utf-8", ".css": "text/css; charset=utf-8", ".js": "application/javascript; charset=utf-8", ".mjs": "application/javascript; charset=utf-8", ".json": "application/json; charset=utf-8", ".svg": "image/svg+xml", ".png": "image/png", ".ico": "image/x-icon"}
_LARGE_POST = {"/api/launcher/preflight", "/api/launcher/start", "/api/launcher/views", "/api/launcher/templates"}
_LAUNCHER_POST = {"/api/launcher/views": ("save_view", "save_view_failed"), "/api/launcher/views/delete": ("delete_view", "delete_view_failed"), "/api/launcher/templates": ("save_template", "save_template_failed"), "/api/launcher/templates/delete": ("delete_template", "delete_template_failed"), "/api/launcher/alerts/read": ("mark_alerts_read", "alerts_read_failed")}
_ALLOWED_POST = set(_LAUNCHER_POST) | {"/api/launcher/preflight", "/api/harvest/submit", "/api/launcher/start", "/api/launcher/note", "/api/launcher/stop", "/api/launcher/context-reset", "/api/launcher/auth/verify", "/api/overview/running-ai-summary"}
_GET_DIRECT = {"/health": "get_health", "/api/health": "get_health", "/api/lines": "get_lines", "/api/mlebench": "get_mlebench", "/api/harvest/jobs": "get_harvest_jobs"}
_GET_LAUNCHER = {"/api/launcher/plans": "get_plans", "/api/launcher/views": "get_views", "/api/launcher/templates": "get_templates", "/api/launcher/alerts": "get_alerts"}
_SEC_HEADERS = (("X-Content-Type-Options", "nosniff"), ("X-Frame-Options", "DENY"), ("Content-Security-Policy", "frame-ancestors 'none'"))


_q1 = lambda query, *keys, default="": next((query[k][0] for k in keys if query.get(k)), default)
_qflag = lambda query, key: _q1(query, key, default="0").strip().lower() in {"1", "true", "yes"}
_opt_bool = lambda raw: True if (v := (raw or "").strip().lower()) in {"1", "true", "yes", "on"} else (False if v in {"0", "false", "no", "off"} else None)
_err_status = lambda err: HTTPStatus.BAD_REQUEST if (err.startswith("invalid_") or err == "binary_file_not_readable") else (HTTPStatus.FORBIDDEN if err == "forbidden_path" else (HTTPStatus.NOT_FOUND if err.endswith("_not_found") else HTTPStatus.INTERNAL_SERVER_ERROR))


def _norm_host(raw: str, default_port: int = 80) -> Optional[Tuple[str, int]]:
    if not (s := (raw or "").strip()) or any(c in s for c in ("/", "\\", "@", " ")):
        return None
    with contextlib.suppress(ValueError):
        p = urllib.parse.urlsplit(f"http://{s}")
        return (p.hostname.lower(), p.port if p.port is not None else default_port) if p.hostname else None
    return None


class ExperimentBoardHTTPServer(ThreadingHTTPServer):
    daemon_threads, allow_reuse_address = True, True

    def __init__(self, server_address: Tuple[str, int], store: BoardStateStore, web_dir: Path) -> None:
        self.store, self.experiments, self.phanthy_quota, self.pi_ultra_status, self.web_dir = store, ExperimentIndex(store=store), PhanthyQuotaService(), PiUltraStatusService(), web_dir.resolve()
        if getattr(store, "_launcher", None) is not None:
            store._launcher.phanthy_quota_provider = lambda: self.phanthy_quota
            store._launcher.pi_ultra_status_provider = lambda: self.pi_ultra_status
        host = str(server_address[0] if server_address else "").strip("[]")
        self.bind_host, self.loopback_only = host, is_loopback_host(host)
        with contextlib.suppress(ValueError):
            if host and ipaddress.ip_address(host).version == 6:
                self.address_family, server_address = socket.AF_INET6, (host, int(server_address[1]))
        super().__init__(server_address, ExperimentBoardHandler)


class ExperimentBoardHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def _accepts_gzip(self) -> bool:
        raw = (self.headers.get("Accept-Encoding") or "").lower()
        for part in (raw.split(",") if "gzip" in raw else ()):
            if (toks := [t.strip() for t in part.split(";") if t.strip()]) and toks[0] == "gzip":
                try:
                    if all(float(p.replace(" ", "")[2:]) > 0.0 for p in toks[1:] if p.replace(" ", "").startswith("q=")):
                        return True
                except ValueError:
                    return True
        return False

    def _send(self, st: int, body: bytes, ctype: str, head: bool = False, no_store: bool = False) -> None:
        gz = len(body) >= 1024 and ctype.startswith(("application/json", "application/javascript", "text/", "image/svg+xml")) and self._accepts_gzip()
        wire = gzip.compress(body, compresslevel=5) if gz else body
        self.send_response(st)
        hdrs = [("Content-Type", ctype)]
        if gz:
            hdrs += [("Content-Encoding", "gzip"), ("Vary", "Accept-Encoding")]
        hdrs += [("Content-Length", str(len(wire))), ("Cache-Control", "no-store, max-age=0" if no_store else "no-cache")]
        if no_store:
            hdrs.append(("Pragma", "no-cache"))
        hdrs += list(_SEC_HEADERS)
        for hk, hv in hdrs:
            self.send_header(hk, hv)
        self.end_headers()
        if not head and wire:
            self.wfile.write(wire)

    def _json(self, st: int, data: Dict[str, Any], head: bool = False, no_store: bool = False) -> None:
        self._send(st, json.dumps(data, ensure_ascii=False, allow_nan=False).encode("utf-8"), "application/json; charset=utf-8", head=head, no_store=no_store)

    def _send_res(self, res: Any, err: Optional[str], st: int, fb: str, head: bool = False) -> None:
        self._json(st, {"ok": False, "error": err or fb} if (err or res is None) else res, head=head)

    def _auth_state(self) -> Dict[str, bool]:
        cfg = self.server.store.config  # type: ignore[attr-defined]
        exp = load_operator_token(getattr(cfg, "operator_token", None), getattr(cfg, "operator_token_file", None))
        ip = str(self.client_address[0] or "") if isinstance(self.client_address, tuple) and self.client_address else ""
        if getattr(self.server, "loopback_only", False) and is_loopback_host(ip):
            return {"auth_required": False, "loopback_only": True, "configured": bool(exp), "unlocked": True}
        prov = (self.headers.get("X-RSI-Operator-Token") or "").strip()
        return {"auth_required": True, "loopback_only": False, "configured": bool(exp), "unlocked": bool(exp and prov and hmac.compare_digest(prov.encode(), exp.encode()))}

    def _check_host(self, head: bool = False) -> bool:
        if not getattr(self.server, "loopback_only", False):
            return True
        hn, port = _norm_host(self.headers.get("Host") or ""), int(getattr(self.server, "server_port", 0) or 0)
        if hn and hn[0] in {"127.0.0.1", "localhost", "::1"} and (port <= 0 or hn[1] == port):
            return True
        self.close_connection = True
        self._json(HTTPStatus.FORBIDDEN, {"ok": False, "error": "invalid_host_header"}, head=head)
        return False

    def _require_auth(self, close: bool = False, head: bool = False) -> Optional[Dict[str, bool]]:
        st = self._auth_state()
        if not st["auth_required"] or (st["configured"] and st["unlocked"]):
            return st
        if close:
            self.close_connection = True
        self._json(HTTPStatus.SERVICE_UNAVAILABLE if not st["configured"] else HTTPStatus.UNAUTHORIZED, {"ok": False, "error": "operator_auth_not_configured" if not st["configured"] else "operator_auth_required"}, head=head)
        return None

    def _check_post_headers(self) -> Optional[Tuple[int, str]]:
        parts = [p.strip() for p in (self.headers.get("Content-Type") or "").strip().split(";")]
        if not parts or parts[0].lower() != "application/json":
            return HTTPStatus.UNSUPPORTED_MEDIA_TYPE, "unsupported_media_type"
        for param in (x for x in parts[1:] if x):
            if "=" not in param:
                return HTTPStatus.UNSUPPORTED_MEDIA_TYPE, "unsupported_media_type"
            k, _, v = param.partition("=")
            if k.strip().lower() == "charset" and v.strip().strip('"').lower() not in {"utf-8", "utf8"}:
                return HTTPStatus.UNSUPPORTED_MEDIA_TYPE, "unsupported_charset"
        if (sec := (self.headers.get("Sec-Fetch-Site") or "").strip().lower()) and sec not in {"same-origin", "none"}:
            return HTTPStatus.FORBIDDEN, "cross_site_forbidden"
        if not (origin := (self.headers.get("Origin") or "").strip()):
            return None
        if origin.lower() == "null":
            return HTTPStatus.FORBIDDEN, "origin_forbidden"
        try:
            p = urllib.parse.urlsplit(origin)
            oport = p.port if p.port is not None else 80
        except ValueError:
            return HTTPStatus.FORBIDDEN, "origin_invalid"
        if p.scheme != "http" or not p.hostname or p.path not in {"", "/"} or p.query or p.fragment:
            return HTTPStatus.FORBIDDEN, "origin_mismatch"
        hn = _norm_host(self.headers.get("Host") or "")
        return (HTTPStatus.FORBIDDEN, "host_mismatch") if hn is None else ((HTTPStatus.FORBIDDEN, "origin_mismatch") if (p.hostname.lower(), oport) != hn else None)

    def _serve_logs(self, store: BoardStateStore, rid: str, query: Dict[str, list[str]], head: bool) -> None:
        if not rid:
            return self._json(HTTPStatus.NOT_FOUND, {"error": "run_not_found"}, head=head)
        tail = 120
        with contextlib.suppress(ValueError):
            tail = int(_q1(query, "tail", default="120"))
        data, err = store.get_run_logs(run_id=rid, source=_q1(query, "source", default="events"), tail=tail)
        self._json(_err_status(err), {"error": err}, head=head) if err else self._json(HTTPStatus.OK, data or {}, head=head)

    def _handle_api(self, path: str, query: Dict[str, list[str]], head: bool) -> None:
        store: BoardStateStore = self.server.store  # type: ignore[attr-defined]
        if path in _GET_DIRECT:
            return self._json(HTTPStatus.OK, getattr(store, _GET_DIRECT[path])(), head=head)
        if path in ("/api/experiments", "/api/experiments/detail"):
            return self._json(*self.server.experiments.query(store.config, path.endswith("/detail"), query), head=head)  # type: ignore[attr-defined]
        if path == "/api/overview":
            if comp := _q1(query, "summary_comp").strip():
                store.get_competition_summary(comp, refresh=_qflag(query, "summary_refresh"))
            return self._json(HTTPStatus.OK, store.get_overview(window=_q1(query, "window", default="7d")), head=head)
        if path in ("/api/compare", "/api/evolution"):
            return self._json(HTTPStatus.OK, (store.get_compare if path == "/api/compare" else store.get_evolution)(window=_q1(query, "window", default="all")), head=head)
        if path in ("/api/gen2/notes", "/api/gen2/bundle", "/api/gen2/bundle/file"):
            rid = _q1(query, "run_id", "id").strip()
            data, err = store.get_gen2_notes(rid) if path.endswith("/notes") else (store.get_gen2_bundle_file(rid, _q1(query, "section").strip(), _q1(query, "path").strip()) if path.endswith("/file") else store.get_gen2_bundle(rid))
            return self._json(_err_status(err), {"error": err}, head=head) if err else self._json(HTTPStatus.OK, data or {}, head=head)
        if path == "/api/bench-ledger":
            return self._json(HTTPStatus.OK, store.get_bench_ledger(**{k: _q1(query, k).strip() or None for k in ("benchmark", "purity", "campaign", "q")}), head=head)
        if path == "/api/quota/phanthy":
            return self._json(HTTPStatus.OK, (getattr(self.server, "phanthy_quota", None) or PhanthyQuotaService()).get_snapshot(force_refresh=_qflag(query, "force")), head=head, no_store=True)
        if path == "/api/status/pi-ultra":
            return self._json(HTTPStatus.OK, (getattr(self.server, "pi_ultra_status", None) or PiUltraStatusService()).get_snapshot(force_refresh=_qflag(query, "force")), head=head, no_store=True)
        if path == "/api/launcher/auth":
            return self._json(HTTPStatus.OK, self._auth_state(), head=head)
        if path in ("/api/launcher/catalog", "/api/launcher/jobs", "/api/launcher/context-reset", "/api/launcher/bundle", "/api/launcher/bundle/file", *_GET_LAUNCHER):
            if self._require_auth(head=head) is None:
                return
            if path == "/api/launcher/catalog":
                return self._json(HTTPStatus.OK, store.get_launcher_catalog(refresh_machines=_qflag(query, "refresh")), head=head)
            if path == "/api/launcher/jobs":
                return self._json(HTTPStatus.OK, store.get_launcher_jobs(), head=head)
            if path in _GET_LAUNCHER:
                return self._json(HTTPStatus.OK, getattr(store._launcher, _GET_LAUNCHER[path])(), head=head)
            if path == "/api/launcher/context-reset":
                return self._send_res(*store._launcher.context_reset(run_id=_q1(query, "run_id", "id").strip(), action="status", gen2_runs=store.get_gen2_runs_snapshot()), "context_reset_status_failed", head=head)
            return self._handle_launcher_bundle(store, path.endswith("/file"), query, head)
        if path == "/api/run/research":
            rid = _q1(query, "id").strip()
            data, err = store.get_run_research_report(run_id=rid, filename=_q1(query, "file").strip()) if rid else (None, "run_not_found")
            return self._json(_err_status(err), {"error": err}, head=head) if err else self._json(HTTPStatus.OK, data or {}, head=head)
        if path == "/api/summary":
            if not (comp := _q1(query, "competition").strip()):
                return self._json(HTTPStatus.BAD_REQUEST, {"error": "missing_competition"}, head=head)
            item = store.get_competition_summary(comp, refresh=_qflag(query, "refresh"))
            return self._json(HTTPStatus.OK, item, head=head) if item is not None else self._json(HTTPStatus.NOT_FOUND, {"error": "competition_not_found"}, head=head)
        if path == "/api/run":
            det = store.get_run_detail(_q1(query, "id").strip())
            return self._json(HTTPStatus.OK, det, head=head) if det is not None else self._json(HTTPStatus.NOT_FOUND, {"error": "run_not_found"}, head=head)
        if path == "/api/run/logs":
            return self._serve_logs(store, _q1(query, "id").strip(), query, head)
        if path.startswith("/api/runs/"):
            rest = path[len("/api/runs/"):]
            if rest.endswith("/ai-summary"):
                rid = urllib.parse.unquote(rest[:-len("/ai-summary")])
                if not rid or any(c in rid for c in ("/", "\\", "..", "\x00")):
                    return self._json(HTTPStatus.BAD_REQUEST, {"error": "invalid_run_id"}, head=head)
                data, err, st = store.get_run_ai_summary(rid)
                return self._json(st, {"error": err or "run_not_found"} if (err or data is None) else data, head=head)
            if rest.endswith("/logs"):
                rid = urllib.parse.unquote(rest[:-len("/logs")]).strip("/")
                return self._serve_logs(store, "" if "/" in rid else rid, query, head)
            rid = urllib.parse.unquote(rest).strip("/")
            det = store.get_run_detail(rid) if (rid and "/" not in rid) else None
            return self._json(HTTPStatus.OK, det, head=head) if det is not None else self._json(HTTPStatus.NOT_FOUND, {"error": "run_not_found"}, head=head)
        self._json(HTTPStatus.NOT_FOUND, {"error": "not_found"}, head=head)

    def _handle_launcher_bundle(self, store: BoardStateStore, is_file: bool, query: Dict[str, list[str]], head: bool) -> None:
        raw_mem, mem_spec = _q1(query, "memory").strip(), None
        if raw_mem:
            with contextlib.suppress(ValueError):
                mem_spec = json.loads(raw_mem)
            if not isinstance(mem_spec, dict):
                return self._json(HTTPStatus.BAD_REQUEST, {"error": "invalid_memory_query"}, head=head)
        params: Dict[str, Any] = {"target_id": _q1(query, "target_id").strip(), "startpoint_id": _q1(query, "startpoint_id").strip() or None, "default_skills": _opt_bool(_q1(query, "default_skills")), "tree_enabled": _opt_bool(_q1(query, "tree_enabled")), "tree_source_id": _q1(query, "tree_source_id").strip() or None, "isolate_cache": _opt_bool(_q1(query, "isolate_cache")), "dev_brief_id": _q1(query, "dev_brief_id").strip() or None, **({"section_id": _q1(query, "section").strip(), "rel_path": _q1(query, "path").strip()} if is_file else {})}
        data, err = (read_launcher_bundle_file if is_file else inspect_launcher_bundle)(store._launcher, gen2_runs=store.get_gen2_runs_snapshot(), default_skills_dir=getattr(store.config, "default_skills_dir", None), memory_spec=mem_spec, **params)
        self._json(_err_status(err), {"error": err}, head=head) if err else self._json(HTTPStatus.OK, data or {}, head=head)

    def _serve_static(self, raw_path: str, head: bool) -> None:
        root, rel = self.server.web_dir, urllib.parse.unquote(raw_path)  # type: ignore[attr-defined]
        rel_path = "index.html" if rel in {"/", "/web", "/web/"} else ((rel[5:] if rel.startswith("/web/") else rel.lstrip("/")) or "index.html")
        if "\\" in rel_path or "\x00" in rel_path or not (cand := (root / rel_path).resolve()).is_relative_to(root):
            return self._json(HTTPStatus.FORBIDDEN, {"error": "forbidden"}, head=head)
        if not cand.is_file():
            return self._json(HTTPStatus.NOT_FOUND, {"error": "not_found"}, head=head)
        try:
            body = cand.read_bytes()
        except OSError:
            return self._json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "read_error"}, head=head)
        suf = cand.suffix.lower()
        self._send(HTTPStatus.OK, body, _MIME.get(suf) or mimetypes.guess_type(str(cand))[0] or "application/octet-stream", head=head, no_store=suf in {".html", ".js", ".mjs", ".css"})

    def _dispatch(self, head: bool = False) -> None:
        if self._check_host(head=head):
            p = urllib.parse.urlsplit(self.path)
            path = p.path or "/"
            self._handle_api(path, urllib.parse.parse_qs(p.query, keep_blank_values=False), head) if (path == "/health" or path.startswith("/api/")) else self._serve_static(path, head)

    def do_GET(self) -> None:
        self._dispatch(head=False)

    def do_HEAD(self) -> None:
        self._dispatch(head=True)

    def _reject_write(self) -> None:
        self.close_connection = True
        self._json(HTTPStatus.METHOD_NOT_ALLOWED, {"error": "method_not_allowed"})

    do_PUT = do_DELETE = do_PATCH = _reject_write

    def _read_json(self, max_bytes: int) -> Tuple[Optional[Dict[str, Any]], Optional[Tuple[int, str]]]:
        try:
            length = int(self.headers.get("Content-Length") or "0")
        except ValueError:
            return None, (HTTPStatus.BAD_REQUEST, "invalid_content_length")
        if length < 0 or length > max_bytes:
            return None, (HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "payload_too_large")
        try:
            raw = self.rfile.read(length) if length > 0 else b"{}"
            if length > 0 and len(raw) != length:
                return None, (HTTPStatus.BAD_REQUEST, "incomplete_body")
            body = json.loads(raw.decode("utf-8"))
        except (socket.timeout, TimeoutError):
            return None, (HTTPStatus.REQUEST_TIMEOUT, "request_timeout")
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            return None, (HTTPStatus.BAD_REQUEST, "invalid_json")
        return (body, None) if isinstance(body, dict) else (None, (HTTPStatus.BAD_REQUEST, "invalid_json"))

    def do_POST(self) -> None:
        if not self._check_host():
            return
        path = urllib.parse.urlsplit(self.path).path or "/"
        is_run_ai = path.startswith("/api/runs/") and path.endswith("/ai-summary")
        if path not in _ALLOWED_POST and not is_run_ai:
            return self._reject_write()
        with contextlib.suppress(OSError):
            self.connection.settimeout(15.0)
        if (hdr_err := self._check_post_headers()) is not None:
            self.close_connection = True
            return self._json(hdr_err[0], {"ok": False, "error": hdr_err[1]})
        if (auth := self._require_auth(close=True)) is None:
            return
        body, rerr = self._read_json(65536 if path in _LARGE_POST else 16384)
        if rerr is not None or body is None:
            self.close_connection = True
            st, code = rerr or (HTTPStatus.BAD_REQUEST, "invalid_json")
            return self._json(st, {"ok": False, "error": code})
        store: BoardStateStore = self.server.store  # type: ignore[attr-defined]
        if path == "/api/overview/running-ai-summary":
            with contextlib.suppress(OSError):
                self.connection.settimeout(150.0)
            self._send_res(*store.generate_overview_running_ai_summary(refresh=bool(body.get("refresh", False))), "ai_summary_upstream_failed")
        elif is_run_ai:
            rid = urllib.parse.unquote(path[len("/api/runs/"): -len("/ai-summary")])
            if not rid or any(c in rid for c in ("/", "\\", "..", "\x00")):
                return self._json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "invalid_run_id"})
            with contextlib.suppress(OSError):
                self.connection.settimeout(150.0)
            self._send_res(*store.generate_run_ai_summary(rid, refresh=bool(body.get("refresh", False))), "ai_summary_upstream_failed")
        elif path == "/api/launcher/auth/verify":
            self._json(HTTPStatus.OK, {"ok": True, **auth})
        elif path == "/api/launcher/preflight":
            self._send_res(*store.preflight_launcher(body), "preflight_failed")
        elif path in _LAUNCHER_POST:
            method, fb = _LAUNCHER_POST[path]
            self._send_res(*getattr(store._launcher, method)(body), fb)
        elif path == "/api/harvest/submit":
            job, err, st = store.submit_harvest(competition=str(body.get("competition") or ""), run_id=str(body.get("run_id") or ""), candidate_id=str(body.get("candidate_id") or "") or None, retry=bool(body.get("retry")))
            self._json(st, {"ok": not err, **({"error": err} if err else {}), **({"job": job} if job is not None else {})})
        elif path == "/api/launcher/start":
            res, err, st = store.start_launcher(body)
            self._json(st, {"ok": False, "error": err, **({("preflight" if "preflight" in res else "job"): (res["preflight"] if "preflight" in res else res)} if isinstance(res, dict) else {})} if err else {"ok": True, "job": res})
        elif path == "/api/launcher/note":
            self._send_res(*store.send_launcher_note(run_id=str(body.get("run_id") or ""), text=str(body.get("text") or ""), sender="owner"), "note_failed")
        elif path == "/api/launcher/context-reset":
            if (action := str(body.get("action") or "").strip().lower()) not in ("request", "cancel"):
                return self._json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "invalid_context_reset_action"})
            self._send_res(*store._launcher.context_reset(run_id=str(body.get("run_id") or ""), action=action, request_id=str(body.get("request_id") or "") or None, gen2_runs=store.get_gen2_runs_snapshot()), "context_reset_failed")
        elif path == "/api/launcher/stop":
            self._send_res(*store.stop_launcher_run(run_id=str(body.get("run_id") or ""), confirm=body.get("confirm") is True, reason=str(body.get("reason") or "owner_board_stop")), "stop_failed")


def create_server(config: Optional[BoardConfig] = None, store: Optional[BoardStateStore] = None) -> ExperimentBoardHTTPServer:
    cfg = config or BoardConfig.from_env()
    return ExperimentBoardHTTPServer((cfg.host, cfg.port), store or BoardStateStore(cfg), cfg.web_dir)
