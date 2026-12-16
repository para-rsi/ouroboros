"""Public downloads and guarded read-only fetch via GPU16 17891 proxy."""
from contextlib import suppress
from http.client import HTTPConnection, HTTPSConnection
import ipaddress, json, os, posixpath, re, socket, ssl
from urllib.parse import unquote, urljoin, urlsplit
from .control_plane import gpu16_only
DOWNLOAD_PROXY, PROXY_NAMES, DIRECT = "http://127.0.0.1:17891", ("http_proxy", "https_proxy", "all_proxy"), "localhost,127.0.0.1,::1,.phanthy.com"
SEARCH_HOSTS, PAPER_HOSTS = ("api.tavily.com", "google.serper.dev", "api.github.com"), ("export.arxiv.org", "api.openalex.org", "arxiv.org")
HF_ALLOWED_DOMAINS = ("huggingface.co", "hf.co", "xethub.hf.co")
_FORBIDDEN_ANON_HEADERS = frozenset({"authorization", "cookie", "proxy-authorization"})
FORBIDDEN_PORTS, INTERNAL_SUFFIXES, DEFAULT_BLOCKED_HOSTS = frozenset({17890, 17891, 7890}), ("localhost", ".local", ".internal", ".4pd.io", ".lan", ".home.arpa"), ("mobile.events.data.microsoft.com",)
_DOMAIN_RE, _REDIRECT_CODES = re.compile(r"(?=.{1,253}$)[a-z0-9](?:[a-z0-9.-]*[a-z0-9])?", re.ASCII), frozenset({301, 302, 303, 307, 308})
DEFAULT_FETCH_TIMEOUT, DEFAULT_FETCH_MAX_BYTES, DEFAULT_FETCH_MAX_REDIRECTS = 25.0, 2097152, 5
KAGGLE_DOMAIN, KAGGLE_API_HOST = "kaggle.com", "api.kaggle.com"
KAGGLE_FORBIDDEN_FIRST_SEGMENTS = frozenset({"submissions", "account", "settings", "me", "notifications", "messages", "api"})
KAGGLE_FORBIDDEN_SUBSEGMENTS = frozenset({"submissions", "settings", "edit", "collaborators", "delete"})
is_kaggle_host = lambda h: (n := (h or "").strip().casefold().rstrip(".")) == KAGGLE_DOMAIN or n.endswith("." + KAGGLE_DOMAIN)
def check_kaggle_forbidden_url(parsed, *, allow_kaggle_api=False):
    if not is_kaggle_host(host := (parsed.hostname or "").strip().casefold().rstrip(".")):
        return
    if (parsed.scheme or "").lower() != "https" or ((host == KAGGLE_API_HOST or host.endswith("." + KAGGLE_API_HOST)) and not allow_kaggle_api):
        raise PermissionError("kaggle_https_or_api_forbidden")
    if host == KAGGLE_API_HOST or host.endswith("." + KAGGLE_API_HOST):
        return
    raw = parsed.path or "/"
    for v in (raw, d1 := unquote(raw), unquote(d1)):
        if "\\" in v or "\x00" in v or ".." in v.split("/") or ((s := [x.lower() for x in posixpath.normpath("/" + v.lstrip("/")).split("/") if x and x != "."]) and (s[0] in KAGGLE_FORBIDDEN_FIRST_SEGMENTS or "submissions" in s or (s[0] in ("competitions", "c") and len(s) >= 3 and s[2] in KAGGLE_FORBIDDEN_SUBSEGMENTS) or (s[0] in ("code", "kernels", "datasets") and len(s) >= 4 and s[3] in KAGGLE_FORBIDDEN_SUBSEGMENTS))):
            raise PermissionError("kaggle_private_path_forbidden")
def enforce_proxy(proxy):
    if proxy != DOWNLOAD_PROXY:
        raise PermissionError("public downloads require GPU16 17891 proxy")
    return proxy
download_environment = lambda proxy=DOWNLOAD_PROXY, *, inherited=None: {**{k: (os.environ if inherited is None else inherited)[k] for k in ("HOME", "PATH", "LANG", "TZ", "SSL_CERT_FILE", "SSL_CERT_DIR") if k in (os.environ if inherited is None else inherited)}, **{k: enforce_proxy(proxy) for n in PROXY_NAMES for k in (n, n.upper())}, "NO_PROXY": DIRECT, "no_proxy": DIRECT, "PIP_CONFIG_FILE": os.devnull, "PIP_DISABLE_PIP_VERSION_CHECK": "1", "PIP_NO_INPUT": "1", "HF_HUB_DISABLE_XET": "1"}
def public_url(url, domains):
    p = urlsplit(url)
    if p.scheme != "https" or not (h := p.hostname) or p.username is not None or p.port not in (None, 443) or not any(h == d or h.endswith("." + d) for d in domains):
        raise PermissionError("public URL outside approved HTTPS sources")
    return p
class SearchTransportError(RuntimeError):
    def __init__(self, error_code, message, *, http_status=None):
        super().__init__(message)
        self.error_code, self.http_status, self.message = error_code, http_status, message
_is_bad_ip = lambda ip, d: ip in d or ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_multicast or ip.is_reserved or ip.is_unspecified
_host_matches = lambda h, ps: any((n := h.strip().casefold().rstrip(".")) == (q := p.strip().casefold().rstrip(".")) or n.endswith("." + q.lstrip(".")) for p in ps)
def validate_public_fetch_url(url, *, allowed_domains=None, blocked_domains=DEFAULT_BLOCKED_HOSTS, denied=None, resolve=socket.getaddrinfo, allow_kaggle_api=False):
    if not isinstance(url, str) or not url.strip():
        raise ValueError("empty URL")
    p = urlsplit(url.strip())
    if (sch := (p.scheme or "").lower()) not in ("http", "https") or not p.hostname or p.username is not None or p.password is not None or (port := p.port or (443 if sch == "https" else 80)) in FORBIDDEN_PORTS or not (1 <= port <= 65535):
        raise PermissionError("forbidden URL, credentials, or port")
    host, denied_ips, lit = p.hostname.strip().casefold().rstrip("."), set(), None
    with suppress(OSError):
        denied_ips = denied if denied is not None else {ipaddress.ip_address(r[4][0]) for r in socket.getaddrinfo(socket.gethostname(), None)}
    with suppress(ValueError):
        lit = ipaddress.ip_address(host.strip("[]"))
    if (lit is not None and _is_bad_ip(lit, denied_ips)) or (lit is None and (not _DOMAIN_RE.fullmatch(host) or "." not in host or host in ("localhost", "localhost.localdomain") or any(host.endswith(s) for s in INTERNAL_SUFFIXES))) or (blocked_domains and _host_matches(str(lit or host), blocked_domains)) or (allowed_domains is not None and not _host_matches(str(lit or host), allowed_domains)):
        raise PermissionError("invalid, internal, private, or blocked destination")
    if lit is None:
        check_kaggle_forbidden_url(p, allow_kaggle_api=allow_kaggle_api)
        try:
            try:
                raw_ans = resolve(host, port, type=socket.SOCK_STREAM)
            except socket.gaierror as exc:
                if exc.errno != socket.EAI_AGAIN:
                    raise
                raw_ans = resolve(host, port, type=socket.SOCK_STREAM)
            ans = [ipaddress.ip_address(r[4][0]) for r in raw_ans]
        except OSError:
            raise PermissionError("destination DNS verification failed") from None
        if not ans or any(_is_bad_ip(ip, denied_ips) for ip in ans):
            raise PermissionError("destination resolved to disallowed IP")
    return p, port
class SearchTransport:
    def __init__(self, proxy=DOWNLOAD_PROXY, *, connection=HTTPSConnection):
        self.proxy, self.connection = urlsplit(enforce_proxy(proxy)), connection
    def _request_json(self, method, url, *, data=None, headers=None):
        gpu16_only()
        tgt, conn = public_url(url, SEARCH_HOSTS), self.connection(self.proxy.hostname, self.proxy.port, timeout=12)
        target_path = (tgt.path or "/") + ("?" + tgt.query if tgt.query else "")
        req_headers = {"Host": tgt.hostname, **(headers or {})}
        body = None
        if data is not None:
            req_headers.setdefault("Content-Type", "application/json")
            body = json.dumps(data)
        try:
            conn.set_tunnel(tgt.hostname, 443)
            conn.request(method, target_path, body=body, headers=req_headers)
            with conn.getresponse() as resp:
                if resp.status != 200:
                    raise SearchTransportError(f"search_provider_http_{resp.status}", f"HTTP {resp.status}", http_status=resp.status)
                return json.loads(resp.read(1048576).decode("utf-8", errors="replace"))
        except SearchTransportError:
            raise
        except (TimeoutError, OSError) as exc:
            raise SearchTransportError("search_timeout" if isinstance(exc, TimeoutError) else "search_transport_error", str(exc), http_status=504 if isinstance(exc, TimeoutError) else 502) from None
        finally:
            conn.close()
    def post_json(self, url, data, headers):
        return self._request_json("POST", url, data=data, headers=headers)
    def get_json(self, url, headers=None):
        return self._request_json("GET", url, headers=headers)
class ProxyFetchTransport:
    def __init__(self, proxy=DOWNLOAD_PROXY, *, allowed_domains=None, blocked_domains=DEFAULT_BLOCKED_HOSTS, max_bytes=DEFAULT_FETCH_MAX_BYTES, timeout=DEFAULT_FETCH_TIMEOUT, max_redirects=DEFAULT_FETCH_MAX_REDIRECTS, http_connection=HTTPConnection, https_connection=HTTPSConnection, resolve=socket.getaddrinfo, denied=None, anonymous=False):
        self.proxy, self.allowed_domains, self.blocked_domains = urlsplit(enforce_proxy(proxy)), (tuple(allowed_domains) if allowed_domains is not None else None), tuple(blocked_domains or ())
        self.max_bytes, self.timeout, self.max_redirects, self.http_connection, self.https_connection, self.resolve, self.denied, self.anonymous = int(max_bytes), float(timeout), int(max_redirects), http_connection, https_connection, resolve, denied, bool(anonymous)
    def get(self, url, *, headers=None, timeout=None, max_bytes=None):
        return self._get(url, headers=headers, timeout=timeout, max_bytes=max_bytes)
    def download(self, url, consume, *, timeout=None):
        return self._get(url, timeout=timeout, consume=consume)
    def _get(self, url, *, headers=None, timeout=None, max_bytes=None, consume=None):
        gpu16_only()
        if self.anonymous and any(str(k).strip().lower() in _FORBIDDEN_ANON_HEADERS for k in (headers or {})):
            raise PermissionError("anonymous_fetch_forbids_auth_headers")
        extra_hdrs = {k: v for k, v in (headers or {}).items() if not self.anonymous or str(k).strip().lower() not in _FORBIDDEN_ANON_HEADERS}
        to, mb, hdrs, cur = float(self.timeout if timeout is None else timeout), int(self.max_bytes if max_bytes is None else max_bytes), {"User-Agent": "rsi-lab-fetch/1.0", "Accept-Encoding": "identity", "Connection": "close", **extra_hdrs}, url
        for hops in range(self.max_redirects + 1):
            parsed, port = validate_public_fetch_url(cur, allowed_domains=self.allowed_domains, blocked_domains=self.blocked_domains, denied=self.denied, resolve=self.resolve)
            sch, host = parsed.scheme.lower(), parsed.hostname
            if consume is not None and sch != "https":
                raise PermissionError("asset download requires HTTPS")
            pq, hh = (parsed.path or "/") + ("?" + parsed.query if parsed.query else ""), host if (port == 443 and sch == "https") or (port == 80 and sch == "http") else f"{host}:{port}"
            conn = (self.https_connection if sch == "https" else self.http_connection)(self.proxy.hostname, self.proxy.port, timeout=to)
            try:
                sch == "https" and conn.set_tunnel(host, port)
                conn.request("GET", pq if sch == "https" else cur, headers={"Host": hh, **hdrs})
                with conn.getresponse() as resp:
                    st, ct, loc = int(resp.status), (resp.getheader("Content-Type") or "").strip(), resp.getheader("Location")
                    if st in _REDIRECT_CODES and loc:
                        if hops >= self.max_redirects:
                            raise SearchTransportError("fetch_too_many_redirects", "too many redirects", http_status=502)
                        cur = urljoin(cur, loc.strip())
                        continue
                    if st >= 400 or (consume is not None and st != 200):
                        raise SearchTransportError(f"fetch_http_{st}", f"HTTP {st}", http_status=st)
                    if consume is not None:
                        return consume(resp)
                    raw = resp.read(mb + 1)
                    return {"url": url, "final_url": cur, "status": st, "content_type": ct, "body": raw[:mb], "bytes": min(len(raw), mb), "truncated": len(raw) > mb, "redirects": hops}
            except (PermissionError, ValueError, SearchTransportError):
                raise
            except (TimeoutError, OSError, ssl.SSLError) as exc:
                raise SearchTransportError("fetch_timeout" if isinstance(exc, TimeoutError) else "fetch_transport_error", str(exc), http_status=504 if isinstance(exc, TimeoutError) else 502) from None
            finally:
                conn.close()
