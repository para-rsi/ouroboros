"""ChatGPT/Codex OAuth subscription token store, refresh, and quota check."""
from base64 import urlsafe_b64decode
import http.client, json, time
from pathlib import Path
from ._errors import SubscriptionAuthError
from ._host import read_object, write_object

TOKEN_STORE = Path.home() / ".config/rsi-secrets/pi-chatgpt-subscription.json"
TOKEN_HOST, BACKEND_HOST, BACKEND_PATH, CLIENT_ID = "auth.openai.com", "chatgpt.com", "/backend-api/codex/responses", "app_EMoamEEZ73f0CkXaXp7hrann"
_Q_HDRS = ("x-codex-primary-used-percent", "x-codex-primary-reset-after-seconds", "x-codex-secondary-used-percent", "x-codex-secondary-reset-after-seconds", "retry-after")
def https(host, timeout=30):
    conn = http.client.HTTPSConnection("127.0.0.1", 17891, timeout=timeout)
    conn.set_tunnel(host, 443)
    return conn
def account_id(token: str) -> str | None:
    if len(parts := str(token or "").split(".")) < 2:
        return None
    try:
        claims = json.loads(urlsafe_b64decode((parts[1] + "=" * (-len(parts[1]) % 4)).encode("ascii")).decode("utf-8"))
        auth = claims.get("https://api.openai.com/auth") if isinstance(claims, dict) else None
        return auth.get("chatgpt_account_id") if isinstance(auth, dict) else None
    except Exception:
        return None
class TokenStore:
    def __init__(self, path=TOKEN_STORE, *, connect=https, clock=time.time):
        self.path, self.connect, self.clock = Path(path), connect, clock
    def credentials(self) -> dict:
        if not self.path.is_file():
            raise SubscriptionAuthError(f"missing token store: {self.path}")
        doc = read_object(self.path, "token store")
        toks = doc.get("tokens") if isinstance(doc.get("tokens"), dict) else doc
        if "access" in toks:
            return dict(access_token=toks["access"], refresh_token=toks.get("refresh"), expires=toks.get("expires"))
        if not toks.get("access_token"):
            raise SubscriptionAuthError("missing access_token in token store")
        return dict(toks)
    validate = lambda self: {"ok": True, "account_id": account_id((t := self.credentials())["access_token"]), "has_refresh_token": bool(t.get("refresh_token"))}
    def save_login(self, tokens: dict) -> None:
        doc = read_object(self.path, "token store") if self.path.is_file() else {}
        (doc["tokens"] if isinstance(doc.get("tokens"), dict) else doc).update(tokens)
        write_object(self.path, doc)
class Subscription:
    def __init__(self, store: TokenStore | None = None, *, policy: str = "pause", used_percent_limit: float | None = 95, connect=https, clock=time.time):
        self.store, self.policy, self.connect, self.clock = store or TokenStore(), policy, connect, clock
        self.used_percent_limit = self.limit = float(used_percent_limit) if used_percent_limit is not None else None
        self._creds, self._quota = None, {"low": False, "policy": policy, "pause_until": None, "used_percent": None, "limit": self.used_percent_limit}
    def reload_credentials(self) -> dict:
        self._creds = self.store.credentials()
        return dict(self._creds)
    def _access_token(self) -> str:
        return str(self.reload_credentials()["access_token"])
    def observe_quota(self, headers) -> dict:
        status = getattr(headers, "status", None)
        lm = {k: headers.getheader(k) for k in _Q_HDRS if headers.getheader(k) is not None} if hasattr(headers, "getheader") else {str(k).lower(): v for k, v in (headers or {}).items()}
        used_raw, reset_raw = (lm.get("x-codex-primary-used-percent") or lm.get("x-codex-secondary-used-percent")), (lm.get("x-codex-primary-reset-after-seconds") or lm.get("x-codex-secondary-reset-after-seconds") or lm.get("retry-after"))
        if status == 429:
            try:
                sec = max(1.0, float(reset_raw or 60))
            except (TypeError, ValueError):
                sec = 60.0
            self._quota = {"low": True, "policy": self.policy, "pause_until": self.clock() + sec, "used_percent": self._quota.get("used_percent"), "limit": self.used_percent_limit}
        elif used_raw is not None:
            try:
                used = float(used_raw)
                low = bool(self.used_percent_limit and self.used_percent_limit > 0 and used >= self.used_percent_limit)
                self._quota = {"low": low, "policy": self.policy, "pause_until": (self.clock() + float(reset_raw or 300) if low else None), "used_percent": used, "limit": self.used_percent_limit}
            except ValueError:
                pass
        return dict(self._quota)
    quota = lambda self: {**self._quota, "low": bool(self._quota["low"] and (self._quota["pause_until"] or 0) > self.clock()), "quota_limit": 0 if self.used_percent_limit is None else self.used_percent_limit}
    def request(self, method: str, path: str, body: bytes, headers: dict | None = None, *, timeout: float = 120.0):
        tok = self._access_token()
        hdrs = {k: v for k, v in (headers or {}).items() if k.lower() not in ("host", "authorization")}
        hdrs.update({"Authorization": f"Bearer {tok}", "Originator": "pi", "OpenAI-Beta": "responses=experimental", "Accept": "text/event-stream", "Content-Type": "application/json", "Connection": "close"})
        if aid := account_id(tok):
            hdrs["ChatGPT-Account-Id"] = aid
        conn = self.connect(BACKEND_HOST, timeout=timeout)
        conn.request(method, BACKEND_PATH if path.endswith("/responses") else path, body=body, headers=hdrs)
        resp = conn.getresponse()
        self.observe_quota(resp)
        return conn, resp
