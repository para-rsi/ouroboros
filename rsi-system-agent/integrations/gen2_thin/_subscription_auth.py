"""Pure-plumbing Pi OAuth token store and ChatGPT subscription transport."""

from __future__ import annotations

import base64
from contextlib import closing
from http.client import HTTPSConnection
import json
import os
from pathlib import Path
from threading import Lock
import time
from urllib.parse import urlencode

from ._errors import SubscriptionAuthError
from ._host import locked, read_object, write_object

TOKEN_STORE = Path.home() / ".config/rsi-secrets/pi-chatgpt-subscription.json"
CLIENT_ID = "app_EMoamEEZ73f0CkXaXp7hrann"
TOKEN_HOST = "auth.openai.com"
BACKEND_HOST = "chatgpt.com"
BACKEND_PATH = "/backend-api/codex/responses"


def https(host: str, timeout: float = 30) -> HTTPSConnection:
    conn = HTTPSConnection("127.0.0.1", 17891, timeout=timeout)
    conn.set_tunnel(host, 443)
    return conn


def account_id(token: str) -> str:
    try:
        middle = token.split(".")[1]
        value = json.loads(base64.urlsafe_b64decode(middle + "=" * (-len(middle) % 4)))
        account = value["https://api.openai.com/auth"]["chatgpt_account_id"]
        if not isinstance(account, str) or not account.isascii() or not account.isprintable():
            raise ValueError
        return account
    except (ValueError, KeyError, IndexError, TypeError):
        raise SubscriptionAuthError("subscription token lacks an account claim") from None


class TokenStore:
    def __init__(self, path=TOKEN_STORE, *, connect=https, clock=time.time):
        self.path, self.connect, self.clock = Path(path), connect, clock

    def _read(self) -> dict:
        info = self.path.lstat()
        if self.path.is_symlink() or info.st_uid != os.getuid() or info.st_mode & 0o077:
            raise SubscriptionAuthError("subscription token store requires mode 0600")
        return read_object(self.path, "subscription token store")

    def save_login(self, row: dict) -> None:
        account_id(row["access"])
        if not row.get("refresh") or not isinstance(row.get("expires"), (int, float)):
            raise SubscriptionAuthError("invalid OAuth login receipt")
        self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with locked(self.path.with_suffix(".lock")):
            write_object(self.path, {key: row[key] for key in ("access", "refresh", "expires")})

    def validate(self) -> str:
        row = self._read()
        return account_id(row["access"])

    def credentials(self, *, force_refresh: bool = False) -> tuple[str, str]:
        with locked(self.path.with_suffix(".lock")):
            row = self._read()
            now = self.clock()
            if force_refresh or row["expires"] <= (now + 60) * 1000:
                row = self._refresh(row, now)
            return row["access"], account_id(row["access"])

    def _refresh(self, row: dict, now: float) -> dict:
        body = urlencode({"grant_type": "refresh_token", "client_id": CLIENT_ID, "refresh_token": row["refresh"]})
        with closing(self.connect(TOKEN_HOST, timeout=15)) as connection:
            connection.request(
                "POST",
                "/oauth/token",
                body,
                {"Host": TOKEN_HOST, "Content-Type": "application/x-www-form-urlencoded"},
            )
            with connection.getresponse() as response:
                if response.status != 200:
                    if 400 <= response.status < 500 and response.status != 429:
                        raise SubscriptionAuthError("subscription OAuth refresh was rejected")
                    raise OSError("subscription OAuth refresh temporarily unavailable")
                raw = json.loads(response.read(65536))
        if type(raw.get("expires_in")) is not int or raw["expires_in"] <= 0 or not raw.get("refresh_token"):
            raise SubscriptionAuthError("invalid OAuth refresh receipt")
        if account_id(raw["access_token"]) != account_id(row["access"]):
            raise SubscriptionAuthError("OAuth refresh changed the account")
        row = dict(access=raw["access_token"], refresh=raw["refresh_token"], expires=(now + raw["expires_in"]) * 1000)
        write_object(self.path, row)
        return row


class Subscription:
    def __init__(self, store: TokenStore, *, policy: str = "pause", used_percent_limit: float = 95, connect=https):
        if policy not in ("pause", "fallback_gateway") or not 0 < used_percent_limit <= 100:
            raise ValueError("invalid subscription quota policy")
        self.store, self.connect, self.policy = store, connect, policy
        self.limit, self.until, self.used = used_percent_limit, 0, None
        self.lock = Lock()

    def quota(self) -> dict:
        with self.lock:
            return dict(
                policy=self.policy,
                used_percent=self.used,
                pause_until=self.until or None,
                low=time.time() < self.until,
            )

    def observe_quota(self, response) -> None:
        now = time.time()
        windows = []
        for window in ("primary", "secondary"):
            try:
                percent = float(response.getheader(f"x-codex-{window}-used-percent"))
                reset = float(response.getheader(f"x-codex-{window}-reset-after-seconds") or 60)
                if 0 <= percent <= 100:
                    windows.append((percent, now + min(max(reset, 1), 7 * 86400)))
            except (TypeError, ValueError):
                pass
        with self.lock:
            if windows:
                self.used = max(percent for percent, _ in windows)
                self.until = max((until for percent, until in windows if percent >= self.limit), default=0)
            if response.status == 429:
                try:
                    delay = max(1, min(86400, float(response.getheader("Retry-After") or 60)))
                except ValueError:
                    delay = 60
                self.until = max(now + delay, self.until)

    def reload_credentials(self, *, force_refresh: bool = False) -> tuple[str, str]:
        """Force re-reading credentials from disk (and refresh if expired or forced)."""
        return self.store.credentials(force_refresh=force_refresh)

    def request(self, method: str, payload: bytes, session: str, timeout: float):
        if method != "/v1/responses":
            raise SubscriptionAuthError("subscription transport requires Responses")
        token, account = self.store.credentials()
        headers = {
            "Host": BACKEND_HOST,
            "Authorization": "Bearer " + token,
            "ChatGPT-Account-Id": account,
            "Originator": "pi",
            "OpenAI-Beta": "responses=experimental",
            "Accept": "text/event-stream",
            "Content-Type": "application/json",
            "Connection": "close",
            "Session-Id": session,
            "X-Client-Request-Id": session,
        }
        conn = self.connect(BACKEND_HOST, timeout=timeout)
        try:
            conn.request("POST", BACKEND_PATH, payload, headers)
            response = conn.getresponse()
            self.observe_quota(response)
            return conn, response
        except BaseException:
            conn.close()
            raise
