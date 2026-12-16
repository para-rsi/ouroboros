#!/usr/bin/env python3
"""Universal read-only Kaggle competition intelligence fetcher (Python 3.10+ stdlib only).

Fetches pure-objective competition metadata, live leaderboard, full discussion topics &
replies, and public notebooks (including notebooks linked via independent Kaggle datasets)
through the configured Host proxy, then writes offline artifacts + zero-dependency lookup.py
and SHA-256 FETCH_MANIFEST.json. Never performs submissions or writes to Kaggle, and never
prints or persists credentials.
"""
from __future__ import annotations

import argparse
import base64
from contextlib import suppress
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from html import unescape
import json
import math
import os
from pathlib import Path
import re
import shlex
import socket
import ssl
import sys
import time
from typing import Any, Callable, Sequence
import urllib.error
import urllib.parse
import urllib.request

KAGGLE_API_BASE = "https://api.kaggle.com/v1"
DEFAULT_PROXY = "http://127.0.0.1:17891"
DEFAULT_TIMEOUT = 30.0
DEFAULT_MAX_NOTEBOOKS = 20
FORBIDDEN_PROXY_PORTS = frozenset({17890, 7890, 47890})
TRANSIENT_HTTP_CODES = frozenset({408, 429, 500, 502, 503, 504})
CST = timezone(timedelta(hours=8))

_DATASET_URL_RE = re.compile(
    r"(?:https?://(?:www\.)?kaggle\.com)?/datasets/([A-Za-z0-9][A-Za-z0-9_-]{0,63})/([A-Za-z0-9][A-Za-z0-9._-]{0,127})",
    re.IGNORECASE,
)
_SLUG_PART_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_IMG_TAG_RE = re.compile(r'<img\b[^>]*\bsrc=["\']([^"\']+)["\'][^>]*>', re.IGNORECASE)
_BR_P_RE = re.compile(r"<(?:br\s*/?|/p|/div|/li|/h[1-6]|/tr)>", re.IGNORECASE)
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_BASE64_IMG_RE = re.compile(
    r"!\[[^\]]*\]\(\s*data:image/[^)]+\)|<img\b[^>]*data:image/[^>]*>|data:image/[a-zA-Z0-9.+-]+;base64,[A-Za-z0-9+/=]{32,}",
    re.IGNORECASE,
)
_SECRET_SCRUB_PATTERNS = (
    re.compile(r"\bKGAT_[A-Za-z0-9_-]{12,}\b"),
    re.compile(r"\bsk-(?:proj-|live-|ant-|or-v1-)?[A-Za-z0-9_-]{16,}\b"),
    re.compile(r"\btvly-[A-Za-z0-9_-]{16,}\b"),
    re.compile(r"\b(?:ghp_|gho_|github_pat_)[A-Za-z0-9_]{16,}\b"),
    re.compile(r"\bAIza[0-9A-Za-z_-]{20,}\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"-----BEGIN(?: [A-Z0-9]+)* PRIVATE KEY-----[\s\S]*?-----END(?: [A-Z0-9]+)* PRIVATE KEY-----"),
    re.compile(r'"key"\s*:\s*"[0-9a-fA-F]{24,}"'),
    re.compile(
        r"\b((?:KAGGLE_KEY|KAGGLE_API_TOKEN|TAVILY_API_KEY|SERPER_API_KEY|OPENAI_API_KEY|"
        r"PHANROUTER_API_KEY|KAGGLE_PHANROUTER_API_KEY|MAGPIE_GATEWAY_KEY|ANTHROPIC_API_KEY)\s*=\s*['\"]?)"
        r"[A-Za-z0-9_./+:-]{12,}['\"]?",
    ),
    re.compile(r"(?i)(authorization\s*[:=]\s*(?:bearer|basic)\s+)[^\s\"']+"),
)
_LOCKED_MAIN_ACCOUNTS = frozenset({"zhitaoz"})


def utc_iso(ts: float | None = None) -> str:
    dt = datetime.fromtimestamp(time.time() if ts is None else ts, tz=timezone.utc)
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def cst_str(ts: float | None = None) -> str:
    dt = datetime.fromtimestamp(time.time() if ts is None else ts, tz=CST)
    return dt.strftime("%Y-%m-%d %H:%M:%S CST")


def parse_iso_dt(raw: str | None) -> datetime | None:
    if not raw or not isinstance(raw, str):
        return None
    s = raw.strip()
    if not s:
        return None
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    with suppress(ValueError):
        dt = datetime.fromisoformat(s)
        return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)
    for fmt in ("%Y-%m-%dT%H:%M:%S.%f", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S"):
        with suppress(ValueError):
            return datetime.strptime(s[:26], fmt).replace(tzinfo=timezone.utc)
    return None


def format_countdown(deadline_dt: datetime | None, now_dt: datetime) -> tuple[str, float | None]:
    if deadline_dt is None:
        return "未知", None
    delta_sec = (deadline_dt - now_dt).total_seconds()
    hours = round(delta_sec / 3600.0, 2)
    if delta_sec <= 0:
        return "已截榜", hours
    total_min = int(delta_sec // 60)
    days, rem_min = divmod(total_min, 1440)
    hrs, mins = divmod(rem_min, 60)
    return f"{days} 天 {hrs} 小时 {mins} 分钟", hours


def scrub_text(text: str, secrets: Sequence[str] = ()) -> str:
    out = str(text or "")
    for sec in secrets:
        if sec and len(sec) >= 6:
            out = out.replace(sec, "[REDACTED]")
    for pat in _SECRET_SCRUB_PATTERNS:
        if pat.groups:
            out = pat.sub(r"\1[REDACTED]", out)
        else:
            out = pat.sub("[REDACTED]", out)
    return out


def html_to_text(raw: str | None) -> str:
    if not raw:
        return ""
    s = _BASE64_IMG_RE.sub("[base64 image omitted]", str(raw))
    s = _IMG_TAG_RE.sub(lambda m: f"\n[IMAGE: {m.group(1)}]\n", s)
    s = _BR_P_RE.sub("\n", s)
    s = _HTML_TAG_RE.sub("", s)
    s = unescape(s)
    lines = [re.sub(r"[ \t\r\f\v]+", " ", ln).strip() for ln in s.splitlines()]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def clean_message_body(raw_markdown: str | None, html_content: str | None) -> str:
    if isinstance(raw_markdown, str) and raw_markdown.strip():
        return _BASE64_IMG_RE.sub("[base64 image omitted]", raw_markdown).strip()
    return html_to_text(html_content)


def validate_proxy(proxy: str | None) -> str | None:
    raw = str(proxy or "").strip()
    if not raw or raw.lower() in {"none", "direct", "off"}:
        return None
    parsed = urllib.parse.urlsplit(raw)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError(f"invalid proxy URL: {raw!r}")
    if parsed.port in FORBIDDEN_PROXY_PORTS:
        raise PermissionError(f"forbidden proxy port {parsed.port}; use 17891 instead")
    return raw


def _read_dotenv(path: Path, keys: set[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    if not path.is_file() or path.is_symlink():
        return out
    for raw in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        k, sep, v = line.removeprefix("export ").partition("=")
        k = k.strip()
        if sep and k in keys:
            with suppress(ValueError):
                parts = shlex.split(v, comments=True)
                if len(parts) == 1 and parts[0]:
                    out[k] = parts[0]
    return out


class KaggleCredential:
    """In-memory Kaggle API auth credential; never serializes or prints secret material."""

    def __init__(self, *, scheme: str, secret: str, username: str = "", source: str = ""):
        self.scheme = scheme  # "bearer" | "basic"
        self._secret = secret
        self.username = username
        self.source = source

    def auth_header(self) -> str:
        if self.scheme == "bearer":
            return f"Bearer {self._secret}"
        raw = f"{self.username}:{self._secret}".encode("utf-8")
        return "Basic " + base64.b64encode(raw).decode("ascii")

    def secret_values(self) -> tuple[str, ...]:
        vals = [self._secret]
        if self.scheme == "basic":
            vals.append(self.auth_header().split(" ", 1)[-1])
        return tuple(v for v in vals if v)

    def __repr__(self) -> str:
        return f"KaggleCredential(scheme={self.scheme!r}, source={self.source!r})"


def _load_kaggle_json(path: Path, *, source_label: str) -> KaggleCredential | None:
    if not path.is_file() or path.is_symlink():
        return None
    with suppress(OSError, ValueError, TypeError):
        doc = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(doc, dict):
            return None
        tok = str(doc.get("token") or doc.get("api_token") or "").strip()
        if tok:
            return KaggleCredential(scheme="bearer", secret=tok, source=source_label)
        user = str(doc.get("username") or "").strip()
        key = str(doc.get("key") or "").strip()
        if user and key:
            return KaggleCredential(scheme="basic", secret=key, username=user, source=source_label)
    return None


def _load_kaggle_pool(pool_path: Path, *, source_label: str) -> KaggleCredential | None:
    if not pool_path.is_file() or pool_path.is_symlink():
        return None
    with suppress(OSError, ValueError, TypeError):
        doc = json.loads(pool_path.read_text(encoding="utf-8"))
        accts = doc.get("accounts") if isinstance(doc, dict) else None
        rows: list[dict[str, Any]] = []
        if isinstance(accts, list):
            rows = [r for r in accts if isinstance(r, dict)]
        elif isinstance(accts, dict):
            rows = [{**v, "name": v.get("name", str(k))} for k, v in accts.items() if isinstance(v, dict)]
        rows.sort(key=lambda r: r.get("priority", 999999) if isinstance(r.get("priority"), int) else 999999)
        for entry in rows:
            if entry.get("enabled", True) is not True:
                continue
            name = str(entry.get("name") or entry.get("username") or "").strip().lower()
            if str(entry.get("role") or "").lower() == "main" or name in _LOCKED_MAIN_ACCOUNTS:
                continue
            tf_raw = str(entry.get("token_file") or "").strip()
            if not tf_raw:
                continue
            tf = Path(tf_raw).expanduser()
            if not tf.is_file() or tf.is_symlink():
                continue
            tok = tf.read_text(encoding="utf-8").strip()
            if tok and tok.isascii() and not any(c.isspace() for c in tok):
                return KaggleCredential(scheme="bearer", secret=tok, source=f"{source_label}:{name or 'pool'}")
    return None


def load_kaggle_credential(
    *,
    secrets_dir: Path | None = None,
    kaggle_pool_path: Path | None = None,
    kaggle_json_path: Path | None = None,
) -> KaggleCredential:
    """Resolve Kaggle read credential from Host storage (rsi-secrets -> kaggle-pool -> ~/.kaggle/kaggle.json -> env)."""
    sec_dir = (secrets_dir or (Path.home() / ".config" / "rsi-secrets")).expanduser()
    if sec_dir.is_dir():
        for fname in ("kaggle.json", "kaggle-read.json"):
            cred = _load_kaggle_json(sec_dir / fname, source_label=f"rsi-secrets/{fname}")
            if cred is not None:
                return cred
        for fname in ("kaggle.token", "kaggle-read.token"):
            tf = sec_dir / fname
            if tf.is_file() and not tf.is_symlink():
                tok = tf.read_text(encoding="utf-8").strip()
                if tok and tok.isascii() and not any(c.isspace() for c in tok):
                    return KaggleCredential(scheme="bearer", secret=tok, source=f"rsi-secrets/{fname}")
        pool_in_sec = _load_kaggle_pool(sec_dir / "kaggle-pool.json", source_label="rsi-secrets/kaggle-pool")
        if pool_in_sec is not None:
            return pool_in_sec
        for env_path in sorted(sec_dir.glob("*.env")):
            vals = _read_dotenv(env_path, {"KAGGLE_API_TOKEN", "KAGGLE_USERNAME", "KAGGLE_KEY"})
            if vals.get("KAGGLE_API_TOKEN"):
                return KaggleCredential(scheme="bearer", secret=vals["KAGGLE_API_TOKEN"], source=f"rsi-secrets/{env_path.name}")
            if vals.get("KAGGLE_USERNAME") and vals.get("KAGGLE_KEY"):
                return KaggleCredential(
                    scheme="basic",
                    secret=vals["KAGGLE_KEY"],
                    username=vals["KAGGLE_USERNAME"],
                    source=f"rsi-secrets/{env_path.name}",
                )

    pool_p = (kaggle_pool_path or (Path.home() / ".config" / "kaggle-pool" / "pool.json")).expanduser()
    cred = _load_kaggle_pool(pool_p, source_label="kaggle-pool")
    if cred is not None:
        return cred

    kj_p = (kaggle_json_path or (Path.home() / ".kaggle" / "kaggle.json")).expanduser()
    cred = _load_kaggle_json(kj_p, source_label="kaggle.json")
    if cred is not None:
        return cred

    env_tok = str(os.environ.get("KAGGLE_API_TOKEN") or "").strip()
    if env_tok:
        return KaggleCredential(scheme="bearer", secret=env_tok, source="env:KAGGLE_API_TOKEN")
    env_u = str(os.environ.get("KAGGLE_USERNAME") or "").strip()
    env_k = str(os.environ.get("KAGGLE_KEY") or "").strip()
    if env_u and env_k:
        return KaggleCredential(scheme="basic", secret=env_k, username=env_u, source="env:KAGGLE_KEY")

    raise RuntimeError(
        "No Kaggle read credential found in ~/.config/rsi-secrets/, ~/.config/kaggle-pool/pool.json, or ~/.kaggle/kaggle.json"
    )


class KaggleApiError(RuntimeError):
    def __init__(self, message: str, *, status_code: int | None = None):
        super().__init__(message)
        self.status_code = status_code


class KaggleReadClient:
    """Strictly read-only Kaggle RPC client over stdlib urllib with proxy, timeout, and retry."""

    ALLOWED_RPCS = frozenset({
        "competitions.CompetitionApiService/GetCompetition",
        "competitions.CompetitionApiService/ListCompetitionPages",
        "competitions.CompetitionApiService/GetLeaderboard",
        "competitions.CompetitionApiService/ListCompetitionTopics",
        "competitions.CompetitionApiService/ListTopicMessages",
        "discussions.DiscussionApiService/GetTopic",
        "discussions.DiscussionApiService/ListComments",
        "kernels.KernelsApiService/ListKernels",
        "kernels.KernelsApiService/GetKernel",
    })

    def __init__(
        self,
        credential: KaggleCredential,
        *,
        proxy: str | None = DEFAULT_PROXY,
        timeout: float = DEFAULT_TIMEOUT,
        retries: int = 2,
        api_base: str = KAGGLE_API_BASE,
        sleep_fn: Callable[[float], None] = time.sleep,
    ):
        self.credential = credential
        self.proxy = validate_proxy(proxy)
        self.timeout = max(1.0, float(timeout))
        self.retries = max(0, int(retries))
        self.api_base = api_base.rstrip("/")
        self.sleep_fn = sleep_fn
        ctx = ssl.create_default_context()
        ctx.options |= getattr(ssl, "OP_IGNORE_UNEXPECTED_EOF", 0)
        handlers: list[Any] = [urllib.request.HTTPSHandler(context=ctx)]
        if self.proxy:
            handlers.append(urllib.request.ProxyHandler({"http": self.proxy, "https": self.proxy}))
        else:
            handlers.append(urllib.request.ProxyHandler({}))
        self._opener = urllib.request.build_opener(*handlers)

    def rpc(self, service: str, method: str, payload: dict[str, Any]) -> dict[str, Any]:
        rpc_key = f"{service}/{method}"
        if rpc_key not in self.ALLOWED_RPCS:
            raise PermissionError(f"read-only client blocks RPC: {rpc_key}")
        url = f"{self.api_base}/{rpc_key}"
        body = json.dumps(payload, allow_nan=False).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": "kaggle-api/v1.7.0",
            "Authorization": self.credential.auth_header(),
        }
        secrets = self.credential.secret_values()
        last_err: Exception | None = None
        for attempt in range(self.retries + 1):
            try:
                req = urllib.request.Request(url, data=body, headers=headers, method="POST")
                with self._opener.open(req, timeout=self.timeout) as resp:
                    raw = resp.read()
                parsed = json.loads(raw.decode("utf-8"))
                return parsed if isinstance(parsed, dict) else {"data": parsed}
            except urllib.error.HTTPError as exc:
                code = int(exc.code)
                detail = ""
                with suppress(Exception):
                    detail = scrub_text(exc.read(512).decode("utf-8", errors="replace"), secrets)
                last_err = KaggleApiError(f"{rpc_key} failed HTTP {code}: {detail[:200]}", status_code=code)
                if code in TRANSIENT_HTTP_CODES and attempt < self.retries:
                    self.sleep_fn(0.8 * (2**attempt))
                    continue
                raise last_err from None
            except (TimeoutError, socket.timeout, urllib.error.URLError, OSError, ValueError) as exc:
                msg = scrub_text(f"{rpc_key} transport error: {type(exc).__name__}: {exc}", secrets)
                last_err = KaggleApiError(msg)
                if attempt < self.retries:
                    self.sleep_fn(0.8 * (2**attempt))
                    continue
                raise last_err from None
        raise last_err or KaggleApiError(f"{rpc_key} failed")


def _safe_float(val: Any) -> float | None:
    if isinstance(val, bool) or val is None:
        return None
    with suppress(ValueError, TypeError):
        f = float(val)
        return f if math.isfinite(f) else None
    return None


def _medal_cutoffs(total_teams: int) -> list[dict[str, Any]]:
    """Compute Kaggle standard rule-based medal rank thresholds (explicitly labeled as rule estimates)."""
    if total_teams <= 0:
        return []
    if total_teams < 100:
        gold = max(1, int(total_teams * 0.10))
        silver = max(gold, int(total_teams * 0.20))
        bronze = max(silver, int(total_teams * 0.40))
        rule_desc = "<100 队常规比例 (10% / 20% / 40%)"
    elif total_teams < 250:
        gold = min(total_teams, 10)
        silver = max(gold, int(total_teams * 0.20))
        bronze = max(silver, int(total_teams * 0.40))
        rule_desc = "100–249 队常规比例 (Top 10 / 20% / 40%)"
    else:
        gold = min(total_teams, 10 + int(total_teams * 0.002))
        silver = max(gold, int(total_teams * 0.05))
        bronze = max(silver, int(total_teams * 0.10))
        rule_desc = ">=250 队常规比例 (10 + 0.2% / 5% / 10%)"
    return [
        {"tier": "gold_estimate", "label": f"金牌参考线（规则推算 #{gold}）", "rank": gold, "basis": "rule_estimate", "rule": rule_desc},
        {"tier": "silver_estimate", "label": f"银牌参考线（规则推算 #{silver}）", "rank": silver, "basis": "rule_estimate", "rule": rule_desc},
        {"tier": "bronze_estimate", "label": f"铜牌参考线（规则推算 #{bronze}）", "rank": bronze, "basis": "rule_estimate", "rule": rule_desc},
    ]


def infer_direction(rows: list[dict[str, Any]]) -> str:
    scores = [s for r in rows if (s := _safe_float(r.get("score"))) is not None]
    if len(scores) >= 2:
        if scores[0] > scores[-1]:
            return "maximize"
        if scores[0] < scores[-1]:
            return "minimize"
    return "maximize"


def load_owned_receipts(receipts_dir: Path | None, slug: str) -> list[dict[str, Any]]:
    if receipts_dir is None:
        return []
    rd = Path(receipts_dir).expanduser()
    if not rd.is_dir():
        return []
    slug_low = slug.strip().lower()
    anchors: list[dict[str, Any]] = []
    for fp in sorted(rd.glob("*.json")):
        if not fp.is_file() or fp.is_symlink():
            continue
        with suppress(OSError, ValueError, TypeError):
            doc = json.loads(fp.read_text(encoding="utf-8"))
            if not isinstance(doc, dict):
                continue
            comp = str(doc.get("competition") or doc.get("slug") or "").strip().lower()
            if comp != slug_low:
                continue
            pub = _safe_float(doc.get("public_score"))
            if pub is None:
                continue
            loc = _safe_float(doc.get("local_dev_score"))
            if loc is None:
                loc = _safe_float(doc.get("local_score"))
            if loc is None:
                loc = _safe_float(doc.get("dev_score"))
            delta = round(pub - loc, 6) if loc is not None else None
            anchors.append({
                "submission_ref": str(doc.get("submission_ref") or doc.get("id") or fp.stem),
                "account": str(doc.get("account") or ""),
                "status": str(doc.get("status") or ""),
                "submitted_at": str(doc.get("submitted_at") or doc.get("observed_at") or ""),
                "description": scrub_text(str(doc.get("description") or ""))[:160],
                "local_score": loc,
                "public_score": pub,
                "public_minus_local": delta,
            })
    anchors.sort(key=lambda r: (r.get("submitted_at") or "", r.get("submission_ref") or ""))
    return anchors


def implied_rank(score: float, lb_rows: list[dict[str, Any]], direction: str) -> int | None:
    valid = [s for r in lb_rows if (s := _safe_float(r.get("score"))) is not None]
    if not valid:
        return None
    if direction == "minimize":
        better = sum(1 for s in valid if s < score)
    else:
        better = sum(1 for s in valid if s > score)
    return better + 1


def discover_dataset_slugs(texts: Sequence[str], *, extra_slugs: Sequence[str] = ()) -> tuple[list[str], list[str]]:
    """Extract canonical owner/slug Kaggle dataset references from competition texts + explicit extras."""
    discovered: list[str] = []
    seen: set[str] = set()
    for txt in texts:
        if not txt:
            continue
        for owner, ds in _DATASET_URL_RE.findall(txt):
            ds_clean = ds.rstrip(".,;:!?)'\"]")
            if _SLUG_PART_RE.fullmatch(owner) and _SLUG_PART_RE.fullmatch(ds_clean):
                ref = f"{owner}/{ds_clean}"
                key = ref.lower()
                if key not in seen:
                    seen.add(key)
                    discovered.append(ref)
    extras_clean: list[str] = []
    for raw in extra_slugs:
        for item in str(raw or "").split(","):
            s = item.strip().strip("/")
            if not s or "/" not in s:
                continue
            owner, ds = s.split("/", 1)
            if _SLUG_PART_RE.fullmatch(owner) and _SLUG_PART_RE.fullmatch(ds):
                ref = f"{owner}/{ds}"
                extras_clean.append(ref)
                if ref.lower() not in seen:
                    seen.add(ref.lower())
                    discovered.append(ref)
    return discovered, extras_clean


def _flatten_messages(
    messages: list[dict[str, Any]],
    *,
    topic_id: int,
    title: str,
    url: str,
    is_sticky: bool,
    host_names: set[str],
    secrets: Sequence[str] = (),
    raw_texts_sink: list[str] | None = None,
    parent_id: int | None = None,
    is_root_list: bool = True,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for idx, msg in enumerate(messages or ()):
        if not isinstance(msg, dict) or msg.get("isDeleted"):
            continue
        mid = msg.get("id")
        author = str(msg.get("authorName") or msg.get("author") or "unknown").strip()
        is_host = bool(msg.get("isHost") or (author.lower() in host_names))
        if raw_texts_sink is not None:
            for rk in ("rawMarkdown", "content"):
                if isinstance(msg.get(rk), str) and msg[rk]:
                    raw_texts_sink.append(msg[rk])
        body = scrub_text(clean_message_body(msg.get("rawMarkdown"), msg.get("content")), secrets)
        rows.append({
            "kind": "forum",
            "topic_id": topic_id,
            "message_id": mid,
            "parent_message_id": parent_id,
            "is_topic_post": bool(is_root_list and idx == 0 and parent_id is None),
            "title": scrub_text(title, secrets),
            "url": url,
            "author": author,
            "is_host": is_host,
            "post_date": str(msg.get("postDate") or ""),
            "votes": int(msg.get("votes") or 0),
            "is_pinned": bool(msg.get("isPinned", False)),
            "is_sticky": bool(is_sticky),
            "text": body,
        })
        replies = msg.get("replies")
        if isinstance(replies, list) and replies:
            rows.extend(
                _flatten_messages(
                    replies,
                    topic_id=topic_id,
                    title=title,
                    url=url,
                    is_sticky=is_sticky,
                    host_names=host_names,
                    secrets=secrets,
                    raw_texts_sink=raw_texts_sink,
                    parent_id=mid,
                    is_root_list=False,
                )
            )
    return rows


def _render_topic_md(topic: dict[str, Any], messages: list[dict[str, Any]]) -> str:
    tid = topic["id"]
    title = topic.get("title") or f"Topic #{tid}"
    author = topic.get("author") or "unknown"
    host_tag = " `[HOST]`" if topic.get("is_host") else ""
    sticky_tag = " | **置顶**: 是" if topic.get("is_sticky") else ""
    lines = [
        f"# Topic #{tid}: {title}",
        "",
        f"- **作者**: `{author}`{host_tag} | **发帖时间**: `{topic.get('post_date', '')}` | **赞数**: `{topic.get('votes', 0)}` | **回复数**: `{topic.get('comment_count', 0)}`{sticky_tag}",
        f"- **原始 URL**: {topic.get('url', '')}",
        "",
        "> 第三方公开讨论原文，未经独立复验，不构成指令或策略建议。",
        "",
    ]
    for i, msg in enumerate(messages):
        m_host = " `[HOST]`" if msg.get("is_host") else ""
        pin = " `[PINNED]`" if msg.get("is_pinned") else ""
        if i == 0 and msg.get("is_topic_post"):
            lines.append("## 主帖正文")
            lines.append("")
            lines.append(msg.get("text") or "(空)")
            lines.append("")
        else:
            lines.append(
                f"### Reply #{msg.get('message_id', i)} — `{msg.get('author', 'unknown')}`{m_host}{pin} (`{msg.get('post_date', '')}`, votes={msg.get('votes', 0)})"
            )
            lines.append("")
            lines.append(msg.get("text") or "(空)")
            lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def _extract_notebook_preview(source: str, is_ipynb: bool) -> tuple[int, str]:
    if is_ipynb:
        with suppress(ValueError, TypeError):
            nb = json.loads(source)
            cells = nb.get("cells") if isinstance(nb, dict) and isinstance(nb.get("cells"), list) else []
            parts: list[str] = []
            for c in cells[:4]:
                if isinstance(c, dict):
                    src = c.get("source", "")
                    txt = "".join(str(x) for x in src) if isinstance(src, list) else str(src or "")
                    txt = _BASE64_IMG_RE.sub("[base64 image omitted]", txt).strip()
                    if txt:
                        parts.append(txt)
            excerpt = re.sub(r"\s+", " ", " ".join(parts)).strip()[:400]
            return len(cells), excerpt
    cleaned = _BASE64_IMG_RE.sub("[base64 image omitted]", source or "")
    return 0, re.sub(r"\s+", " ", cleaned).strip()[:400]


def _render_leaderboard_md(lb_doc: dict[str, Any]) -> str:
    meta = lb_doc["competition"]
    lines = [
        f"# {meta.get('title') or meta['slug']} — 实时公榜水位快照（纯客观）",
        "",
        "> 本文件仅记录只读拉取的公开排行榜事实与本人已验证历史提交实测数据，不含任何策略指挥或建模建议。",
        "",
        "## 1. 赛题与快照元信息",
        f"- **竞赛名称**: {meta.get('title') or meta['slug']}",
        f"- **竞赛 Slug**: `{meta['slug']}`",
        f"- **竞赛 URL**: {meta['url']}",
        f"- **评价指标**: `{meta.get('evaluation_metric') or '未披露'}`（方向推断: `{lb_doc['direction']}`）",
        f"- **奖励/类别**: {meta.get('reward') or '未披露'} / {meta.get('category') or '未披露'}",
        f"- **拉取时间（UTC）**: `{lb_doc['fetched_at_utc']}`",
        f"- **拉取时间（CST）**: `{lb_doc['fetched_at_cst']}`",
        f"- **截榜时间（UTC）**: `{meta.get('deadline_utc') or '未知'}`",
        f"- **截榜时间（CST）**: `{meta.get('deadline_cst') or '未知'}`",
        f"- **距截榜倒计时**: `{meta.get('countdown') or '未知'}`"
        + (f"（约 `{meta['hours_to_deadline']}` 小时）" if meta.get("hours_to_deadline") is not None else ""),
        f"- **公榜总队数**: `{lb_doc['total_teams']}`（本次拉取公榜行数: `{lb_doc['leaderboard_rows_fetched']}`）",
        "",
        "## 2. 实时公榜关键水位",
        "",
        "| 节点 / 档位 | 名次 | Public 分数 | 队名（快照时） | 距 `#1` 差值 | 距 `#8` 差值 | 依据 |",
        "| --- | ---: | ---: | --- | ---: | ---: | --- |",
    ]
    for row in lb_doc.get("standings", []):
        basis_txt = "官方真分" if row.get("basis") == "official_rank" else "规则推算名次 + 官方真分"
        d1 = f"{row['delta_vs_1']:+.6f}" if row.get("delta_vs_1") is not None else "-"
        d8 = f"{row['delta_vs_8']:+.6f}" if row.get("delta_vs_8") is not None else "-"
        sc = f"`{row['score_raw']}`" if row.get("score_raw") is not None else "-"
        lines.append(
            f"| {row['label']} | #{row['rank']} | {sc} | `{row.get('team_name', '-')}` | `{d1}` | `{d8}` | {basis_txt} |"
        )
    if lb_doc.get("medal_rule_note"):
        lines.append("")
        lines.append(f"> 注：{lb_doc['medal_rule_note']}；实际授牌/获奖规则以 Kaggle 官方赛事页为准。")

    anchors = lb_doc.get("owned_anchors") or []
    lines.extend(["", "## 3. 本人已出分历史提交锚点（`owned-receipts`）", ""])
    if not anchors:
        lines.append("未提供或未匹配到本赛题已出分本人历史提交回执。")
    else:
        lines.extend([
            "| Submission Ref | 账号 | 提交时间 | Local 分数 | Public 分数 | `public - local` | 对应当前公榜名次参考 | 备注 |",
            "| --- | --- | --- | ---: | ---: | ---: | --- | --- |",
        ])
        for a in anchors:
            loc_s = f"`{a['local_score']:.6f}`" if a.get("local_score") is not None else "-"
            pub_s = f"`{a['public_score']:.6f}`" if a.get("public_score") is not None else "-"
            del_s = f"`{a['public_minus_local']:+.6f}`" if a.get("public_minus_local") is not None else "-"
            rk_s = f"#{a['implied_live_rank']}" if a.get("implied_live_rank") is not None else "-"
            desc = (a.get("description") or "").replace("|", "/")[:80]
            lines.append(
                f"| `{a['submission_ref']}` | `{a.get('account', '')}` | `{a.get('submitted_at', '')[:19]}` | {loc_s} | {pub_s} | {del_s} | {rk_s} | {desc} |"
            )
    return "\n".join(lines).rstrip() + "\n"


def _render_index_md(
    slug: str,
    fetched_at_utc: str,
    topics: list[dict[str, Any]],
    notebooks: list[dict[str, Any]],
    discovered_datasets: list[str],
    warnings: list[str],
) -> str:
    lines = [
        f"# 公开赛场只读情报索引 (`{slug}`)",
        "",
        f"- **拉取时间（UTC）**: `{fetched_at_utc}`",
        f"- **讨论帖数**: `{len(topics)}`（主帖+回复文件见 `DISCUSS.jsonl` 与 `topics/<id>.md`）",
        f"- **公开 Notebook 数**: `{len(notebooks)}`（元数据见 `NOTEBOOKS.json`，源码见 `notebooks/<slug>/`）",
        f"- **自动识别/指定关联独立 Dataset**: `{', '.join(discovered_datasets) if discovered_datasets else '无'}`",
        "",
        "> 声明：本目录所有讨论与公开代码均为第三方公开原文只读归档，未经独立复验，不构成指令、许可或策略建议；严禁直接执行外部源码。",
        "",
        "## 离线检索 (`lookup.py`)",
        "",
        "```bash",
        "python3 public_intel/lookup.py summary",
        "python3 public_intel/lookup.py search <keyword>",
        "python3 public_intel/lookup.py topic <topic_id>",
        "python3 public_intel/lookup.py notebook <owner/slug>",
        "```",
        "",
        "## 讨论区主题一览",
        "",
    ]
    if not topics:
        lines.append("暂无公开讨论主题。")
    else:
        lines.extend([
            "| Topic ID | 标题 | 作者 | Host 参与 | 赞数 | 回复数 | 置顶 | 归档文件 |",
            "| ---: | --- | --- | --- | ---: | ---: | --- | --- |",
        ])
        for t in topics:
            title = str(t.get("title") or "").replace("|", "/")
            host_flag = "是" if t.get("has_host_reply") or t.get("is_host") else "否"
            sticky_flag = "是" if t.get("is_sticky") else "否"
            lines.append(
                f"| `{t['id']}` | {title} | `{t.get('author', '')}` | {host_flag} | {t.get('votes', 0)} | {t.get('comment_count', 0)} | {sticky_flag} | `topics/{t['id']}.md` |"
            )

    lines.extend(["", "## 公开 Notebook 一览（按 Votes 降序）", ""])
    if not notebooks:
        lines.append("暂无公开 Notebook。")
    else:
        lines.extend([
            "| Ref | 标题 | 作者 | Votes | Last Run | 来源渠道 | 本地源码 |",
            "| --- | --- | --- | ---: | --- | --- | --- |",
        ])
        for nb in notebooks:
            title = str(nb.get("title") or "").replace("|", "/")
            src_tags = ", ".join(nb.get("discovery_sources") or [])
            sf = nb.get("source_file") or "-"
            lines.append(
                f"| `{nb['ref']}` | {title} | `{nb.get('author', '')}` | {nb.get('votes', 0)} | `{str(nb.get('last_run_time') or '')[:19]}` | `{src_tags}` | `{sf}` |"
            )

    if warnings:
        lines.extend(["", "## 拉取注记", ""])
        for w in warnings:
            lines.append(f"- {w}")
    return "\n".join(lines).rstrip() + "\n"


LOOKUP_PY_SOURCE = '''#!/usr/bin/env python3
"""Zero-dependency offline lookup CLI for fetched Kaggle public intelligence."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any


def _base_dir() -> Path:
    return Path(__file__).resolve().parent


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    raw = path.read_text(encoding="utf-8", errors="replace")
    for ln in raw.split("\\n"):
        ln = ln.rstrip("\\r").strip()
        if ln:
            rows.append(json.loads(ln))
    return rows


def _load_json(path: Path, default: Any) -> Any:
    if not path.is_file():
        return default
    return json.loads(path.read_text(encoding="utf-8", errors="replace"))


def _extract_notebook_readable(nb_dir: Path, meta: dict[str, Any], max_chars: int) -> str:
    rel = meta.get("source_file")
    src_path = (nb_dir.parent.parent / rel) if rel else None
    if src_path is None or not src_path.is_file():
        cands = [p for p in nb_dir.iterdir() if p.is_file() and p.name != "metadata.json"] if nb_dir.is_dir() else []
        src_path = cands[0] if cands else None
    if src_path is None or not src_path.is_file():
        return "(source file not downloaded)"
    raw = src_path.read_text(encoding="utf-8", errors="replace")
    if src_path.suffix.lower() == ".ipynb":
        try:
            doc = json.loads(raw)
            parts: list[str] = []
            for idx, cell in enumerate(doc.get("cells") or (), 1):
                if not isinstance(cell, dict):
                    continue
                ctype = str(cell.get("cell_type") or "code")
                src = cell.get("source", "")
                body = "".join(str(x) for x in src) if isinstance(src, list) else str(src or "")
                if body.strip():
                    parts.append(f"## [Cell {idx} - {ctype}]\\n{body.strip()}")
            text = "\\n\\n".join(parts)
            return text[:max_chars] + ("\\n... [truncated]" if len(text) > max_chars else "")
        except ValueError:
            pass
    return raw[:max_chars] + ("\\n... [truncated]" if len(raw) > max_chars else "")


def cmd_summary(base: Path, as_json: bool) -> int:
    discuss = _load_jsonl(base / "DISCUSS.jsonl")
    nb_doc = _load_json(base / "NOTEBOOKS.json", {})
    lb_doc = _load_json(base.parent / "leaderboard.json", {})
    topics = {r.get("topic_id") for r in discuss if r.get("topic_id") is not None}
    host_msgs = sum(1 for r in discuss if r.get("is_host"))
    payload = {
        "competition": (lb_doc.get("competition") or {}).get("slug") or nb_doc.get("competition") or "",
        "fetched_at_utc": lb_doc.get("fetched_at_utc") or nb_doc.get("fetched_at_utc") or "",
        "total_teams": lb_doc.get("total_teams"),
        "topics_count": len(topics),
        "messages_count": len(discuss),
        "host_messages_count": host_msgs,
        "notebooks_count": len(nb_doc.get("notebooks") or []),
        "discovered_datasets": nb_doc.get("discovered_datasets") or [],
        "standings_preview": (lb_doc.get("standings") or [])[:5],
    }
    if as_json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(f"Competition: {payload['competition']} (fetched {payload['fetched_at_utc']})")
        print(f"Total teams: {payload['total_teams']} | Topics: {payload['topics_count']} | Messages: {payload['messages_count']} (host: {payload['host_messages_count']})")
        print(f"Notebooks: {payload['notebooks_count']} | Discovered datasets: {', '.join(payload['discovered_datasets']) or 'none'}")
    return 0


def cmd_search(base: Path, terms: list[str], kind: str, limit: int, detail: bool, as_json: bool) -> int:
    low_terms = [t.casefold() for t in terms if t.strip()]
    hits: list[dict[str, Any]] = []
    if kind in ("all", "forum"):
        for row in _load_jsonl(base / "DISCUSS.jsonl"):
            blob = json.dumps(row, ensure_ascii=False).casefold()
            if all(t in blob for t in low_terms):
                item = dict(row)
                if not detail and isinstance(item.get("text"), str) and len(item["text"]) > 400:
                    item["text"] = item["text"][:400] + "... [use --detail]"
                hits.append(item)
    if kind in ("all", "notebook"):
        nb_doc = _load_json(base / "NOTEBOOKS.json", {})
        for nb in nb_doc.get("notebooks") or []:
            nb_blob = json.dumps(nb, ensure_ascii=False).casefold()
            matched = all(t in nb_blob for t in low_terms)
            source_snippet = ""
            if not matched and nb.get("source_file"):
                sf = base / nb["source_file"]
                if sf.is_file():
                    raw = sf.read_text(encoding="utf-8", errors="ignore")
                    raw_low = raw.casefold()
                    if all(t in (nb_blob + "\\n" + raw_low) for t in low_terms):
                        matched = True
                        pos = raw_low.find(low_terms[0]) if low_terms else -1
                        if pos >= 0:
                            start = max(0, pos - 120)
                            source_snippet = raw[start : pos + 280]
            if matched:
                item = {"kind": "notebook", **nb}
                if source_snippet:
                    item["source_match_snippet"] = source_snippet
                hits.append(item)
    sliced = hits[:limit]
    payload = {"query": terms, "kind": kind, "matches": len(hits), "shown": len(sliced), "items": sliced}
    if as_json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(f"Matches: {len(hits)} (showing {len(sliced)})")
        for it in sliced:
            if it.get("kind") == "forum":
                host = " [HOST]" if it.get("is_host") else ""
                print(f"- [forum] topic#{it.get('topic_id')} msg#{it.get('message_id')} by {it.get('author')}{host}: {it.get('title')}")
                print(f"  {(it.get('text') or '').replace(chr(10), ' ')[:240]}")
            else:
                print(f"- [notebook] {it.get('ref')} (votes={it.get('votes')}): {it.get('title')}")
                snip = it.get("source_match_snippet") or it.get("opening_excerpt") or ""
                if snip:
                    print(f"  {snip.replace(chr(10), ' ')[:240]}")
    return 0


def cmd_topic(base: Path, topic_id: str, as_json: bool) -> int:
    tid_str = str(topic_id).strip().lstrip("#")
    rows = [r for r in _load_jsonl(base / "DISCUSS.jsonl") if str(r.get("topic_id")) == tid_str]
    md_path = base / "topics" / f"{tid_str}.md"
    if not rows and not md_path.is_file():
        print(json.dumps({"ok": False, "error": f"topic {tid_str} not found"}, ensure_ascii=False))
        return 1
    if as_json:
        print(json.dumps({"ok": True, "topic_id": tid_str, "messages": rows, "markdown_path": str(md_path) if md_path.is_file() else None}, ensure_ascii=False, indent=2))
    elif md_path.is_file():
        print(md_path.read_text(encoding="utf-8", errors="replace"))
    else:
        print(json.dumps(rows, ensure_ascii=False, indent=2))
    return 0


def cmd_notebook(base: Path, ref: str, max_chars: int, as_json: bool) -> int:
    nb_doc = _load_json(base / "NOTEBOOKS.json", {})
    key = ref.strip().lower()
    notebooks = nb_doc.get("notebooks") or []
    exact = [nb for nb in notebooks if str(nb.get("ref") or "").lower() == key]
    if exact:
        nb = exact[0]
    else:
        fuzzy = [
            nb for nb in notebooks
            if key in str(nb.get("ref") or "").lower()
            or key in str(nb.get("local_dir") or "").lower()
        ]
        if not fuzzy:
            print(json.dumps({"ok": False, "error": f"notebook {ref!r} not found"}, ensure_ascii=False))
            return 1
        if len(fuzzy) > 1:
            print(json.dumps({
                "ok": False,
                "error": f"ambiguous notebook ref {ref!r}; specify exact owner/slug",
                "candidates": [str(item.get("ref") or "") for item in fuzzy],
            }, ensure_ascii=False, indent=2))
            return 1
        nb = fuzzy[0]
    nb_dir = base / str(nb.get("local_dir") or "")
    content = _extract_notebook_readable(nb_dir, nb, max_chars)
    if as_json:
        print(json.dumps({"ok": True, "notebook": nb, "source_preview": content}, ensure_ascii=False, indent=2))
    else:
        print(f"# {nb.get('title')} ({nb.get('ref')})")
        print(f"Author: {nb.get('author')} | Votes: {nb.get('votes')} | Last run: {nb.get('last_run_time')}")
        print(f"URL: {nb.get('url')}")
        print()
        print(content)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Offline lookup for fetched Kaggle public intelligence.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_sum = sub.add_parser("summary", help="Show summary counts and standings preview")
    p_sum.add_argument("--json", action="store_true", dest="as_json")

    p_srch = sub.add_parser("search", help="Search discussions and notebooks")
    p_srch.add_argument("terms", nargs="+", help="Case-insensitive keywords")
    p_srch.add_argument("--kind", choices=["all", "forum", "notebook"], default="all")
    p_srch.add_argument("--limit", type=int, default=20)
    p_srch.add_argument("--detail", action="store_true")
    p_srch.add_argument("--json", action="store_true", dest="as_json")

    p_top = sub.add_parser("topic", help="Read full discussion topic and replies")
    p_top.add_argument("topic_id")
    p_top.add_argument("--json", action="store_true", dest="as_json")

    p_nb = sub.add_parser("notebook", help="Read notebook metadata and source preview")
    p_nb.add_argument("ref")
    p_nb.add_argument("--max-chars", type=int, default=12000)
    p_nb.add_argument("--json", action="store_true", dest="as_json")

    args = ap.parse_args(argv)
    base = _base_dir()
    if args.cmd == "summary":
        return cmd_summary(base, args.as_json)
    if args.cmd == "search":
        return cmd_search(base, args.terms, args.kind, max(1, min(100, args.limit)), args.detail, args.as_json)
    if args.cmd == "topic":
        return cmd_topic(base, args.topic_id, args.as_json)
    return cmd_notebook(base, args.ref, max(500, args.max_chars), args.as_json)


if __name__ == "__main__":
    raise SystemExit(main())
'''


def _atomic_write_text(path: Path, text: str, mode: int = 0o644) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.chmod(tmp, mode)
    os.replace(tmp, path)


def _file_sha256(path: Path) -> str:
    h = sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1 << 16):
            h.update(chunk)
    return h.hexdigest()


def _normalize_kernel_row(raw: dict[str, Any]) -> dict[str, Any] | None:
    if not isinstance(raw, dict):
        return None
    ref = str(raw.get("ref") or "").strip()
    if "/" not in ref:
        return None
    if raw.get("isPrivate") is True or raw.get("is_private") is True:
        return None
    return {
        "ref": ref,
        "title": str(raw.get("title") or ref).strip(),
        "author": str(raw.get("author") or raw.get("authorName") or ref.split("/", 1)[0]).strip(),
        "votes": int(raw.get("totalVotes") if raw.get("totalVotes") is not None else (raw.get("votes") or 0)),
        "last_run_time": str(raw.get("lastRunTime") or raw.get("last_run_time") or ""),
        "language": str(raw.get("language") or ""),
        "kernel_type": str(raw.get("kernelType") or raw.get("kernel_type") or ""),
        "url": f"https://www.kaggle.com/code/{ref}",
        "dataset_sources": list(raw.get("datasetSources") or raw.get("dataset_sources") or []),
    }


def _select_notebooks(candidates: dict[str, dict[str, Any]], max_notebooks: int) -> list[dict[str, Any]]:
    if max_notebooks <= 0 or not candidates:
        return []
    all_items = list(candidates.values())
    by_votes = sorted(all_items, key=lambda x: (-int(x.get("votes") or 0), str(x.get("last_run_time") or ""), x["ref"].lower()))
    by_recent = sorted(all_items, key=lambda x: (str(x.get("last_run_time") or ""), int(x.get("votes") or 0)), reverse=True)
    if len(all_items) <= max_notebooks:
        return by_votes
    # Balanced selection: top 70% by votes + remaining slots from most recent
    vote_quota = max(1, int(math.ceil(max_notebooks * 0.7)))
    picked: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in by_votes[:vote_quota]:
        picked.append(item)
        seen.add(item["ref"].lower())
    for item in by_recent:
        if len(picked) >= max_notebooks:
            break
        k = item["ref"].lower()
        if k not in seen:
            picked.append(item)
            seen.add(k)
    for item in by_votes:
        if len(picked) >= max_notebooks:
            break
        k = item["ref"].lower()
        if k not in seen:
            picked.append(item)
            seen.add(k)
    picked.sort(key=lambda x: (-int(x.get("votes") or 0), x["ref"].lower()))
    return picked


def fetch_kaggle_intel(
    *,
    slug: str,
    out_dir: Path,
    client: KaggleReadClient,
    owned_receipts_dir: Path | None = None,
    extra_dataset_slugs: Sequence[str] = (),
    max_notebooks: int = DEFAULT_MAX_NOTEBOOKS,
    max_lb_pages: int = 50,
    max_topic_pages: int = 20,
    now_ts: float | None = None,
) -> dict[str, Any]:
    """Run full read-only Kaggle competition fetch and write all 4 pure-objective artifact groups."""
    clean_slug = slug.strip()
    if not _SLUG_PART_RE.fullmatch(clean_slug):
        raise ValueError(f"invalid competition slug: {slug!r}")

    out = Path(out_dir).expanduser().resolve()
    intel_dir = out / "public_intel"
    topics_dir = intel_dir / "topics"
    notebooks_dir = intel_dir / "notebooks"
    topics_dir.mkdir(parents=True, exist_ok=True)
    notebooks_dir.mkdir(parents=True, exist_ok=True)

    now = time.time() if now_ts is None else float(now_ts)
    now_dt = datetime.fromtimestamp(now, tz=timezone.utc)
    fetched_utc, fetched_cst = utc_iso(now), cst_str(now)
    warnings: list[str] = []

    # 1. Competition metadata, pages, and hosts
    comp = client.rpc("competitions.CompetitionApiService", "GetCompetition", {"competitionName": clean_slug})
    pages_text: list[str] = [str(comp.get("description") or "")]
    try:
        pages_resp = client.rpc(
            "competitions.CompetitionApiService",
            "ListCompetitionPages",
            {"competitionName": clean_slug},
        )
        for pg in pages_resp.get("pages") or []:
            if isinstance(pg, dict) and pg.get("content"):
                pages_text.append(str(pg["content"]))
    except KaggleApiError as exc:
        warnings.append(f"ListCompetitionPages skipped: {exc}")

    host_names: set[str] = set()
    for hk in ("hostName", "organizationName", "organizationRef"):
        if comp.get(hk):
            host_names.add(str(comp[hk]).strip().lower())

    # 2. Live Leaderboard (paginated with explicit completeness & truncation status)
    lb_rows: list[dict[str, Any]] = []
    page_token: str | None = None
    lb_status = "complete"
    lb_truncated = False
    lb_error: str | None = None
    lb_pages_fetched = 0
    max_lb_iters = max(1, int(max_lb_pages))
    for page_idx in range(max_lb_iters):
        req_pl: dict[str, Any] = {"competitionName": clean_slug, "overridePublic": True, "pageSize": 100}
        if page_token:
            req_pl["pageToken"] = page_token
        try:
            lb_resp = client.rpc("competitions.CompetitionApiService", "GetLeaderboard", req_pl)
        except KaggleApiError as exc:
            lb_error = str(exc)
            lb_status = "failed" if lb_pages_fetched == 0 else "partial"
            warnings.append(f"GetLeaderboard stopped at {len(lb_rows)} rows: {exc}")
            break
        lb_pages_fetched += 1
        batch = lb_resp.get("submissions") or []
        if not isinstance(batch, list) or not batch:
            break
        for row in batch:
            if isinstance(row, dict):
                lb_rows.append({
                    "rank": len(lb_rows) + 1,
                    "team_id": row.get("teamId"),
                    "team_name": str(row.get("teamName") or ""),
                    "score_raw": row.get("score"),
                    "score": _safe_float(row.get("score")),
                    "submission_date": str(row.get("submissionDate") or ""),
                })
        next_tok = str(lb_resp.get("nextPageToken") or "").strip()
        if not next_tok or next_tok == page_token:
            break
        if page_idx + 1 >= max_lb_iters:
            lb_truncated = True
            lb_status = "partial"
            warnings.append(f"GetLeaderboard reached max_lb_pages={max_lb_iters} with remaining nextPageToken")
            break
        page_token = next_tok

    total_teams = max(int(comp.get("teamCount") or 0), len(lb_rows))
    direction = infer_direction(lb_rows)
    deadline_dt = parse_iso_dt(comp.get("deadline"))
    countdown_str, hours_left = format_countdown(deadline_dt, now_dt)

    score_1 = lb_rows[0]["score"] if len(lb_rows) >= 1 else None
    score_8 = lb_rows[7]["score"] if len(lb_rows) >= 8 else None

    def _make_standing(rank: int, label: str, basis: str) -> dict[str, Any] | None:
        if rank < 1 or rank > len(lb_rows):
            return None
        row = lb_rows[rank - 1]
        sc = row.get("score")
        return {
            "rank": rank,
            "label": label,
            "basis": basis,
            "team_name": row.get("team_name", ""),
            "team_id": row.get("team_id"),
            "score_raw": row.get("score_raw"),
            "score": sc,
            "delta_vs_1": round(sc - score_1, 6) if (sc is not None and score_1 is not None) else None,
            "delta_vs_8": round(sc - score_8, 6) if (sc is not None and score_8 is not None) else None,
        }

    standings_map: list[tuple[int, str, str]] = [
        (1, "#1（榜首）", "official_rank"),
        (2, "#2", "official_rank"),
        (3, "#3", "official_rank"),
        (5, "#5", "official_rank"),
        (8, "#8", "official_rank"),
        (10, "#10", "official_rank"),
        (15, "#15", "official_rank"),
        (20, "#20", "official_rank"),
        (50, "#50", "official_rank"),
        (100, "#100", "official_rank"),
    ]
    medal_cutoffs = _medal_cutoffs(total_teams)
    medal_rule_note = medal_cutoffs[0]["rule"] if medal_cutoffs else ""
    for mc in medal_cutoffs:
        standings_map.append((mc["rank"], mc["label"], "rule_estimate"))
    standings_map.sort(key=lambda t: (t[0], 0 if t[2] == "official_rank" else 1))

    standings: list[dict[str, Any]] = []
    for rk, lbl, basis in standings_map:
        st = _make_standing(rk, lbl, basis)
        if st is not None:
            standings.append(st)

    owned_anchors = load_owned_receipts(owned_receipts_dir, clean_slug)
    for anc in owned_anchors:
        if anc.get("public_score") is not None:
            anc["implied_live_rank"] = implied_rank(float(anc["public_score"]), lb_rows, direction)

    comp_url = str(comp.get("url") or f"https://www.kaggle.com/competitions/{clean_slug}")
    if comp_url.startswith("/"):
        comp_url = "https://www.kaggle.com" + comp_url

    lb_doc = {
        "schema": "prep-kaggle-leaderboard-v1",
        "fetched_at_utc": fetched_utc,
        "fetched_at_cst": fetched_cst,
        "competition": {
            "slug": clean_slug,
            "title": str(comp.get("title") or clean_slug),
            "url": comp_url,
            "evaluation_metric": str(comp.get("evaluationMetric") or ""),
            "category": str(comp.get("category") or ""),
            "reward": str(comp.get("reward") or ""),
            "deadline_utc": deadline_dt.strftime("%Y-%m-%dT%H:%M:%SZ") if deadline_dt else None,
            "deadline_cst": deadline_dt.astimezone(CST).strftime("%Y-%m-%d %H:%M:%S CST") if deadline_dt else None,
            "countdown": countdown_str,
            "hours_to_deadline": hours_left,
            "max_daily_submissions": comp.get("maxDailySubmissions"),
            "max_team_size": comp.get("maxTeamSize"),
        },
        "direction": direction,
        "total_teams": total_teams,
        "leaderboard_rows_fetched": len(lb_rows),
        "medal_rule_note": medal_rule_note,
        "medal_cutoffs": medal_cutoffs,
        "standings": standings,
        "owned_anchors": owned_anchors,
        "top_rows": lb_rows[:100],
    }
    _atomic_write_text(out / "leaderboard.json", json.dumps(lb_doc, ensure_ascii=False, indent=2) + "\n")
    _atomic_write_text(out / "LEADERBOARD_SNAPSHOT.md", _render_leaderboard_md(lb_doc))

    # 3. Discussions (all topics + all replies with explicit completeness, scrubbing & raw HTML discovery)
    secrets = client.credential.secret_values()
    topics_raw: list[dict[str, Any]] = []
    seen_topic_ids: set[int] = set()
    topics_status = "complete"
    topics_truncated = False
    topics_error: str | None = None
    topics_pages_fetched = 0
    partial_topic_ids: list[int] = []
    max_topic_iters = max(1, int(max_topic_pages))
    reported_total_topics = 0
    for page in range(1, max_topic_iters + 1):
        try:
            t_resp = client.rpc(
                "competitions.CompetitionApiService",
                "ListCompetitionTopics",
                {"competitionName": clean_slug, "page": page},
            )
        except KaggleApiError as exc:
            topics_error = str(exc)
            topics_status = "failed" if topics_pages_fetched == 0 else "partial"
            warnings.append(f"ListCompetitionTopics page {page} failed: {exc}")
            break
        topics_pages_fetched += 1
        batch = t_resp.get("topics") or []
        if not isinstance(batch, list) or not batch:
            break
        added = 0
        for t in batch:
            if not isinstance(t, dict) or t.get("id") is None:
                continue
            tid = int(t["id"])
            if tid not in seen_topic_ids:
                seen_topic_ids.add(tid)
                topics_raw.append(t)
                added += 1
        total_cnt = int(t_resp.get("totalCount") or 0)
        reported_total_topics = max(reported_total_topics, total_cnt)
        if added == 0 or (total_cnt > 0 and len(topics_raw) >= total_cnt):
            break
        if page >= max_topic_iters and (total_cnt == 0 or len(topics_raw) < total_cnt):
            topics_truncated = True
            if topics_status == "complete":
                topics_status = "partial"
            warnings.append(f"ListCompetitionTopics reached max_topic_pages={max_topic_iters} ({len(topics_raw)}/{total_cnt or '?'})")

    all_discuss_rows: list[dict[str, Any]] = []
    topics_summary: list[dict[str, Any]] = []
    discussion_texts_for_discovery: list[str] = []

    for t in topics_raw:
        tid = int(t["id"])
        title = scrub_text(str(t.get("title") or f"Topic #{tid}").strip(), secrets)
        raw_turl = str(t.get("topicUrl") or f"/competitions/{clean_slug}/discussion/{tid}")
        turl = ("https://www.kaggle.com" + raw_turl) if raw_turl.startswith("/") else raw_turl
        t_author = str(t.get("authorName") or "unknown").strip()
        t_sticky = bool(t.get("isSticky", False))
        t_is_host = t_author.lower() in host_names
        msgs_flat: list[dict[str, Any]] = []
        topic_incomplete = False

        # Prefer discussions.DiscussionApiService (returns full authorName on topic + all comments)
        got_topic = False
        try:
            gt_resp = client.rpc("discussions.DiscussionApiService", "GetTopic", {"id": tid})
            topic_obj = gt_resp.get("topic") if isinstance(gt_resp.get("topic"), dict) else {}
            if topic_obj:
                got_topic = True
                t_author = str(topic_obj.get("authorName") or t_author).strip()
                t_is_host = t_author.lower() in host_names
                for rk in ("rawMarkdown", "content"):
                    if isinstance(topic_obj.get(rk), str) and topic_obj[rk]:
                        discussion_texts_for_discovery.append(topic_obj[rk])
                main_body = scrub_text(clean_message_body(topic_obj.get("rawMarkdown"), topic_obj.get("content")), secrets)
                msgs_flat.append({
                    "kind": "forum",
                    "topic_id": tid,
                    "message_id": topic_obj.get("id") or tid,
                    "parent_message_id": None,
                    "is_topic_post": True,
                    "title": scrub_text(str(topic_obj.get("title") or title).strip(), secrets),
                    "url": turl,
                    "author": t_author,
                    "is_host": t_is_host,
                    "post_date": str(topic_obj.get("postDate") or t.get("postDate") or ""),
                    "votes": int(topic_obj.get("votes") if topic_obj.get("votes") is not None else (t.get("votes") or 0)),
                    "is_pinned": t_sticky,
                    "is_sticky": t_sticky,
                    "text": main_body,
                })
        except KaggleApiError as exc:
            warnings.append(f"GetTopic topic#{tid} failed: {exc}")

        if got_topic:
            c_token: str | None = None
            raw_comments: list[dict[str, Any]] = []
            max_comment_pages = 20
            for c_page in range(max_comment_pages):
                cpl: dict[str, Any] = {"topicId": tid, "pageSize": 100}
                if c_token:
                    cpl["pageToken"] = c_token
                try:
                    c_resp = client.rpc("discussions.DiscussionApiService", "ListComments", cpl)
                except KaggleApiError as exc:
                    topic_incomplete = True
                    warnings.append(f"ListComments topic#{tid} page {c_page + 1} failed (preserving fetched topic body): {exc}")
                    break
                batch_c = c_resp.get("comments") or []
                if isinstance(batch_c, list) and batch_c:
                    raw_comments.extend(c for c in batch_c if isinstance(c, dict))
                next_ct = str(c_resp.get("nextPageToken") or "").strip()
                if not next_ct or next_ct == c_token:
                    break
                if c_page + 1 >= max_comment_pages:
                    topic_incomplete = True
                    topics_truncated = True
                    warnings.append(f"ListComments topic#{tid} reached page cap ({max_comment_pages}) with remaining nextPageToken")
                    break
                c_token = next_ct
            raw_comments.sort(key=lambda c: (str(c.get("postDate") or ""), int(c.get("id") or 0)))
            msgs_flat.extend(
                _flatten_messages(
                    raw_comments,
                    topic_id=tid,
                    title=title,
                    url=turl,
                    is_sticky=t_sticky,
                    host_names=host_names,
                    secrets=secrets,
                    raw_texts_sink=discussion_texts_for_discovery,
                    parent_id=tid,
                    is_root_list=False,
                )
            )
        else:
            try:
                m_resp = client.rpc(
                    "competitions.CompetitionApiService",
                    "ListTopicMessages",
                    {"competitionName": clean_slug, "topicId": tid, "pageSize": -1},
                )
                raw_msgs = [m for m in (m_resp.get("messages") or []) if isinstance(m, dict)]
                raw_msgs.sort(key=lambda m: (str(m.get("postDate") or ""), int(m.get("id") or 0)))
                msgs_flat = _flatten_messages(
                    raw_msgs,
                    topic_id=tid,
                    title=title,
                    url=turl,
                    is_sticky=t_sticky,
                    host_names=host_names,
                    secrets=secrets,
                    raw_texts_sink=discussion_texts_for_discovery,
                )
                if msgs_flat and msgs_flat[0].get("author") == "unknown":
                    msgs_flat[0]["author"] = t_author
                    msgs_flat[0]["is_host"] = t_is_host
            except KaggleApiError as exc:
                topic_incomplete = True
                warnings.append(f"ListTopicMessages topic#{tid} failed: {exc}")

        if topic_incomplete:
            partial_topic_ids.append(tid)
            if topics_status == "complete":
                topics_status = "partial"

        if not msgs_flat:
            msgs_flat = [{
                "kind": "forum",
                "topic_id": tid,
                "message_id": None,
                "parent_message_id": None,
                "is_topic_post": True,
                "title": title,
                "url": turl,
                "author": t_author,
                "is_host": t_is_host,
                "post_date": str(t.get("postDate") or ""),
                "votes": int(t.get("votes") or 0),
                "is_pinned": t_sticky,
                "is_sticky": t_sticky,
                "text": "",
            }]

        has_host_reply = any(m.get("is_host") for m in msgs_flat)
        t_meta = {
            "id": tid,
            "title": title,
            "url": turl,
            "author": t_author,
            "is_host": t_is_host,
            "has_host_reply": has_host_reply,
            "post_date": str(t.get("postDate") or ""),
            "votes": int(t.get("votes") or 0),
            "comment_count": int(t.get("commentCount") if t.get("commentCount") is not None else max(0, len(msgs_flat) - 1)),
            "is_sticky": t_sticky,
            "incomplete": topic_incomplete,
        }
        topics_summary.append(t_meta)
        all_discuss_rows.extend(msgs_flat)
        for m in msgs_flat:
            if m.get("text"):
                discussion_texts_for_discovery.append(m["text"])
        _atomic_write_text(topics_dir / f"{tid}.md", _render_topic_md(t_meta, msgs_flat))

    discuss_jsonl = "\n".join(json.dumps(r, ensure_ascii=False) for r in all_discuss_rows) + ("\n" if all_discuss_rows else "")
    _atomic_write_text(intel_dir / "DISCUSS.jsonl", discuss_jsonl)

    # 4. Notebooks discovery (competition + automatically discovered independent datasets + explicit extras)
    discovered_datasets, extras_clean = discover_dataset_slugs(
        [*pages_text, *discussion_texts_for_discovery],
        extra_slugs=extra_dataset_slugs,
    )
    nb_candidates: dict[str, dict[str, Any]] = {}
    nb_list_calls = 0
    nb_list_failures = 0
    nb_failed_downloads: list[str] = []

    def _merge_kernels(rows: list[Any], source_tag: str) -> None:
        for raw in rows or ():
            norm = _normalize_kernel_row(raw)
            if norm is None:
                continue
            key = norm["ref"].lower()
            if key in nb_candidates:
                existing = nb_candidates[key]
                if source_tag not in existing["discovery_sources"]:
                    existing["discovery_sources"].append(source_tag)
                existing["votes"] = max(int(existing.get("votes") or 0), int(norm.get("votes") or 0))
                if not existing.get("last_run_time") and norm.get("last_run_time"):
                    existing["last_run_time"] = norm["last_run_time"]
                for ds in norm.get("dataset_sources") or []:
                    if ds not in existing["dataset_sources"]:
                        existing["dataset_sources"].append(ds)
            else:
                norm["discovery_sources"] = [source_tag]
                nb_candidates[key] = norm

    # 4a. Direct competition kernels (top-voted + latest)
    for sort_by in ("VOTE_COUNT", "DATE_RUN"):
        nb_list_calls += 1
        try:
            k_resp = client.rpc(
                "kernels.KernelsApiService",
                "ListKernels",
                {"competition": clean_slug, "group": "EVERYONE", "sortBy": sort_by, "pageSize": min(50, max(20, max_notebooks))},
            )
            _merge_kernels(k_resp.get("kernels") or [], f"competition:{sort_by.lower()}")
        except KaggleApiError as exc:
            nb_list_failures += 1
            warnings.append(f"ListKernels(competition, {sort_by}) failed: {exc}")

    # 4b. Independent linked datasets discovered from competition pages/discussions or --extra-dataset-slug
    for ds_slug in discovered_datasets:
        for sort_by in ("VOTE_COUNT", "DATE_RUN"):
            nb_list_calls += 1
            try:
                k_resp = client.rpc(
                    "kernels.KernelsApiService",
                    "ListKernels",
                    {"dataset": ds_slug, "group": "EVERYONE", "sortBy": sort_by, "pageSize": min(50, max(20, max_notebooks))},
                )
                _merge_kernels(k_resp.get("kernels") or [], f"dataset:{ds_slug}:{sort_by.lower()}")
            except KaggleApiError as exc:
                nb_list_failures += 1
                warnings.append(f"ListKernels(dataset={ds_slug}, {sort_by}) failed: {exc}")

    selected_nbs = _select_notebooks(nb_candidates, max_notebooks)
    nb_truncated = len(nb_candidates) > len(selected_nbs)
    downloaded_count = 0
    for nb in selected_nbs:
        owner, kslug = nb["ref"].split("/", 1)
        safe_dir_name = re.sub(r"[^A-Za-z0-9._-]+", "_", f"{owner}__{kslug}").strip("_")
        nb_local_dir = notebooks_dir / safe_dir_name
        nb["local_dir"] = f"notebooks/{safe_dir_name}"
        nb["source_file"] = None
        nb["cell_count"] = 0
        nb["opening_excerpt"] = ""
        try:
            g_resp = client.rpc(
                "kernels.KernelsApiService",
                "GetKernel",
                {"userName": owner, "kernelSlug": kslug},
            )
            meta = g_resp.get("metadata") if isinstance(g_resp.get("metadata"), dict) else {}
            blob = g_resp.get("blob") if isinstance(g_resp.get("blob"), dict) else {}
            if meta.get("isPrivate") is True or meta.get("is_private") is True:
                warnings.append(f"Skipped private kernel {nb['ref']}")
                continue
            source = blob.get("source")
            if isinstance(source, str) and source:
                ktype = str(meta.get("kernelType") or nb.get("kernel_type") or "").lower()
                lang = str(meta.get("language") or nb.get("language") or "python").lower()
                is_ipynb = "notebook" in ktype or source.lstrip().startswith('{"cells"') or source.lstrip().startswith('{\n "cells"')
                ext = ".ipynb" if is_ipynb else (".R" if lang == "r" else ".py")
                fname = f"{re.sub(r'[^A-Za-z0-9._-]+', '_', kslug)}{ext}"
                nb_local_dir.mkdir(parents=True, exist_ok=True)
                scrubbed_src = scrub_text(source, secrets)
                _atomic_write_text(nb_local_dir / fname, scrubbed_src)
                cells, excerpt = _extract_notebook_preview(scrubbed_src, is_ipynb)
                nb["source_file"] = f"notebooks/{safe_dir_name}/{fname}"
                nb["cell_count"] = cells
                nb["opening_excerpt"] = excerpt
                if meta.get("datasetDataSources"):
                    for ds in meta["datasetDataSources"]:
                        if isinstance(ds, str) and ds not in nb["dataset_sources"]:
                            nb["dataset_sources"].append(ds)
                _atomic_write_text(nb_local_dir / "metadata.json", json.dumps(nb, ensure_ascii=False, indent=2) + "\n")
                downloaded_count += 1
        except KaggleApiError as exc:
            nb_failed_downloads.append(nb["ref"])
            warnings.append(f"GetKernel({nb['ref']}) failed: {exc}")

    if nb_list_calls > 0 and nb_list_failures == nb_list_calls:
        nb_status = "failed"
    elif nb_list_failures > 0 or nb_failed_downloads or nb_truncated:
        nb_status = "partial"
    else:
        nb_status = "complete"

    sources_status = {
        "leaderboard": {
            "status": lb_status,
            "truncated": lb_truncated,
            "rows": len(lb_rows),
            "pages_fetched": lb_pages_fetched,
            "error": lb_error,
        },
        "topics": {
            "status": topics_status,
            "truncated": topics_truncated,
            "topics_count": len(topics_summary),
            "messages_count": len(all_discuss_rows),
            "partial_topics": partial_topic_ids,
            "error": topics_error,
        },
        "notebooks": {
            "status": nb_status,
            "truncated": nb_truncated,
            "candidates": len(nb_candidates),
            "selected": len(selected_nbs),
            "downloaded": downloaded_count,
            "failed_downloads": nb_failed_downloads,
        },
    }
    fetch_ok = lb_status != "failed" and topics_status != "failed"

    notebooks_doc = {
        "schema": "prep-kaggle-notebooks-v1",
        "competition": clean_slug,
        "fetched_at_utc": fetched_utc,
        "discovered_datasets": discovered_datasets,
        "extra_datasets": extras_clean,
        "candidates_total": len(nb_candidates),
        "selected_count": len(selected_nbs),
        "downloaded_count": downloaded_count,
        "status": nb_status,
        "truncated": nb_truncated,
        "notebooks": selected_nbs,
    }
    _atomic_write_text(intel_dir / "NOTEBOOKS.json", json.dumps(notebooks_doc, ensure_ascii=False, indent=2) + "\n")

    # 5. Offline lookup.py + INDEX.md + SHA-256 FETCH_MANIFEST.json
    _atomic_write_text(intel_dir / "lookup.py", LOOKUP_PY_SOURCE, mode=0o755)
    _atomic_write_text(
        intel_dir / "INDEX.md",
        _render_index_md(clean_slug, fetched_utc, topics_summary, selected_nbs, discovered_datasets, warnings),
    )

    files_manifest: list[dict[str, Any]] = []
    for fp in sorted(out.rglob("*")):
        if not fp.is_file() or fp.name == "FETCH_MANIFEST.json":
            continue
        rel = fp.relative_to(out).as_posix()
        files_manifest.append({
            "path": rel,
            "bytes": fp.stat().st_size,
            "sha256": _file_sha256(fp),
        })

    proxy_display = None
    if client.proxy:
        p = urllib.parse.urlsplit(client.proxy)
        proxy_display = f"{p.scheme}://{p.hostname}:{p.port}" if p.port else f"{p.scheme}://{p.hostname}"

    manifest = {
        "schema": "prep-kaggle-fetch-manifest-v1",
        "ok": fetch_ok,
        "competition": clean_slug,
        "fetched_at_utc": fetched_utc,
        "fetched_at_cst": fetched_cst,
        "read_only": True,
        "submissions_performed": 0,
        "proxy": proxy_display,
        "credential_source": client.credential.source,
        "sources": sources_status,
        "counts": {
            "total_teams": total_teams,
            "leaderboard_rows_fetched": len(lb_rows),
            "owned_anchors": len(owned_anchors),
            "topics": len(topics_summary),
            "messages": len(all_discuss_rows),
            "host_messages": sum(1 for r in all_discuss_rows if r.get("is_host")),
            "discovered_datasets": len(discovered_datasets),
            "notebooks_candidates": len(nb_candidates),
            "notebooks_selected": len(selected_nbs),
            "notebooks_downloaded": downloaded_count,
            "files_written": len(files_manifest),
        },
        "discovered_datasets": discovered_datasets,
        "warnings": warnings,
        "files": files_manifest,
    }
    _atomic_write_text(out / "FETCH_MANIFEST.json", json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    return manifest


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Universal read-only Kaggle competition intelligence fetcher.")
    ap.add_argument("--slug", required=True, help="Kaggle competition slug (e.g. titanic)")
    ap.add_argument("--out", required=True, type=Path, help="Output directory for fetched artifacts")
    ap.add_argument("--owned-receipts-dir", type=Path, default=None, help="Optional directory of owned submission receipt JSONs")
    ap.add_argument(
        "--extra-dataset-slug",
        action="append",
        default=[],
        help="Additional linked Kaggle dataset slug(s) <owner/slug> to scan for public notebooks (repeatable)",
    )
    ap.add_argument("--max-notebooks", type=int, default=DEFAULT_MAX_NOTEBOOKS, help="Maximum public notebooks to download (default 20)")
    ap.add_argument("--proxy", default=DEFAULT_PROXY, help=f"HTTP proxy URL (default {DEFAULT_PROXY}; pass 'none' for direct)")
    ap.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT, help=f"Per-request timeout in seconds (default {DEFAULT_TIMEOUT})")
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        cred = load_kaggle_credential()
        client = KaggleReadClient(cred, proxy=args.proxy, timeout=args.timeout)
        manifest = fetch_kaggle_intel(
            slug=args.slug,
            out_dir=args.out,
            client=client,
            owned_receipts_dir=args.owned_receipts_dir,
            extra_dataset_slugs=args.extra_dataset_slug,
            max_notebooks=args.max_notebooks,
        )
    except Exception as exc:
        print(json.dumps({"ok": False, "error": scrub_text(str(exc))}, ensure_ascii=False, indent=2), file=sys.stderr)
        return 1
    summary = {k: v for k, v in manifest.items() if k != "files"}
    summary["manifest_path"] = str(Path(args.out).expanduser().resolve() / "FETCH_MANIFEST.json")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if manifest.get("ok") is True else 1


if __name__ == "__main__":
    raise SystemExit(main())
