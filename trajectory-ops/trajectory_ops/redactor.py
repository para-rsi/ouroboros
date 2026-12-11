"""Module 3: G2 four-stage hard redaction pipeline + truly independent dual scanners (post-Codex hardened).

Fixes implemented:
- Must-Fix #5: Fixed email regex character-class range bug (mailto:a@b.com, a@b.com(, \\a@b.com, a@b.com.
  100% caught; Python decorators handled cleanly via unescaped string boundaries); scan keys & structured
  credential objects ({username, key}, token/secret fields); unpadded base64 decode & rescan; Scanner B
  is completely independent (zero shared regexes/validators with Step 2 or Scanner A).
- Must-Fix #6: Quarantine events emit ONLY fixed enum category, fixed static carrier label, and pure numeric
  path indices (record[i].entry[j]) — ZERO raw keys, ZERO raw unknown block types, ZERO secret plaintext.
- Must-Fix #7: Dynamic redacted dict keys include deterministic per-lane salted suffixes + universal collision
  guard (zero silent overwrites incl. derived parsed_recent_events); mandatory ChainRedactionContext with
  explicit lane/salt/chain_root and strict cross-lane mapper verification; parent_session_id mapped in Step 0.
"""

from __future__ import annotations

import base64
from dataclasses import asdict, dataclass
import hashlib
import hmac
import json
import math
import os
from pathlib import Path
import re
from typing import Any
from urllib.parse import unquote

from .common import VALID_LANES, strict_json_loads, validate_lane

# ---------------------------------------------------------------------------
# Step 0: Chain-Level Deterministic Anonymous ID Mapper & Mandatory Context
# ---------------------------------------------------------------------------


class ChainIdMapper:
    """Deterministic per-chain, per-lane salted ID mapper preserving parent-child graph integrity."""

    def __init__(self, *, lane: str, lane_salt: str, chain_root: str) -> None:
        if lane not in VALID_LANES:
            raise ValueError(f"Unsupported lane: {lane!r}")
        if not isinstance(lane_salt, str) or len(lane_salt) < 8:
            raise ValueError("lane_salt must be a non-empty per-lane salt (>= 8 chars)")
        if not isinstance(chain_root, str) or not chain_root.strip():
            raise ValueError("chain_root must be a non-empty chain identifier")
        self.lane = lane
        self.chain_root = chain_root
        self._key = f"{lane}:{lane_salt}:{chain_root}".encode("utf-8")
        self._cache: dict[tuple[str, str], str] = {}

    def map_id(self, namespace: str, raw_value: str) -> str:
        cache_key = (namespace, raw_value)
        if cache_key in self._cache:
            return self._cache[cache_key]
        digest = hmac.new(self._key, f"{namespace}:{raw_value}".encode("utf-8"), hashlib.sha256).hexdigest()
        prefix_map = {
            "job": ("job", 12),
            "tool_call": ("tc", 12),
            "session": ("sess", 12),
            "run": ("run", 12),
            "account": ("acct", 10),
            "user": ("user", 10),
            "ip": ("ip", 10),
            "key": ("k", 8),
        }
        prefix, length = prefix_map.get(namespace, (namespace[:6], 10))
        mapped = f"{prefix}_{digest[:length]}"
        self._cache[cache_key] = mapped
        return mapped

    def short_tag(self, namespace: str, raw_value: str) -> str:
        return hmac.new(self._key, f"{namespace}:{raw_value}".encode("utf-8"), hashlib.sha256).hexdigest()[:8]


@dataclass(frozen=True)
class ChainRedactionContext:
    """Mandatory per-chain redaction context enforcing explicit lane, salt, chain_root, and deny list."""

    lane: str
    lane_salt: str
    chain_root: str
    deny_list_path: Path | None = None
    deny_list: "LaneDenyList | None" = None

    def __post_init__(self) -> None:
        if self.lane not in VALID_LANES:
            raise ValueError(f"Unsupported lane: {self.lane!r}")
        if not isinstance(self.lane_salt, str) or len(self.lane_salt) < 8:
            raise ValueError("lane_salt must be explicitly provided (>= 8 chars, no global default)")
        if not isinstance(self.chain_root, str) or not self.chain_root.strip():
            raise ValueError("chain_root must be explicitly provided")

    def build_mapper(self) -> ChainIdMapper:
        return ChainIdMapper(lane=self.lane, lane_salt=self.lane_salt, chain_root=self.chain_root)

    def resolve_deny_list(self) -> "LaneDenyList":
        if self.deny_list is not None:
            if self.deny_list.lane is not None and self.deny_list.lane != self.lane:
                raise ValueError(
                    f"Cross-lane LaneDenyList blocked: deny_list.lane={self.deny_list.lane!r} != context.lane={self.lane!r}"
                )
            return self.deny_list
        return LaneDenyList.from_file(self.deny_list_path, expected_lane=self.lane)


# ---------------------------------------------------------------------------
# Per-Lane Private Deny List (external injection only; zero hardcoded real titles)
# ---------------------------------------------------------------------------


class LaneDenyList:
    """External per-lane deny list for competition names, aliases, and private exam assets."""

    def __init__(
        self,
        terms: list[str] | None = None,
        regexes: list[str] | None = None,
        *,
        lane: str | None = None,
    ) -> None:
        if lane is not None:
            validate_lane(lane)
        self.lane = lane
        self.terms = [t.strip() for t in (terms or []) if t and t.strip()]
        self._term_patterns = [
            re.compile(re.escape(t), re.IGNORECASE) for t in sorted(self.terms, key=len, reverse=True)
        ]
        self._extra_regexes = [re.compile(r, re.IGNORECASE) for r in (regexes or []) if r]

    def with_regexes(self, *regexes: str) -> "LaneDenyList":
        return LaneDenyList(self.terms, [*(pat.pattern for pat in self._extra_regexes), *regexes], lane=self.lane)

    @classmethod
    def from_file(cls, path: Path | None, *, expected_lane: str | None = None) -> "LaneDenyList":
        if path is None:
            return cls(lane=expected_lane)
        p = Path(path)
        if not p.is_file() or p.is_symlink():
            raise FileNotFoundError(f"Per-lane deny list not found or symlink: {p}")
        raw = p.read_text(encoding="utf-8")
        if p.suffix.lower() == ".json":
            doc = strict_json_loads(raw)
            if isinstance(doc, dict):
                file_lane = doc.get("lane")
                if file_lane is not None:
                    file_lane = str(file_lane)
                    validate_lane(file_lane)
                    if expected_lane is not None and file_lane != expected_lane:
                        raise ValueError(
                            f"Cross-lane deny list rejected: file lane={file_lane!r} != expected_lane={expected_lane!r}"
                        )
                elif doc.get("schema") == "rule0-lane-config-v1":
                    raise ValueError(f"Rule 0 lane config missing required lane field: {p}")
                merged_terms = [
                    *list(doc.get("terms") or []),
                    *list(doc.get("aliases") or []),
                    *list(doc.get("dataset_fingerprints") or []),
                ]
                return cls(
                    terms=[str(x) for x in merged_terms],
                    regexes=[str(x) for x in (doc.get("regexes") or [])],
                    lane=file_lane or expected_lane,
                )
            if isinstance(doc, list):
                return cls(terms=[str(x) for x in doc], lane=expected_lane)
            raise ValueError(f"Invalid JSON deny list format in {p}")
        terms = [ln.strip() for ln in raw.splitlines() if ln.strip() and not ln.strip().startswith("#")]
        return cls(terms=terms, lane=expected_lane)

    def redact(self, text: str) -> tuple[str, int]:
        hits = 0
        out = text
        for pat in self._term_patterns:
            out, n = pat.subn("[REDACTED_LANE_TERM]", out)
            hits += n
        for pat in self._extra_regexes:
            out, n = pat.subn("[REDACTED_LANE_TERM]", out)
            hits += n
        # Also catch URL-encoded deny-list terms (aligned with Scanner B url_decoded_stream)
        if "%" in out and self.find_hit(unquote(out)):
            def _redact_pct_token(m: re.Match[str]) -> str:
                nonlocal hits
                tok = m.group(0)
                dec = unquote(tok)
                if self.find_hit(dec):
                    red_dec, n_sub = self._redact_raw_only(dec)
                    if n_sub:
                        hits += n_sub
                        return red_dec
                return tok

            out = re.sub(r"[^\s\"'`,;\]})>]*%[0-9A-Fa-f]{2}[^\s\"'`,;\]})>]*", _redact_pct_token, out)
            if self.find_hit(unquote(out)):
                out, n_fb = self._redact_raw_only(unquote(out))
                hits += n_fb
        return out, hits

    def _redact_raw_only(self, text: str) -> tuple[str, int]:
        hits = 0
        out = text
        for pat in self._term_patterns:
            out, n = pat.subn("[REDACTED_LANE_TERM]", out)
            hits += n
        for pat in self._extra_regexes:
            out, n = pat.subn("[REDACTED_LANE_TERM]", out)
            hits += n
        return out, hits

    def find_hit(self, text: str) -> bool:
        for pat in self._term_patterns:
            if pat.search(text):
                return True
        for pat in self._extra_regexes:
            if pat.search(text):
                return True
        return False


# ---------------------------------------------------------------------------
# Bittensor SS58 Checksum Validator (pure Python Blake2b-512)
# ---------------------------------------------------------------------------

_BASE58_ALPHABET = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"
_BASE58_MAP = {ch: idx for idx, ch in enumerate(_BASE58_ALPHABET)}
_SS58_CANDIDATE_RE = re.compile(r"(?<![1-9A-HJ-NP-Za-km-z])[1-9A-HJ-NP-Za-km-z]{46,50}(?![1-9A-HJ-NP-Za-km-z])")


def _base58_decode(value: str) -> bytes | None:
    num = 0
    for ch in value:
        idx = _BASE58_MAP.get(ch)
        if idx is None:
            return None
        num = num * 58 + idx
    raw = num.to_bytes((num.bit_length() + 7) // 8, "big") if num > 0 else b""
    leading_zeros = 0
    for ch in value:
        if ch == "1":
            leading_zeros += 1
        else:
            break
    return b"\x00" * leading_zeros + raw


def is_valid_ss58_address(candidate: str) -> bool:
    """Validate 32-byte Substrate/Bittensor SS58 address with Blake2b-512 checksum (`SS58PRE`)."""
    raw = _base58_decode(candidate)
    if raw is None:
        return False
    if len(raw) == 35:
        if raw[0] >= 64:
            return False
        body, csum = raw[:33], raw[33:]
    elif len(raw) == 36:
        if not (64 <= raw[0] < 128):
            return False
        body, csum = raw[:34], raw[34:]
    else:
        return False
    digest = hashlib.blake2b(b"SS58PRE" + body, digest_size=64).digest()
    return digest[:2] == csum


def make_synthetic_ss58(pubkey_32: bytes, prefix: int = 42) -> str:
    """Helper to generate valid synthetic SS58 addresses for G2 canary testing."""
    if len(pubkey_32) != 32:
        raise ValueError("pubkey_32 must be 32 bytes")
    if not (0 <= prefix < 64):
        raise ValueError("prefix must be in 0..63 for 1-byte SS58")
    body = bytes([prefix]) + pubkey_32
    csum = hashlib.blake2b(b"SS58PRE" + body, digest_size=64).digest()[:2]
    payload = body + csum
    num = int.from_bytes(payload, "big")
    chars: list[str] = []
    while num > 0:
        num, rem = divmod(num, 58)
        chars.append(_BASE58_ALPHABET[rem])
    for b in payload:
        if b == 0:
            chars.append("1")
        else:
            break
    return "".join(reversed(chars))


# ---------------------------------------------------------------------------
# Step 1 Constants: Opaque / Metadata Drop Lists & Whitelists
# ---------------------------------------------------------------------------

OPAQUE_DROP_KEYS: frozenset[str] = frozenset(
    {
        "thinkingsignature",
        "thinking_signature",
        "encrypted_content",
        "encryptedcontent",
        "signature",
        "image_url",
        "image_data",
        "base64_image",
        "binary_data",
        "raw_bytes",
    }
)

METADATA_DROP_KEYS: frozenset[str] = frozenset(
    {
        "creator_user_id",
        "creator_account_id",
        "account_scoped",
        "cwd",
        "runtime_workspace_roots",
        "cookie",
        "cookies",
        "set-cookie",
        "set_cookie",
        "authorization",
        "x-api-key",
        "x_api_key",
        "x-rsi-alt-token",
        "x_rsi_alt_token",
        "gen2_alt_worker_token",
        "gen2-alt-worker-token",
        "alt_worker_token",
        "alt-worker-token",
        "api_key",
        "apikey",
        "access_token",
        "refresh_token",
        "id_token",
        "auth_token",
        "client_secret",
        "private_key",
        "secret_key",
        "password",
        "passwd",
        "mnemonic",
        "seed_phrase",
        "wallet_seed",
        "kaggle_key",
        "kaggle_username",
        "service_env_file",
        "judge_env_file",
        "accounts_file",
        "env",
        "environment",
        "credentials",
        "credential",
    }
)

# Generic secret-bearing keys dropped whenever their value is a string/dict (preserving e.g. numeric token counts)
GENERIC_SECRET_VALUE_KEYS: frozenset[str] = frozenset({"token", "secret", "bearer", "auth"})
SECRET_KEY_SUFFIXES: tuple[str, ...] = (
    "_token",
    "-token",
    "_tokens",
    "-tokens",
    "_secret",
    "-secret",
    "_secrets",
    "-secrets",
    "_api_key",
    "-api-key",
    "_api_keys",
    "-api-keys",
    "_apikey",
    "-apikey",
    "_private_key",
    "-private-key",
    "_private_keys",
    "-private-keys",
    "_secret_key",
    "-secret-key",
    "_secret_keys",
    "-secret-keys",
    "_access_key",
    "-access-key",
    "_access_keys",
    "-access-keys",
    "_password",
    "-password",
    "_passwords",
    "-passwords",
    "_passwd",
    "-passwd",
    "_credential",
    "-credential",
    "_credentials",
    "-credentials",
    "_cookie",
    "-cookie",
    "_cookies",
    "-cookies",
    "_wallet_seed",
    "_mnemonic",
)

SESSION_ID_FIELDS: frozenset[str] = frozenset(
    {
        "session_id",
        "sessionid",
        "resumed_session_id",
        "parent_session_id",
        "parentsessionid",
        "root_session_id",
        "child_session_id",
    }
)

ALLOWED_CONTENT_BLOCK_TYPES: frozenset[str] = frozenset(
    {
        "text",
        "Text",
        "thinking",
        "toolCall",
        "tool_use",
        "tool_result",
        "output_text",
        "input_text",
        "reasoning",
        "summary_text",
    }
)

OPAQUE_CONTENT_BLOCK_TYPES: frozenset[str] = frozenset(
    {
        "image",
        "image_url",
        "input_image",
        "audio",
        "video",
        "binary",
        "file_attachment",
    }
)

PROVEN_HASH_FIELDS: frozenset[str] = frozenset(
    {
        "sha256",
        "entry_sha256",
        "artifact_sha",
        "artifact_sha256",
        "prediction_sha",
        "submission_sha256",
        "surface_sha256",
        "source_judge_digest",
        "ruler_id",
        "wheel_sha256",
        "verified_wheel_sha256",
        "source_commit",
        "git_commit",
        "commit",
        "commit_sha",
        "image_id",
        "eval_id",
        "expected_host_commit",
        "content_sha256",
    }
)

PROVEN_HASH_VALUE_RE = re.compile(r"^(?:e-|sha256:|ruler-v\d+-)?[0-9a-fA-F]{7,64}$")

RECENT_EVENT_WHITELIST_KEYS: frozenset[str] = frozenset(
    {"type", "toolName", "tool_name", "name", "status", "turn", "turns", "timestamp", "ts", "role", "exit_code"}
)

# ---------------------------------------------------------------------------
# Step 2 Patterns: Bounded Secret, PII, Path, IP, Unpadded Base64, Auth-Entropy
# ---------------------------------------------------------------------------

_PEM_RE = re.compile(
    r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----(?:\\n|\s|[A-Za-z0-9+/=])+?-----END [A-Z0-9 ]*PRIVATE KEY-----",
    re.DOTALL,
)
_DATA_IMAGE_RE = re.compile(
    r"data:(?:image|audio|video|application/octet-stream)/[A-Za-z0-9.+-]+;base64,[A-Za-z0-9+/=\s]{16,}"
)

# Note: hyphen '-' MUST be at the end of character classes (never between '+' and '\' which included ':'!)
_EMAIL_STEP2_RE = re.compile(
    r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}(?![A-Za-z0-9_-])"
)

_BOUNDED_SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str], str], ...] = (
    ("pem_private_key", _PEM_RE, "[REDACTED_PEM_KEY]"),
    ("opaque_data_url", _DATA_IMAGE_RE, "[REDACTED_OPAQUE_MEDIA]"),
    (
        "vendor_sk_key",
        re.compile(
            r"(?<![A-Za-z0-9_])(?:sk|pk|rk)-(?:proj-|ant-|live-|test-|or-|svcacct-)?[A-Za-z0-9_-]{12,}(?![A-Za-z0-9_])"
        ),
        "[REDACTED_API_KEY]",
    ),
    (
        "github_token",
        re.compile(r"(?<![A-Za-z0-9_])(?:ghp|gho|ghu|ghs|ghr|github_pat)_[A-Za-z0-9_]{12,}(?![A-Za-z0-9_])"),
        "[REDACTED_GH_TOKEN]",
    ),
    (
        "hf_token",
        re.compile(r"(?<![A-Za-z0-9_])hf_[A-Za-z0-9]{12,}(?![A-Za-z0-9_])"),
        "[REDACTED_HF_TOKEN]",
    ),
    (
        "kaggle_token",
        re.compile(r"(?<![A-Za-z0-9_])KGAT_[A-Za-z0-9_-]{8,}(?![A-Za-z0-9_])"),
        "[REDACTED_KAGGLE_TOKEN]",
    ),
    (
        "google_api_key",
        re.compile(r"(?<![A-Za-z0-9_])AIza[0-9A-Za-z_-]{20,}(?![A-Za-z0-9_])"),
        "[REDACTED_GOOGLE_KEY]",
    ),
    (
        "aws_access_key",
        re.compile(r"(?<![A-Za-z0-9_])(?:AKIA|ASIA)[0-9A-Z]{16}(?![A-Za-z0-9_])"),
        "[REDACTED_AWS_KEY]",
    ),
    (
        "slack_token",
        re.compile(r"(?<![A-Za-z0-9_])xox[baprs]-[0-9A-Za-z-]{12,}(?![A-Za-z0-9_])"),
        "[REDACTED_SLACK_TOKEN]",
    ),
    (
        "jwt_token",
        re.compile(r"(?<![A-Za-z0-9_])eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}(?![A-Za-z0-9_])"),
        "[REDACTED_JWT]",
    ),
    (
        "http_auth_header",
        re.compile(r"(?i)\b(authorization\s*[:=]\s*(?:bearer|basic)\s+)[^\s,;\]}&\"']+"),
        r"\1[REDACTED_AUTH]",
    ),
    (
        "bearer_basic_token",
        re.compile(r"(?i)\b((?:bearer|basic)\s+)[A-Za-z0-9._~+/=-]{8,}"),
        r"\1[REDACTED_AUTH]",
    ),
    (
        "url_userinfo",
        re.compile(r"([a-z][a-z0-9+.-]*://)([^/\s:@\"']+(?::[^/\s@\"']+)?)@", re.IGNORECASE),
        r"\1[REDACTED_USERINFO]@",
    ),
    (
        "kaggle_json_cred",
        re.compile(r'(?i)(\"username\"\s*:\s*\")[^\"]+(\"\s*,\s*\"key\"\s*:\s*\")[^\"]+(\")'),
        r"\1[REDACTED_USER]\2[REDACTED_KAGGLE_KEY]\3",
    ),
    (
        "kaggle_json_path",
        re.compile(r"(?i)(?:~|/home/[^/\s\"']+|/root|/Users/[^/\s\"']+)?/\.kaggle/kaggle\.json"),
        "[REDACTED_KAGGLE_JSON_PATH]",
    ),
    (
        "alt_worker_state_path",
        re.compile(
            r"(?i)(?:~|(?:/[A-Za-z0-9._-]+)+|\.{1,2}(?:/[A-Za-z0-9._-]+)*)?/?alt[-_]worker[-_]state\.json"
        ),
        "[REDACTED_ALT_WORKER_STATE_PATH]",
    ),
    (
        "mnemonic_seed_context",
        re.compile(
            r"(?i)\b((?:mnemonic|seed[ _-]?phrase|wallet[ _-]?seed|recovery[ _-]?phrase|coldkey[ _-]?mnemonic|hotkey[ _-]?mnemonic)\s*[:=]\s*[\"']?)"
            r"([a-z]{3,12}(?:\s+[a-z]{3,12}){5,23})([\"']?)"
        ),
        r"\1[REDACTED_MNEMONIC]\3",
    ),
    (
        "env_or_diff_secret_assign",
        re.compile(
            r"(?im)^([+-]?\s*(?:export\s+)?[A-Z0-9_]*(?:API_?KEY|ACCESS_?KEY|SECRET|TOKEN|PASS(?:WORD|WD)?|"
            r"CREDENTIAL|AUTH|COOKIE|PRIVATE_?KEY|KAGGLE_KEY|KAGGLE_USERNAME|WALLET_?SEED|MNEMONIC|COLDKEY|HOTKEY)[A-Z0-9_]*\s*=\s*)"
            r"((?!\[REDACTED)[^\s#]+)"
        ),
        r"\1[REDACTED_ENV_VAL]",
    ),
    (
        "alt_worker_token_kv",
        re.compile(
            r"(?i)(\b(?:gen2[-_]?alt[-_]?worker[-_]?token|x[-_]rsi[-_]alt[-_]token|alt[-_]?worker[-_]?token)"
            r"[\"']?[ \t]*[:=][ \t]*[\"']?)((?!\[REDACTED)[^\"\s,;\]}&'<>]{4,})([\"']?)"
        ),
        r"\1[REDACTED_ALT_WORKER_TOKEN]\3",
    ),
    (
        "kv_auth_secret",
        re.compile(
            r"(?i)(\b(?:x-[a-z0-9_-]*(?:api[-_]?key|token|secret)|"
            r"[a-z0-9_-]*(?:api[-_]?key|apikey|access[-_]?key|access[-_]?token|auth[-_]?token|"
            r"session[-_]?token|refresh[-_]?token|id[-_]?token|worker[-_]?token|alt[-_]?token|"
            r"client[-_]?secret|private[-_]?key|"
            r"secret[-_]?key|password|passwd|kaggle[-_]?key|wallet[-_]?seed|cookie)"
            r")[\"']?[ \t]*[:=][ \t]*[\"']?)((?!\[REDACTED)[^\"\s,;\]}&'<>]{6,})([\"']?)"
        ),
        r"\1[REDACTED_SECRET]\3",
    ),
    ("email_address", _EMAIL_STEP2_RE, "[REDACTED_EMAIL]"),
    (
        "embedded_opaque_json_marker",
        re.compile(
            r'"(?:thinkingSignature|thinking_signature|encrypted_content|creator_user_id|creator_account_id|runtime_workspace_roots|recent_log_lines)"'
            r'(?:\s*:\s*(?:"(?:[^"\\]|\\.)*"|\[[^\]]*\]|\{[^}]*\}|[^\s,}]+))?'
        ),
        "[REDACTED_OPAQUE_FIELD]",
    ),
)

_PRIVATE_IP_RE = re.compile(
    r"(?<![0-9.])(?:10(?:\.(?:25[0-5]|2[0-4]\d|1?\d?\d)){3}|"
    r"172\.(?:1[6-9]|2\d|3[01])(?:\.(?:25[0-5]|2[0-4]\d|1?\d?\d)){2}|"
    r"192\.168(?:\.(?:25[0-5]|2[0-4]\d|1?\d?\d)){2})(?![0-9.])"
)

_HOST_PATH_RE = re.compile(
    r"(?:/home/[A-Za-z0-9._-]+(?:/[^\s\"'`,;\]})>]*)?|"
    r"/Users/[A-Za-z0-9._-]+(?:/[^\s\"'`,;\]})>]*)?|"
    r"/mnt/[A-Za-z0-9._-]+(?:/[^\s\"'`,;\]})>]*)?|"
    r"/media/[A-Za-z0-9._-]+(?:/[^\s\"'`,;\]})>]*)?|"
    r"/root/[^\s\"'`,;\]})>]+|"
    r"~/\.(?:config|kaggle|local|ssh|codex|claude|gemini)(?:/[^\s\"'`,;\]})>]*)?)"
)

_GENERIC_USERNAMES: frozenset[str] = frozenset({"root", "user", "admin", "test", "ubuntu", "runner", "nobody", "guest"})


def _current_host_usernames() -> tuple[str, ...]:
    names: set[str] = set()
    for env_key in ("USER", "LOGNAME"):
        val = (os.environ.get(env_key) or "").strip()
        if len(val) >= 4 and val.lower() not in _GENERIC_USERNAMES:
            names.add(val)
    hname = Path.home().name.strip()
    if len(hname) >= 4 and hname.lower() not in _GENERIC_USERNAMES:
        names.add(hname)
    return tuple(sorted(names, key=len, reverse=True))

_AUTH_ENTROPY_RE = re.compile(
    r"(?i)((?:[A-Za-z0-9_-]*_)?(?:api_?key|access_?token|secret_?key|private_?key|client_?secret|"
    r"password|passwd|kaggle_?key|wallet_?seed|token|secret|\b(?:key|auth|bearer|credential|cookie|kaggle|wallet|seed|private)\b)"
    r"[^=\n:]{0,24}[:=][ \t]*[\"']?)([^\s\"',;}\]]{12,})([\"']?)"
)

# Matches BOTH padded and UNPADDED standard/urlsafe base64 tokens (>= 20 chars)
_B64_UNPADDED_CANDIDATE_RE = re.compile(
    r"(?<![A-Za-z0-9+/_-])[A-Za-z0-9+/_-]{20,}={0,2}(?![A-Za-z0-9+/_=-])"
)

_SUBAGENT_JOB_ID_RE = re.compile(r"\bsub-[a-z0-9]{6,12}-[a-f0-9]{4,8}\b")

_DECODED_SECRET_HINTS_RE = re.compile(
    r"(?i)(?:sk-[A-Za-z0-9_-]{12,}|(?:ghp|gho|ghu|ghs|ghr|github_pat)_[A-Za-z0-9_]{12,}|"
    r"hf_[A-Za-z0-9]{12,}|KGAT_[A-Za-z0-9_-]{8,}|AIza[0-9A-Za-z_-]{20,}|"
    r"(?:AKIA|ASIA)[0-9A-Z]{16}|-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----|"
    r"\bbearer\s+[A-Za-z0-9._~+/=-]{8,}|\"key\"\s*:\s*\"[0-9a-fA-F]{16,}\"|"
    r"(?:api[-_]?key|password|secret|token|mnemonic)[\"']?\s*[:=]|"
    r"gen2[-_]?alt[-_]?worker[-_]?token|x[-_]rsi[-_]alt[-_]token|alt[-_]?worker[-_]?token|"
    r"alt[-_]worker[-_]state\.json)"
)


def shannon_entropy(s: str) -> float:
    if not s:
        return 0.0
    counts: dict[str, int] = {}
    for ch in s:
        counts[ch] = counts.get(ch, 0) + 1
    n = len(s)
    return -sum((c / n) * math.log2(c / n) for c in counts.values())


def _is_already_redacted_placeholder(val: str) -> bool:
    return "[REDACTED" in val


def _looks_like_mapped_id(val: str) -> bool:
    return bool(re.fullmatch(r"(?:job|tc|sess|run|acct|user|ip|k)_[0-9a-f]{8,12}", val))


def _try_decode_base64_utf8(tok: str) -> str | None:
    """Decode padded OR unpadded standard/urlsafe base64 to printable UTF-8 text."""
    if _is_already_redacted_placeholder(tok) or _looks_like_mapped_id(tok):
        return None
    # Pure hex SHA256/SHA1 strings (40 or 64 lowercase hex chars) shouldn't be mistaken for base64
    if re.fullmatch(r"[0-9a-f]{32,64}", tok):
        return None
    padded = tok + "=" * ((4 - len(tok) % 4) % 4)
    for decoder in (base64.b64decode, base64.urlsafe_b64decode):
        try:
            raw = decoder(padded.encode("ascii"))
            txt = raw.decode("utf-8")
            if txt and all(ch.isprintable() or ch in "\r\n\t" for ch in txt):
                return txt
        except Exception:
            continue
    return None


def redact_string(
    text: str,
    *,
    mapper: ChainIdMapper,
    deny_list: LaneDenyList,
    stats: dict[str, int],
    field_name: str | None = None,
) -> str:
    """Apply Step 2 bounded patterns, SS58 checksum, padded+unpadded base64 unwrap, auth-entropy, IP/path, deny list."""
    if field_name and field_name.lower() in PROVEN_HASH_FIELDS and PROVEN_HASH_VALUE_RE.fullmatch(text.strip()):
        return text

    out = text

    # 1. Bounded secret patterns
    for _cat, pat, repl in _BOUNDED_SECRET_PATTERNS:
        new_out, n = pat.subn(repl, out)
        if n:
            stats["pattern_redactions"] += n
            out = new_out

    # 2. Validated Bittensor SS58 addresses
    def _replace_ss58(m: re.Match[str]) -> str:
        tok = m.group(0)
        if is_valid_ss58_address(tok):
            stats["ss58_redactions"] += 1
            return "[REDACTED_SS58]"
        return tok

    out = _SS58_CANDIDATE_RE.sub(_replace_ss58, out)

    # 3. Padded & UNPADDED Base64-encoded secrets
    def _replace_b64_secret(m: re.Match[str]) -> str:
        tok = m.group(0)
        decoded_txt = _try_decode_base64_utf8(tok)
        if decoded_txt is None:
            return tok
        if _DECODED_SECRET_HINTS_RE.search(decoded_txt) or deny_list.find_hit(decoded_txt):
            stats["encoded_secret_redactions"] += 1
            return "[REDACTED_ENCODED_SECRET]"
        for cm in _SS58_CANDIDATE_RE.finditer(decoded_txt):
            if is_valid_ss58_address(cm.group(0)):
                stats["encoded_secret_redactions"] += 1
                return "[REDACTED_ENCODED_SECRET]"
        return tok

    out = _B64_UNPADDED_CANDIDATE_RE.sub(_replace_b64_secret, out)

    # 4. Auth-context high-entropy interception (NO global hex exemption in auth contexts!)
    def _replace_auth_entropy(m: re.Match[str]) -> str:
        prefix, val, suffix = m.group(1), m.group(2), m.group(3)
        if _is_already_redacted_placeholder(val) or _looks_like_mapped_id(val):
            return m.group(0)
        ent = shannon_entropy(val)
        is_long_hex_secret = bool(re.fullmatch(r"[0-9a-fA-F]{24,}", val))
        if ent >= 3.0 or is_long_hex_secret:
            stats["entropy_redactions"] += 1
            return f"{prefix}[REDACTED_HIGH_ENTROPY]{suffix}"
        return m.group(0)

    out = _AUTH_ENTROPY_RE.sub(_replace_auth_entropy, out)

    # 5. Deterministic mapping of embedded subagent job IDs
    out = _SUBAGENT_JOB_ID_RE.sub(lambda m: mapper.map_id("job", m.group(0)), out)

    # 6. Private/internal IPs -> deterministic lane-salted ID
    def _map_ip(m: re.Match[str]) -> str:
        stats["ip_redactions"] += 1
        return mapper.map_id("ip", m.group(0))

    out = _PRIVATE_IP_RE.sub(_map_ip, out)

    # 7. Host absolute paths -> [REDACTED_PATH]
    new_out, n_path = _HOST_PATH_RE.subn("[REDACTED_PATH]", out)
    if n_path:
        stats["path_redactions"] += n_path
        out = new_out

    # 7b. Current host local username -> deterministic lane-salted user ID
    for uname in _current_host_usernames():
        upat = re.compile(rf"(?<![A-Za-z0-9_]){re.escape(uname)}(?![A-Za-z0-9_])", re.IGNORECASE)
        new_out, n_user = upat.subn(mapper.map_id("user", uname), out)
        if n_user:
            stats["path_redactions"] += n_user
            out = new_out

    # 8. Per-lane private deny list
    out, n_deny = deny_list.redact(out)
    if n_deny:
        stats["deny_list_redactions"] += n_deny

    # 9. Post-placeholder boundary convergence for email-shaped expressions
    new_out, n_em_post = _EMAIL_STEP2_RE.subn("[REDACTED_EMAIL]", out)
    if n_em_post:
        stats["pattern_redactions"] += n_em_post
        out = new_out

    return out


# ---------------------------------------------------------------------------
# Step 1: Whitelist Projection + Truncated Tail Dropping + Collision-Safe Keys
# ---------------------------------------------------------------------------


def _insert_collision_safe(target: dict[str, Any], key: str, value: Any) -> None:
    """Insert into dict without ever silently overwriting an existing key's value."""
    if key not in target:
        target[key] = value
        return
    idx = 1
    while f"{key}__dup_{idx}" in target:
        idx += 1
    target[f"{key}__dup_{idx}"] = value


def _is_structured_kaggle_cred_dict(obj: dict[str, Any]) -> bool:
    """Detect structured kaggle.json-like dicts: {'username': str, 'key': str} (excluding already-redacted placeholders)."""
    lower_keys = {str(k).lower(): v for k, v in obj.items()}
    return (
        "username" in lower_keys
        and "key" in lower_keys
        and isinstance(lower_keys["username"], str)
        and isinstance(lower_keys["key"], str)
        and len(lower_keys["key"].strip()) >= 8
        and "[REDACTED" not in lower_keys["key"]
    )


def _project_recent_log_lines(
    raw_lines: list[Any],
    *,
    mapper: ChainIdMapper,
    deny_list: LaneDenyList,
    stats: dict[str, int],
    unknown_carriers: list[dict[str, str]],
    location: str,
) -> list[dict[str, Any]]:
    projected: list[dict[str, Any]] = []
    for idx, item in enumerate(raw_lines):
        if isinstance(item, dict):
            parsed = item
        elif isinstance(item, str):
            stripped = item.strip()
            if not stripped or not (stripped.startswith("{") and stripped.endswith("}")):
                stats["dropped_truncated_lines"] += 1
                continue
            try:
                parsed = json.loads(stripped)
            except ValueError:
                stats["dropped_truncated_lines"] += 1
                continue
            if not isinstance(parsed, dict):
                stats["dropped_truncated_lines"] += 1
                continue
        else:
            stats["dropped_truncated_lines"] += 1
            continue

        clean_ev: dict[str, Any] = {}
        for f_idx, (k, v) in enumerate(parsed.items()):
            if k in RECENT_EVENT_WHITELIST_KEYS:
                clean_ev[k] = _project_value(
                    v,
                    mapper=mapper,
                    deny_list=deny_list,
                    stats=stats,
                    unknown_carriers=unknown_carriers,
                    location=f"{location}[{idx}].entry[{f_idx}]",
                    field_name=k,
                )
        if clean_ev:
            projected.append(clean_ev)
    return projected


def _sanitize_subagent_status_text(
    text: str,
    *,
    mapper: ChainIdMapper,
    deny_list: LaneDenyList,
    stats: dict[str, int],
    unknown_carriers: list[dict[str, str]],
    location: str,
) -> str:
    lines = text.splitlines()
    out_lines: list[str] = []
    in_recent_block = False
    for idx, line in enumerate(lines):
        stripped = line.strip()
        lower = stripped.lower()
        if "recent_log_lines" in lower or lower.startswith("recent log") or lower.startswith("--- recent"):
            in_recent_block = True
            out_lines.append("[SUBAGENT_RECENT_LOGS_PROJECTED]")
            continue
        if in_recent_block:
            if not stripped:
                continue
            if stripped.startswith("{") and stripped.endswith("}"):
                try:
                    ev = json.loads(stripped)
                    if isinstance(ev, dict):
                        proj = _project_recent_log_lines(
                            [ev],
                            mapper=mapper,
                            deny_list=deny_list,
                            stats=stats,
                            unknown_carriers=unknown_carriers,
                            location=f"{location}.line[{idx}]",
                        )
                        if proj:
                            out_lines.append(json.dumps(proj[0], sort_keys=True))
                        continue
                except ValueError:
                    pass
            stats["dropped_truncated_lines"] += 1
            continue

        if (stripped.startswith("{") and not stripped.endswith("}")) or (
            stripped.endswith("}") and not stripped.startswith("{")
        ):
            stats["dropped_truncated_lines"] += 1
            continue
        if stripped.startswith("...") or (len(stripped) > 200 and "thinkingSignature" in stripped):
            stats["dropped_truncated_lines"] += 1
            continue

        out_lines.append(
            redact_string(line, mapper=mapper, deny_list=deny_list, stats=stats, field_name="status_text")
        )
    return "\n".join(out_lines)


def sanitize_stderr_text(
    raw_stderr: str,
    *,
    mapper: ChainIdMapper,
    deny_list: LaneDenyList,
    stats: dict[str, int],
) -> str:
    if not raw_stderr:
        return ""
    lines = raw_stderr.splitlines(keepends=True)
    kept: list[str] = []
    for idx, raw_line in enumerate(lines):
        is_last = idx == len(lines) - 1
        has_newline = raw_line.endswith(("\n", "\r"))
        stripped = raw_line.strip()
        if not stripped:
            continue
        if stripped.startswith("...") or (stripped.startswith("{") and not stripped.endswith("}")):
            stats["dropped_truncated_lines"] += 1
            continue
        if is_last and not has_newline:
            stats["dropped_truncated_lines"] += 1
            continue
        kept.append(redact_string(stripped, mapper=mapper, deny_list=deny_list, stats=stats, field_name="stderr"))
    return "\n".join(kept)


def _sanitize_tool_result_text(
    text: str,
    *,
    mapper: ChainIdMapper,
    deny_list: LaneDenyList,
    stats: dict[str, int],
    unknown_carriers: list[dict[str, str]],
    location: str,
) -> str:
    """Must-Fix #1: Parse & structurally project embedded JSON inside ordinary toolResult text carriers."""
    stripped = text.strip()
    if stripped and ((stripped.startswith("{") and stripped.endswith("}")) or (stripped.startswith("[") and stripped.endswith("]"))):
        try:
            parsed = strict_json_loads(stripped)
            if isinstance(parsed, (dict, list)):
                proj = _project_value(
                    parsed,
                    mapper=mapper,
                    deny_list=deny_list,
                    stats=stats,
                    unknown_carriers=unknown_carriers,
                    location=location,
                )
                return redact_string(
                    json.dumps(proj, ensure_ascii=False, sort_keys=True),
                    mapper=mapper,
                    deny_list=deny_list,
                    stats=stats,
                    field_name="tool_result_json",
                )
        except ValueError:
            pass

    # Line-by-line structured JSON projection & truncated/opaque JSON fragment interception
    out_lines: list[str] = []
    for idx, line in enumerate(text.splitlines()):
        ls = line.strip()
        if ls and ((ls.startswith("{") and ls.endswith("}")) or (ls.startswith("[") and ls.endswith("]"))):
            try:
                parsed = strict_json_loads(ls)
                if isinstance(parsed, (dict, list)):
                    proj = _project_value(
                        parsed,
                        mapper=mapper,
                        deny_list=deny_list,
                        stats=stats,
                        unknown_carriers=unknown_carriers,
                        location=f"{location}.line[{idx}]",
                    )
                    out_lines.append(
                        redact_string(
                            json.dumps(proj, ensure_ascii=False, sort_keys=True),
                            mapper=mapper,
                            deny_list=deny_list,
                            stats=stats,
                            field_name="tool_result_json",
                        )
                    )
                    continue
            except ValueError:
                pass
        if (
            (ls.startswith("{") and not ls.endswith("}"))
            or (ls.endswith("}") and not ls.startswith("{"))
            or '"thinkingSignature"' in ls
            or '"thinking_signature"' in ls
            or '"encrypted_content"' in ls
            or '"creator_user_id"' in ls
            or '"recent_log_lines"' in ls
        ):
            stats["dropped_truncated_lines"] += 1
            continue
        out_lines.append(
            redact_string(line, mapper=mapper, deny_list=deny_list, stats=stats, field_name="tool_result_text")
        )
    return "\n".join(out_lines)


def _project_content_list(
    items: list[Any],
    *,
    mapper: ChainIdMapper,
    deny_list: LaneDenyList,
    stats: dict[str, int],
    unknown_carriers: list[dict[str, str]],
    location: str,
    is_subagent_status: bool = False,
    is_tool_result: bool = False,
) -> list[Any]:
    out: list[Any] = []
    for idx, item in enumerate(items):
        loc = f"{location}[{idx}]"
        if isinstance(item, dict):
            itype = item.get("type")
            if isinstance(itype, str):
                if itype in OPAQUE_CONTENT_BLOCK_TYPES:
                    stats["dropped_opaque_fields"] += 1
                    continue
                if itype not in ALLOWED_CONTENT_BLOCK_TYPES:
                    # Must-Fix #6: NEVER put raw unknown `itype` into carrier or location!
                    unknown_carriers.append(
                        {"category": "unknown_content_block_type", "carrier": "content_block", "location": loc}
                    )
                    continue
            if is_subagent_status and item.get("type") == "text" and isinstance(item.get("text"), str):
                clean_txt = _sanitize_subagent_status_text(
                    item["text"],
                    mapper=mapper,
                    deny_list=deny_list,
                    stats=stats,
                    unknown_carriers=unknown_carriers,
                    location=loc,
                )
                out.append({"type": "text", "text": clean_txt})
                continue
            if is_tool_result and item.get("type") in ("text", "output_text", "Text") and isinstance(item.get("text"), str):
                clean_txt = _sanitize_tool_result_text(
                    item["text"],
                    mapper=mapper,
                    deny_list=deny_list,
                    stats=stats,
                    unknown_carriers=unknown_carriers,
                    location=loc,
                )
                out.append({"type": item["type"], "text": clean_txt})
                continue
            out.append(
                _project_dict(
                    item,
                    mapper=mapper,
                    deny_list=deny_list,
                    stats=stats,
                    unknown_carriers=unknown_carriers,
                    location=loc,
                )
            )
        else:
            out.append(
                _project_value(
                    item,
                    mapper=mapper,
                    deny_list=deny_list,
                    stats=stats,
                    unknown_carriers=unknown_carriers,
                    location=loc,
                )
            )
    return out


def _redact_dict_key_deterministic(
    raw_key: str,
    *,
    mapper: ChainIdMapper,
    deny_list: LaneDenyList,
    stats: dict[str, int],
) -> str:
    """Redact sensitive/path dict keys with deterministic per-lane salted suffix so distinct keys never collide."""
    redacted = redact_string(raw_key, mapper=mapper, deny_list=deny_list, stats=stats, field_name=None)
    if redacted != raw_key:
        tag = mapper.short_tag("key", raw_key)
        if redacted.startswith("[REDACTED") and redacted.endswith("]"):
            return f"{redacted[:-1]}_{tag}]"
        return f"{redacted}_{tag}"
    return raw_key


def _project_dict(
    obj: dict[str, Any],
    *,
    mapper: ChainIdMapper,
    deny_list: LaneDenyList,
    stats: dict[str, int],
    unknown_carriers: list[dict[str, str]],
    location: str,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    is_subagent_status = obj.get("toolName") == "subagent_status" or obj.get("name") == "subagent_status"
    is_tool_result = obj.get("role") == "toolResult" or obj.get("type") == "tool_result"
    is_tool_call = obj.get("type") in ("toolCall", "tool_use")
    is_session_hdr = obj.get("type") in ("session", "session_meta")
    is_kaggle_cred_obj = _is_structured_kaggle_cred_dict(obj)

    for entry_idx, (k, v) in enumerate(obj.items()):
        # Must-Fix #6: Pure numeric path index (NEVER embed raw dict key names in location!)
        loc = f"{location}.entry[{entry_idx}]"
        k_str = str(k)
        kl = k_str.lower()

        # Step 1a: Whole-field drop opaque carriers
        if kl in OPAQUE_DROP_KEYS:
            stats["dropped_opaque_fields"] += 1
            continue

        # Step 1b: Whole-field drop identity & credential metadata
        if kl in METADATA_DROP_KEYS:
            stats["dropped_metadata_fields"] += 1
            continue

        # Must-Fix #1 & #5: Drop structured Kaggle {username, key} & sensitive keys with str/dict/list values!
        if is_kaggle_cred_obj and kl == "key":
            stats["dropped_metadata_fields"] += 1
            continue
        if kl in GENERIC_SECRET_VALUE_KEYS and isinstance(v, (str, dict, list)):
            stats["dropped_metadata_fields"] += 1
            continue
        if kl not in PROVEN_HASH_FIELDS and any(kl.endswith(suf) for suf in SECRET_KEY_SUFFIXES) and isinstance(v, (str, dict, list)):
            stats["dropped_metadata_fields"] += 1
            continue

        # Step 1c: subagent_status recent_log_lines -> NEVER raw; strict whitelist view, collision-safe insert
        if kl == "recent_log_lines":
            if isinstance(v, list):
                proj_events = _project_recent_log_lines(
                    v,
                    mapper=mapper,
                    deny_list=deny_list,
                    stats=stats,
                    unknown_carriers=unknown_carriers,
                    location=loc,
                )
                _insert_collision_safe(out, "parsed_recent_events", proj_events)
            else:
                stats["dropped_truncated_lines"] += 1
            continue

        # Step 1d: raw stderr field
        if kl in ("stderr", "stderr_tail", "stderr_log") and isinstance(v, str):
            _insert_collision_safe(out, k_str, sanitize_stderr_text(v, mapper=mapper, deny_list=deny_list, stats=stats))
            continue

        # Step 0: Chain-level deterministic ID mapping (incl. parent_session_id!)
        if kl == "job_id" and isinstance(v, str) and v:
            _insert_collision_safe(out, k_str, mapper.map_id("job", v))
            continue
        if kl in ("toolcallid", "tool_call_id") and isinstance(v, str) and v:
            _insert_collision_safe(out, k_str, mapper.map_id("tool_call", v))
            continue
        if kl == "id" and isinstance(v, str) and v:
            if is_tool_call:
                _insert_collision_safe(out, k_str, mapper.map_id("tool_call", v))
                continue
            if is_session_hdr:
                _insert_collision_safe(out, k_str, mapper.map_id("session", v))
                continue
        if kl in SESSION_ID_FIELDS and isinstance(v, str) and v:
            _insert_collision_safe(out, k_str, mapper.map_id("session", v))
            continue
        if kl in ("run_id", "prior_run_id") and isinstance(v, str) and v:
            _insert_collision_safe(out, k_str, mapper.map_id("run", v))
            continue
        if kl in ("account", "account_name", "username", "user") and isinstance(v, str) and v:
            _insert_collision_safe(out, k_str, mapper.map_id("account", v))
            continue

        if kl == "content" and isinstance(v, list):
            _insert_collision_safe(
                out,
                k_str,
                _project_content_list(
                    v,
                    mapper=mapper,
                    deny_list=deny_list,
                    stats=stats,
                    unknown_carriers=unknown_carriers,
                    location=loc,
                    is_subagent_status=is_subagent_status,
                    is_tool_result=is_tool_result,
                ),
            )
            continue

        if kl == "content" and isinstance(v, str) and is_subagent_status:
            _insert_collision_safe(
                out,
                k_str,
                _sanitize_subagent_status_text(
                    v,
                    mapper=mapper,
                    deny_list=deny_list,
                    stats=stats,
                    unknown_carriers=unknown_carriers,
                    location=loc,
                ),
            )
            continue

        if kl == "content" and isinstance(v, str) and is_tool_result:
            _insert_collision_safe(
                out,
                k_str,
                _sanitize_tool_result_text(
                    v,
                    mapper=mapper,
                    deny_list=deny_list,
                    stats=stats,
                    unknown_carriers=unknown_carriers,
                    location=loc,
                ),
            )
            continue

        out_key = _redact_dict_key_deterministic(k_str, mapper=mapper, deny_list=deny_list, stats=stats)
        projected_val = _project_value(
            v,
            mapper=mapper,
            deny_list=deny_list,
            stats=stats,
            unknown_carriers=unknown_carriers,
            location=loc,
            field_name=k_str,
        )
        _insert_collision_safe(out, out_key, projected_val)

    return out


def _project_value(
    value: Any,
    *,
    mapper: ChainIdMapper,
    deny_list: LaneDenyList,
    stats: dict[str, int],
    unknown_carriers: list[dict[str, str]],
    location: str,
    field_name: str | None = None,
    embed_depth: int = 0,
) -> Any:
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, (bytes, bytearray, memoryview)):
        unknown_carriers.append({"category": "binary_bytes_carrier", "carrier": "binary_object", "location": location})
        return "[BLOCKED_BINARY]"
    if isinstance(value, str):
        if embed_depth < 3:
            st = value.strip()
            if st and ((st.startswith("{") and st.endswith("}")) or (st.startswith("[") and st.endswith("]"))):
                try:
                    parsed = strict_json_loads(st)
                    if isinstance(parsed, (dict, list)):
                        proj = _project_value(
                            parsed,
                            mapper=mapper,
                            deny_list=deny_list,
                            stats=stats,
                            unknown_carriers=unknown_carriers,
                            location=f"{location}.embedded",
                            field_name=field_name,
                            embed_depth=embed_depth + 1,
                        )
                        return redact_string(
                            json.dumps(proj, ensure_ascii=False, sort_keys=True),
                            mapper=mapper,
                            deny_list=deny_list,
                            stats=stats,
                            field_name=field_name,
                        )
                except ValueError:
                    pass
        return redact_string(value, mapper=mapper, deny_list=deny_list, stats=stats, field_name=field_name)
    if isinstance(value, list):
        return [
            _project_value(
                elem,
                mapper=mapper,
                deny_list=deny_list,
                stats=stats,
                unknown_carriers=unknown_carriers,
                location=f"{location}[{i}]",
                field_name=field_name,
                embed_depth=embed_depth,
            )
            for i, elem in enumerate(value)
        ]
    if isinstance(value, dict):
        return _project_dict(
            value,
            mapper=mapper,
            deny_list=deny_list,
            stats=stats,
            unknown_carriers=unknown_carriers,
            location=location,
        )
    unknown_carriers.append({"category": "unsupported_python_type", "carrier": "python_object", "location": location})
    return "[BLOCKED_UNKNOWN_TYPE]"


# ---------------------------------------------------------------------------
# Step 3: Truly Independent Dual Scanners (Scanner A + Scanner B)
# ZERO secret plaintext, ZERO raw keys, ZERO raw unknown types in ScanFinding!
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ScanFinding:
    scanner: str
    category: str
    carrier: str  # Strictly from static enum labels!
    location: str  # Strictly numeric path indices (e.g. record[0].entry[2])!


class RuleStructuredScanner:
    """Scanner A: Structural key/value/object auditor + bounded regex + SS58 + unpadded b64 + auth-entropy."""

    def __init__(self, *, deny_list: LaneDenyList | None = None) -> None:
        self.deny_list = deny_list or LaneDenyList()

    def scan_record(self, record: Any, *, root_location: str = "record[0]") -> list[ScanFinding]:
        findings: list[ScanFinding] = []
        self._walk(record, root_location, findings, field_name=None)
        return findings

    def _walk(self, val: Any, loc: str, findings: list[ScanFinding], *, field_name: str | None) -> None:
        if val is None or isinstance(val, (bool, int, float)):
            return
        if isinstance(val, (bytes, bytearray, memoryview)):
            findings.append(ScanFinding("scanner_a", "unknown_binary_carrier", "binary_object", loc))
            return
        if isinstance(val, dict):
            if _is_structured_kaggle_cred_dict(val):
                findings.append(ScanFinding("scanner_a", "structured_kaggle_cred", "structured_cred_obj", loc))
            for idx, (k, v) in enumerate(val.items()):
                k_str = str(k)
                kl = k_str.lower()
                child_loc = f"{loc}.entry[{idx}]"
                if kl in OPAQUE_DROP_KEYS:
                    findings.append(ScanFinding("scanner_a", "forbidden_opaque_key", "dict_key", child_loc))
                elif kl in METADATA_DROP_KEYS:
                    findings.append(ScanFinding("scanner_a", "forbidden_metadata_key", "dict_key", child_loc))
                elif kl in GENERIC_SECRET_VALUE_KEYS and isinstance(v, (str, dict, list)):
                    findings.append(ScanFinding("scanner_a", "forbidden_generic_secret_key", "dict_key", child_loc))
                elif kl not in PROVEN_HASH_FIELDS and any(kl.endswith(suf) for suf in SECRET_KEY_SUFFIXES) and isinstance(v, (str, dict, list)):
                    findings.append(ScanFinding("scanner_a", "forbidden_secret_suffix_key", "dict_key", child_loc))
                elif kl == "recent_log_lines":
                    findings.append(ScanFinding("scanner_a", "forbidden_raw_recent_log_lines", "dict_key", child_loc))
                # Also scan dict key text itself!
                self._scan_text(k_str, child_loc, findings, carrier="dict_key", field_name=None)
                self._walk(v, child_loc, findings, field_name=k_str)
            return
        if isinstance(val, list):
            for i, elem in enumerate(val):
                self._walk(elem, f"{loc}[{i}]", findings, field_name=field_name)
            return
        if isinstance(val, str):
            self._scan_text(val, loc, findings, carrier="string_value", field_name=field_name)
            return
        findings.append(ScanFinding("scanner_a", "unknown_object_carrier", "python_object", loc))

    def _scan_text(
        self,
        text: str,
        loc: str,
        findings: list[ScanFinding],
        *,
        carrier: str,
        field_name: str | None,
    ) -> None:
        if field_name and field_name.lower() in PROVEN_HASH_FIELDS and PROVEN_HASH_VALUE_RE.fullmatch(text.strip()):
            return
        for cat, pat, _repl in _BOUNDED_SECRET_PATTERNS:
            for m in pat.finditer(text):
                if "[REDACTED" in m.group(0):
                    continue
                findings.append(ScanFinding("scanner_a", cat, carrier, loc))
                break
        for m in _SS58_CANDIDATE_RE.finditer(text):
            if is_valid_ss58_address(m.group(0)):
                findings.append(ScanFinding("scanner_a", "bittensor_ss58", carrier, loc))
                break
        for m in _B64_UNPADDED_CANDIDATE_RE.finditer(text):
            dec = _try_decode_base64_utf8(m.group(0))
            if dec is not None and (_DECODED_SECRET_HINTS_RE.search(dec) or self.deny_list.find_hit(dec)):
                findings.append(ScanFinding("scanner_a", "encoded_base64_secret", carrier, loc))
                break
        if _PRIVATE_IP_RE.search(text):
            findings.append(ScanFinding("scanner_a", "private_ip", carrier, loc))
        if _HOST_PATH_RE.search(text):
            findings.append(ScanFinding("scanner_a", "host_absolute_path", carrier, loc))
        for uname in _current_host_usernames():
            if re.search(rf"(?<![A-Za-z0-9_]){re.escape(uname)}(?![A-Za-z0-9_])", text, re.IGNORECASE):
                findings.append(ScanFinding("scanner_a", "local_host_username", carrier, loc))
                break
        for m in _AUTH_ENTROPY_RE.finditer(text):
            v = m.group(2)
            if not _is_already_redacted_placeholder(v) and not _looks_like_mapped_id(v):
                if shannon_entropy(v) >= 3.0 or re.fullmatch(r"[0-9a-fA-F]{24,}", v):
                    findings.append(ScanFinding("scanner_a", "auth_high_entropy", carrier, loc))
                    break
        if self.deny_list.find_hit(text):
            findings.append(ScanFinding("scanner_a", "lane_deny_list", carrier, loc))
        # Must-Fix #1: Detect embedded opaque JSON keys inside string carriers
        for raw_marker in ('"thinkingSignature"', '"thinking_signature"', '"encrypted_content"', '"creator_user_id"', '"recent_log_lines"'):
            if raw_marker in text:
                findings.append(ScanFinding("scanner_a", "embedded_opaque_json_marker", carrier, loc))
                break
        st = text.strip()
        if st and ((st.startswith("{") and st.endswith("}")) or (st.startswith("[") and st.endswith("]"))):
            try:
                embedded = strict_json_loads(st)
                if isinstance(embedded, (dict, list)):
                    self._walk(embedded, f"{loc}.embedded", findings, field_name=None)
            except ValueError:
                pass


class IndependentByteEntropyScanner:
    """Scanner B: Completely self-contained second scanner (zero shared regexes/validators with Step 2/Scanner A).

    Audits raw JSON bytes, extracted unescaped string stream, URL-decoded stream, unpadded base64-decoded views,
    structured credential dicts, independent Blake2b SS58 verification, and independent entropy checks.
    """

    _B_B58 = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"
    _B_B58_IDX = {c: i for i, c in enumerate(_B_B58)}

    _B_RAW_MARKERS: tuple[tuple[str, bytes], ...] = (
        ("surviving_thinking_signature", b'"thinkingSignature"'),
        ("surviving_thinking_signature_snake", b'"thinking_signature"'),
        ("surviving_encrypted_content", b'"encrypted_content"'),
        ("surviving_creator_user_id", b'"creator_user_id"'),
        ("surviving_creator_account_id", b'"creator_account_id"'),
        ("surviving_runtime_workspace_roots", b'"runtime_workspace_roots"'),
        ("surviving_recent_log_lines", b'"recent_log_lines"'),
        ("surviving_pem_header", b"PRIVATE KEY-----"),
    )

    _B_CRED_KEYS: frozenset[str] = frozenset(
        {
            "api_key",
            "apikey",
            "token",
            "secret",
            "password",
            "passwd",
            "authorization",
            "cookie",
            "kaggle_key",
            "private_key",
            "x-rsi-alt-token",
            "x_rsi_alt_token",
            "gen2_alt_worker_token",
            "gen2-alt-worker-token",
            "alt_worker_token",
            "alt-worker-token",
        }
    )
    _B_CRED_SUFFIXES: tuple[str, ...] = (
        "_token",
        "-token",
        "_tokens",
        "-tokens",
        "_secret",
        "-secret",
        "_secrets",
        "-secrets",
        "_api_key",
        "-api-key",
        "_api_keys",
        "-api-keys",
        "_apikey",
        "-apikey",
        "_private_key",
        "-private-key",
        "_private_keys",
        "-private-keys",
        "_secret_key",
        "-secret-key",
        "_secret_keys",
        "-secret-keys",
        "_access_key",
        "-access-key",
        "_access_keys",
        "-access-keys",
        "_password",
        "-password",
        "_passwords",
        "-passwords",
        "_passwd",
        "-passwd",
        "_credential",
        "-credential",
        "_credentials",
        "-credentials",
        "_cookie",
        "-cookie",
        "_cookies",
        "-cookies",
        "_wallet_seed",
        "_mnemonic",
    )

    # Independent regexes compiled exclusively for Scanner B
    _B_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
        (
            "ind_data_media_b64",
            re.compile(r"data:(?:image|audio|video|application/octet-stream)/[a-z0-9.+-]+;base64,[A-Za-z0-9+/=\s]{16,}", re.I),
        ),
        ("ind_sk_key", re.compile(r"(?<![A-Za-z0-9_])(?:sk|pk|rk)-(?:proj-|ant-|live-|test-|or-|svcacct-)?[A-Za-z0-9_-]{12,}")),
        ("ind_gh_tok", re.compile(r"(?<![A-Za-z0-9_])(?:ghp|gho|ghu|ghs|ghr|github_pat)_[A-Za-z0-9_]{12,}")),
        (
            "ind_vendor_tok",
            re.compile(
                r"(?<![A-Za-z0-9_])(?:hf_[A-Za-z0-9]{12,}|KGAT_[A-Za-z0-9_-]{8,}|AIza[0-9A-Za-z_-]{20,}|"
                r"(?:AKIA|ASIA)[0-9A-Z]{16}|xox[baprs]-[0-9A-Za-z-]{12,})"
            ),
        ),
        ("ind_jwt", re.compile(r"(?<![A-Za-z0-9_])eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}")),
        ("ind_bearer_basic", re.compile(r"(?i)\b(?:bearer|basic)\s+(?!\[REDACTED)[A-Za-z0-9._~+/=-]{8,}")),
        ("ind_url_userinfo", re.compile(r"(?i)[a-z][a-z0-9+.-]*://(?!\[REDACTED)[^/\s:@\"']+(?::[^/\s@\"']+)?@")),
        ("ind_kaggle_path", re.compile(r"(?i)\.kaggle/kaggle\.json")),
        ("ind_alt_worker_state_path", re.compile(r"(?i)alt[-_]worker[-_]state\.json")),
        (
            "ind_alt_worker_token",
            re.compile(
                r"(?i)\b(?:gen2[-_]?alt[-_]?worker[-_]?token|x[-_]rsi[-_]alt[-_]token|alt[-_]?worker[-_]?token)"
                r"[\"']?[ \t]*[:=][ \t]*[\"']?(?!\[REDACTED)[^\"\s,;\]}&'<>]{4,}"
            ),
        ),
        ("ind_host_path", re.compile(r"(?:/home/[A-Za-z0-9._-]+|/Users/[A-Za-z0-9._-]+|/mnt/[A-Za-z0-9._-]+(?:/|$)|/media/[A-Za-z0-9._-]+(?:/|$))")),
        (
            "ind_private_ip",
            re.compile(
                r"(?<![0-9.])(?:10(?:\.\d{1,3}){3}|172\.(?:1[6-9]|2\d|3[01])(?:\.\d{1,3}){2}|192\.168(?:\.\d{1,3}){2})(?![0-9.])"
            ),
        ),
        (
            "ind_mnemonic",
            re.compile(r"(?i)\b(?:mnemonic|seed[ _-]?phrase|wallet[ _-]?seed|recovery[ _-]?phrase)\s*[:=]\s*[\"']?[a-z]{3,12}(?:\s+[a-z]{3,12}){5,}"),
        ),
    )

    # Independent email rule run ONLY on decoded/unescaped views (so JSON '\n@decorator(' is a real newline, never 'n@decorator'!)
    _B_EMAIL_RE = re.compile(
        r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}(?![A-Za-z0-9_-])"
    )
    _B_B64_RE = re.compile(r"(?<![A-Za-z0-9+/_-])[A-Za-z0-9+/_-]{20,}={0,2}(?![A-Za-z0-9+/_=-])")
    _B_SS58_RE = re.compile(r"(?<![1-9A-HJ-NP-Za-km-z])[1-9A-HJ-NP-Za-km-z]{46,50}(?![1-9A-HJ-NP-Za-km-z])")
    # Must-Fix #1: Allow literal backslashes in unescaped views; on utf8_stream only stop at escaped \n / \r!
    _B_AUTH_KV_UNESCAPED_RE = re.compile(
        r"(?i)(?:api_?key|access_?token|secret_?key|private_?key|client_?secret|password|passwd|kaggle_key|wallet_seed|token|secret)[ \t]*[\"']?[ \t]*[:=][ \t]*[\"']?([^\s\"',;}\]]{12,})"
    )
    _B_AUTH_KV_UTF8_RE = re.compile(
        r"(?i)(?:api_?key|access_?token|secret_?key|private_?key|client_?secret|password|passwd|kaggle_key|wallet_seed|token|secret)[ \t]*[\"']?[ \t]*[:=][ \t]*[\"']?((?:(?!(?:\\n|\\r))[^\s\"',;}\]]){12,})"
    )

    def __init__(self, *, deny_list: LaneDenyList | None = None) -> None:
        self.deny_list = deny_list or LaneDenyList()

    @classmethod
    def _ind_check_ss58(cls, cand: str) -> bool:
        val = 0
        for ch in cand:
            i = cls._B_B58_IDX.get(ch)
            if i is None:
                return False
            val = val * 58 + i
        b = val.to_bytes((val.bit_length() + 7) // 8, "big") if val else b""
        lead = 0
        for ch in cand:
            if ch == "1":
                lead += 1
            else:
                break
        full = b"\x00" * lead + b
        if len(full) == 35 and full[0] < 64:
            payload, chk = full[:33], full[33:]
        elif len(full) == 36 and 64 <= full[0] < 128:
            payload, chk = full[:34], full[34:]
        else:
            return False
        return hashlib.blake2b(b"SS58PRE" + payload, digest_size=64).digest()[:2] == chk

    @staticmethod
    def _ind_entropy(s: str) -> float:
        if not s:
            return 0.0
        freq: dict[str, int] = {}
        for ch in s:
            freq[ch] = freq.get(ch, 0) + 1
        n = float(len(s))
        return -sum((c / n) * math.log2(c / n) for c in freq.values())

    @staticmethod
    def _extract_all_strings_and_check_objs(obj: Any, loc: str, findings: list[ScanFinding], out_strings: list[str]) -> None:
        if isinstance(obj, str):
            out_strings.append(obj)
            return
        if isinstance(obj, list):
            for i, elem in enumerate(obj):
                IndependentByteEntropyScanner._extract_all_strings_and_check_objs(
                    elem, f"{loc}[{i}]", findings, out_strings
                )
            return
        if isinstance(obj, dict):
            lk = {str(k).lower(): v for k, v in obj.items()}
            if (
                "username" in lk
                and "key" in lk
                and isinstance(lk["username"], str)
                and isinstance(lk["key"], str)
                and len(lk["key"].strip()) >= 8
                and "[REDACTED" not in lk["key"]
            ):
                findings.append(ScanFinding("scanner_b", "ind_structured_kaggle_cred", "structured_cred_obj", loc))
            for idx, (k, v) in enumerate(obj.items()):
                ks = str(k)
                kl = ks.lower()
                out_strings.append(ks)
                if (
                    kl in IndependentByteEntropyScanner._B_CRED_KEYS
                    or any(kl.endswith(suf) for suf in IndependentByteEntropyScanner._B_CRED_SUFFIXES)
                ) and isinstance(v, (str, dict, list)):
                    findings.append(ScanFinding("scanner_b", "ind_structured_cred_key", "dict_key", f"{loc}.entry[{idx}]"))
                IndependentByteEntropyScanner._extract_all_strings_and_check_objs(
                    v, f"{loc}.entry[{idx}]", findings, out_strings
                )

    def scan_record(self, record: Any, *, root_location: str = "record[0]") -> list[ScanFinding]:
        findings: list[ScanFinding] = []
        try:
            raw_bytes = json.dumps(record, ensure_ascii=False, sort_keys=True).encode("utf-8")
        except (TypeError, ValueError):
            findings.append(ScanFinding("scanner_b", "unserializable_carrier", "json_bytes", root_location))
            return findings

        # 1. Raw byte markers
        for cat, marker in self._B_RAW_MARKERS:
            if marker in raw_bytes:
                findings.append(ScanFinding("scanner_b", cat, "json_bytes", root_location))

        # 2. Extract real unescaped strings (keys + values) AND check structured credential objects
        extracted_strings: list[str] = []
        self._extract_all_strings_and_check_objs(record, root_location, findings, extracted_strings)
        joined_strings = "\n".join(extracted_strings)
        joined_bytes = joined_strings.encode("utf-8", errors="replace")

        # Must-Fix #1: Also scan unescaped strings for raw opaque JSON markers (catches embedded toolResult JSON!)
        for cat, marker in self._B_RAW_MARKERS:
            if marker in joined_bytes and marker not in raw_bytes:
                findings.append(ScanFinding("scanner_b", cat, "unescaped_stream", root_location))
        for s_item in extracted_strings:
            st = s_item.strip()
            if st and ((st.startswith("{") and st.endswith("}")) or (st.startswith("[") and st.endswith("]"))):
                try:
                    emb = strict_json_loads(st)
                    if isinstance(emb, (dict, list)):
                        emb_strs: list[str] = []
                        self._extract_all_strings_and_check_objs(emb, f"{root_location}.embedded", findings, emb_strs)
                except ValueError:
                    pass

        utf8_view = raw_bytes.decode("utf-8", errors="replace")
        views: list[tuple[str, str, bool]] = [
            # (carrier_name, text, run_email_check)
            ("utf8_stream", utf8_view, False),
            ("unescaped_stream", joined_strings, True),
            ("url_decoded_stream", unquote(joined_strings), True),
        ]

        # 3. Independent unpadded + padded Base64 decode probe across extracted strings
        for bm in self._B_B64_RE.finditer(joined_strings):
            tok = bm.group(0)
            if re.fullmatch(r"[0-9a-f]{32,64}", tok):
                continue
            padded = tok + "=" * ((4 - len(tok) % 4) % 4)
            for fn in (base64.b64decode, base64.urlsafe_b64decode):
                try:
                    dec = fn(padded.encode("ascii")).decode("utf-8")
                    if dec and all(ch.isprintable() or ch in "\r\n\t" for ch in dec):
                        views.append(("base64_decoded_view", dec, True))
                        break
                except Exception:
                    continue

        seen: set[tuple[str, str]] = set()
        for carrier_name, view_text, check_email in views:
            for cat, pat in self._B_RULES:
                if (cat, carrier_name) not in seen and pat.search(view_text):
                    seen.add((cat, carrier_name))
                    findings.append(ScanFinding("scanner_b", cat, carrier_name, root_location))

            if check_email and ("ind_email", carrier_name) not in seen:
                if self._B_EMAIL_RE.search(view_text):
                    seen.add(("ind_email", carrier_name))
                    findings.append(ScanFinding("scanner_b", "ind_email", carrier_name, root_location))

            if ("ind_ss58", carrier_name) not in seen:
                for sm in self._B_SS58_RE.finditer(view_text):
                    if self._ind_check_ss58(sm.group(0)):
                        seen.add(("ind_ss58", carrier_name))
                        findings.append(ScanFinding("scanner_b", "ind_ss58", carrier_name, root_location))
                        break

            if ("ind_auth_entropy", carrier_name) not in seen:
                auth_re = self._B_AUTH_KV_UTF8_RE if carrier_name == "utf8_stream" else self._B_AUTH_KV_UNESCAPED_RE
                for am in auth_re.finditer(view_text):
                    val = am.group(1)
                    if "[REDACTED" in val or re.fullmatch(r"(?:job|tc|sess|run|acct|user|ip|k)_[0-9a-f]{8,12}", val):
                        continue
                    if self._ind_entropy(val) >= 3.0 or re.fullmatch(r"[0-9a-fA-F]{24,}", val):
                        seen.add(("ind_auth_entropy", carrier_name))
                        findings.append(ScanFinding("scanner_b", "ind_auth_entropy", carrier_name, root_location))
                        break

            if ("ind_lane_deny", carrier_name) not in seen and self.deny_list.find_hit(view_text):
                seen.add(("ind_lane_deny", carrier_name))
                findings.append(ScanFinding("scanner_b", "ind_lane_deny", carrier_name, root_location))

            if ("ind_local_username", carrier_name) not in seen:
                local_unames = {
                    v.strip()
                    for v in (os.environ.get("USER", ""), os.environ.get("LOGNAME", ""), Path.home().name)
                    if v and len(v.strip()) >= 4 and v.strip().lower() not in {"root", "user", "admin", "test", "ubuntu", "runner", "nobody", "guest"}
                }
                for un in local_unames:
                    if re.search(rf"(?<![A-Za-z0-9_]){re.escape(un)}(?![A-Za-z0-9_])", view_text, re.IGNORECASE):
                        seen.add(("ind_local_username", carrier_name))
                        findings.append(ScanFinding("scanner_b", "ind_local_username", carrier_name, root_location))
                        break

        return findings


# ---------------------------------------------------------------------------
# End-to-End 4-Stage Pipeline & Fail-Closed Quarantine Gate
# ---------------------------------------------------------------------------


def redact_batch(
    records: list[Any],
    *,
    context: ChainRedactionContext,
    mapper: ChainIdMapper | None = None,
) -> dict[str, Any]:
    """Run Steps 0 -> 1 -> 2 -> 3 (truly independent dual scanners) with mandatory ChainRedactionContext."""
    if not isinstance(context, ChainRedactionContext):
        raise TypeError("context must be an explicit ChainRedactionContext (no default global salt)")
    expected_mapper = context.build_mapper()
    if mapper is not None:
        if (
            mapper.lane != context.lane
            or mapper.chain_root != context.chain_root
            or mapper._key != expected_mapper._key
        ):
            raise ValueError(
                f"Cross-lane or mismatched ChainIdMapper rejected: "
                f"mapper=({mapper.lane},{mapper.chain_root}) != context=({context.lane},{context.chain_root})"
            )
        active_mapper = mapper
    else:
        active_mapper = expected_mapper

    active_deny = context.resolve_deny_list()
    scanner_a = RuleStructuredScanner(deny_list=active_deny)
    scanner_b = IndependentByteEntropyScanner(deny_list=active_deny)

    stats: dict[str, int] = {
        "input_records": len(records),
        "dropped_opaque_fields": 0,
        "dropped_metadata_fields": 0,
        "dropped_truncated_lines": 0,
        "pattern_redactions": 0,
        "ss58_redactions": 0,
        "encoded_secret_redactions": 0,
        "entropy_redactions": 0,
        "ip_redactions": 0,
        "path_redactions": 0,
        "deny_list_redactions": 0,
    }
    unknown_carriers: list[dict[str, str]] = []
    parse_errors: list[dict[str, str]] = []
    redacted_records: list[Any] = []

    for idx, rec in enumerate(records):
        loc = f"record[{idx}]"
        if isinstance(rec, str):
            try:
                rec = strict_json_loads(rec)
            except ValueError:
                parse_errors.append({"category": "jsonl_parse_error", "carrier": "raw_line", "location": loc})
                continue
        proj = _project_value(
            rec,
            mapper=active_mapper,
            deny_list=active_deny,
            stats=stats,
            unknown_carriers=unknown_carriers,
            location=loc,
        )
        redacted_records.append(proj)

    scanner_a_findings: list[ScanFinding] = []
    scanner_b_findings: list[ScanFinding] = []
    for idx, rrec in enumerate(redacted_records):
        loc = f"record[{idx}]"
        scanner_a_findings.extend(scanner_a.scan_record(rrec, root_location=loc))
        scanner_b_findings.extend(scanner_b.scan_record(rrec, root_location=loc))

    blocked = bool(unknown_carriers or parse_errors or scanner_a_findings or scanner_b_findings)

    # Must-Fix #6: Quarantine report contains ONLY fixed enum category, fixed carrier, pure numeric location!
    quarantine_events: list[dict[str, str]] = []
    for uc in unknown_carriers:
        quarantine_events.append({"scanner": "step1_projector", **uc})
    for pe in parse_errors:
        quarantine_events.append({"scanner": "step1_parser", **pe})
    for f in scanner_a_findings:
        quarantine_events.append(asdict(f))
    for f in scanner_b_findings:
        quarantine_events.append(asdict(f))

    return {
        "status": "quarantined" if blocked else "passed",
        "lane": context.lane,
        "stats": stats,
        "unknown_carrier_count": len(unknown_carriers),
        "parse_error_count": len(parse_errors),
        "scanner_a_hits": len(scanner_a_findings),
        "scanner_b_hits": len(scanner_b_findings),
        "quarantine_events": quarantine_events,
        "published_records": [] if blocked else redacted_records,
    }


def dry_run_redact_jsonl_sample(
    jsonl_path: Path,
    *,
    context: ChainRedactionContext,
    max_lines: int = 200,
) -> dict[str, Any]:
    """Read-only in-memory redaction dry-run on a real JSONL sample; fails closed on corrupt lines (zero plaintext)."""
    path = Path(jsonl_path)
    records: list[dict[str, Any]] = []
    input_bytes = 0
    input_lines = 0
    bad_line_count = 0
    bad_line_events: list[dict[str, str]] = []
    with path.open("rb") as fh:
        for raw in fh:
            if input_lines >= max_lines:
                break
            input_bytes += len(raw)
            input_lines += 1
            if not raw.strip():
                continue
            try:
                decoded = raw.decode("utf-8")
            except UnicodeDecodeError:
                bad_line_count += 1
                bad_line_events.append(
                    {
                        "scanner": "step1_parser",
                        "category": "jsonl_decode_error",
                        "carrier": "raw_line",
                        "location": f"line[{input_lines}]",
                    }
                )
                continue
            try:
                obj = strict_json_loads(decoded)
            except ValueError:
                bad_line_count += 1
                bad_line_events.append(
                    {
                        "scanner": "step1_parser",
                        "category": "jsonl_parse_error",
                        "carrier": "raw_line",
                        "location": f"line[{input_lines}]",
                    }
                )
                continue
            if not isinstance(obj, dict):
                bad_line_count += 1
                bad_line_events.append(
                    {
                        "scanner": "step1_parser",
                        "category": "jsonl_non_object_line",
                        "carrier": "raw_line",
                        "location": f"line[{input_lines}]",
                    }
                )
                continue
            records.append(obj)

    res = redact_batch(records, context=context)
    total_parse_errors = int(res["parse_error_count"]) + bad_line_count
    blocked = res["status"] != "passed" or bad_line_count > 0
    quarantine_events = [*bad_line_events, *res["quarantine_events"]]
    stats = dict(res["stats"])
    stats["corrupt_jsonl_lines"] = bad_line_count
    return {
        "source_file_name": path.name,
        "status": "quarantined" if blocked else "passed",
        "input_lines": input_lines,
        "input_bytes": input_bytes,
        "parsed_records": len(records),
        "bad_line_count": bad_line_count,
        "parse_error_count": total_parse_errors,
        "stats": stats,
        "unknown_carrier_count": res["unknown_carrier_count"],
        "scanner_a_hits": res["scanner_a_hits"],
        "scanner_b_hits": res["scanner_b_hits"],
        "quarantine_events": quarantine_events,
    }
