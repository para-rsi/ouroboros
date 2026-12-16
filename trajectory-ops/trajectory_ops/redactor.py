"""G2 four-stage hard redaction pipeline + truly independent dual scanners."""
from __future__ import annotations
import base64, hashlib, hmac, json, math, os, re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
from urllib.parse import unquote
from . import common as _c

@dataclass(frozen=True)
class ScanFinding:
    scanner: str
    category: str
    carrier: str
    location: str

class ChainIdMapper:
    _PFX = {"job": ("job", 12), "tool_call": ("tc", 12), "session": ("sess", 12), "run": ("run", 12), "account": ("acct", 10), "user": ("user", 10), "ip": ("ip", 10), "key": ("k", 8)}
    def __init__(self, *, lane: str, lane_salt: str, chain_root: str) -> None:
        if lane not in _c.VALID_LANES or not isinstance(lane_salt, str) or len(lane_salt) < 8 or not isinstance(chain_root, str) or not chain_root.strip():
            raise ValueError("Invalid lane, lane_salt (>=8 chars), or chain_root")
        self.lane, self.chain_root, self._key, self._cache = lane, chain_root, f"{lane}:{lane_salt}:{chain_root}".encode(), {}
    def map_id(self, namespace: str, raw_value: str) -> str:
        if (ck := (namespace, raw_value)) not in self._cache:
            p, n = self._PFX.get(namespace, (namespace[:6], 10))
            self._cache[ck] = f"{p}_{hmac.new(self._key, f'{namespace}:{raw_value}'.encode(), hashlib.sha256).hexdigest()[:n]}"
        return self._cache[ck]
    def short_tag(self, namespace: str, raw_value: str) -> str:
        return hmac.new(self._key, f"{namespace}:{raw_value}".encode(), hashlib.sha256).hexdigest()[:8]

@dataclass(frozen=True)
class ChainRedactionContext:
    lane: str
    lane_salt: str
    chain_root: str
    deny_list_path: Path | None = None
    deny_list: "LaneDenyList | None" = None
    def __post_init__(self) -> None:
        if self.lane not in _c.VALID_LANES or not isinstance(self.lane_salt, str) or len(self.lane_salt) < 8 or not isinstance(self.chain_root, str) or not self.chain_root.strip():
            raise ValueError("Explicit lane, lane_salt (>=8 chars), and chain_root required")
    def build_mapper(self) -> ChainIdMapper:
        return ChainIdMapper(lane=self.lane, lane_salt=self.lane_salt, chain_root=self.chain_root)
    def resolve_deny_list(self) -> "LaneDenyList":
        if self.deny_list is not None:
            if self.deny_list.lane is not None and self.deny_list.lane != self.lane:
                raise ValueError(f"Cross-lane LaneDenyList blocked: {self.deny_list.lane!r} != {self.lane!r}")
            return self.deny_list
        return LaneDenyList.from_file(self.deny_list_path, expected_lane=self.lane)

class LaneDenyList:
    def __init__(self, terms: list[str] | None = None, regexes: list[str] | None = None, *, lane: str | None = None) -> None:
        if lane is not None:
            _c.validate_lane(lane)
        self.lane, self.terms = lane, [t.strip() for t in (terms or []) if t and t.strip()]
        self._pats = [re.compile(re.escape(t), re.I) for t in sorted(self.terms, key=len, reverse=True)] + [re.compile(r, re.I) for r in (regexes or []) if r]
    def with_regexes(self, *regexes: str) -> "LaneDenyList":
        return LaneDenyList(self.terms, [*(p.pattern for p in self._pats[len(self.terms):]), *regexes], lane=self.lane)
    @classmethod
    def from_file(cls, path: Path | None, *, expected_lane: str | None = None) -> "LaneDenyList":
        if path is None:
            return cls(lane=expected_lane)
        if not _c.is_regular_file(p := Path(path)):
            raise FileNotFoundError(f"Per-lane deny list not found or symlink: {p}")
        raw = p.read_text(encoding="utf-8")
        if p.suffix.lower() != ".json":
            return cls(terms=[ln.strip() for ln in raw.splitlines() if ln.strip() and not ln.strip().startswith("#")], lane=expected_lane)
        doc = _c.strict_json_loads(raw)
        if isinstance(doc, list):
            return cls(terms=[str(x) for x in doc], lane=expected_lane)
        if not isinstance(doc, dict):
            raise ValueError(f"Invalid JSON deny list format in {p}")
        fl = _c.validate_lane(str(doc["lane"])) if doc.get("lane") is not None else None
        if (fl is not None and expected_lane is not None and fl != expected_lane) or (fl is None and doc.get("schema") == "rule0-lane-config-v1"):
            raise ValueError(f"Cross-lane or missing-lane deny list rejected: {p}")
        return cls(terms=[str(x) for k in ("terms", "aliases", "dataset_fingerprints") for x in (doc.get(k) or [])], regexes=[str(x) for x in (doc.get("regexes") or [])], lane=fl or expected_lane)
    def redact(self, text: str) -> tuple[str, int]:
        def _sub(s: str) -> tuple[str, int]:
            h = 0
            for p in self._pats:
                s, n = p.subn("[REDACTED_LANE_TERM]", s)
                h += n
            return s, h
        out, hits = _sub(text)
        if "%" in out and self.find_hit(unquote(out)):
            out, n2 = _sub(unquote(out))
            hits += n2
        return out, hits
    def find_hit(self, text: str) -> bool:
        return any(p.search(text) for p in self._pats)

_B58 = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"
_B58_MAP, _SS58_RE = {c: i for i, c in enumerate(_B58)}, re.compile(r"(?<![1-9A-HJ-NP-Za-km-z])[1-9A-HJ-NP-Za-km-z]{46,50}(?![1-9A-HJ-NP-Za-km-z])")

def is_valid_ss58_address(candidate: str) -> bool:
    num = 0
    for ch in candidate:
        if (idx := _B58_MAP.get(ch)) is None:
            return False
        num = num * 58 + idx
    raw = b"\x00" * (len(candidate) - len(candidate.lstrip("1"))) + (num.to_bytes((num.bit_length() + 7) // 8, "big") if num else b"")
    return ((len(raw) == 35 and raw[0] < 64) or (len(raw) == 36 and 64 <= raw[0] < 128)) and hashlib.blake2b(b"SS58PRE" + raw[:-2], digest_size=64).digest()[:2] == raw[-2:]

def make_synthetic_ss58(pubkey_32: bytes, prefix: int = 42) -> str:
    if len(pubkey_32) != 32 or not (0 <= prefix < 64):
        raise ValueError("pubkey_32 must be 32 bytes and prefix in 0..63")
    body = bytes([prefix]) + pubkey_32
    payload = body + hashlib.blake2b(b"SS58PRE" + body, digest_size=64).digest()[:2]
    num, chars = int.from_bytes(payload, "big"), []
    while num > 0:
        num, rem = divmod(num, 58)
        chars.append(_B58[rem])
    return "1" * (len(payload) - len(payload.lstrip(b"\x00"))) + "".join(reversed(chars))

OPAQUE_DROP_KEYS = frozenset({"thinkingsignature", "thinking_signature", "encrypted_content", "encryptedcontent", "signature", "image_url", "image_data", "base64_image", "binary_data", "raw_bytes"})
METADATA_DROP_KEYS = frozenset({"creator_user_id", "creator_account_id", "account_scoped", "cwd", "runtime_workspace_roots", "cookie", "cookies", "set-cookie", "set_cookie", "authorization", "x-api-key", "x_api_key", "x-rsi-alt-token", "x_rsi_alt_token", "gen2_alt_worker_token", "gen2-alt-worker-token", "alt_worker_token", "alt-worker-token", "api_key", "apikey", "access_token", "refresh_token", "id_token", "auth_token", "client_secret", "private_key", "secret_key", "password", "passwd", "mnemonic", "seed_phrase", "wallet_seed", "kaggle_key", "kaggle_username", "service_env_file", "judge_env_file", "accounts_file", "env", "environment", "credentials", "credential"})
GENERIC_SECRET_VALUE_KEYS = frozenset({"token", "secret", "bearer", "auth"})
SECRET_KEY_SUFFIXES = ("_token", "-token", "_tokens", "-tokens", "_secret", "-secret", "_secrets", "-secrets", "_api_key", "-api-key", "_apikey", "_private_key", "-private-key", "_secret_key", "-secret-key", "_access_key", "-access-key", "_password", "-password", "_passwd", "_credential", "_credentials", "_cookie", "_cookies", "_wallet_seed", "_mnemonic")
SESSION_ID_FIELDS = frozenset({"session_id", "sessionid", "resumed_session_id", "parent_session_id", "parentsessionid", "root_session_id", "child_session_id"})
ALLOWED_CONTENT_BLOCK_TYPES = frozenset({"text", "Text", "thinking", "toolCall", "tool_use", "tool_result", "output_text", "input_text", "reasoning", "summary_text"})
OPAQUE_CONTENT_BLOCK_TYPES = frozenset({"image", "image_url", "input_image", "audio", "video", "binary", "file_attachment"})
PROVEN_HASH_FIELDS = frozenset({"sha256", "entry_sha256", "artifact_sha", "artifact_sha256", "prediction_sha", "submission_sha256", "surface_sha256", "source_judge_digest", "ruler_id", "wheel_sha256", "verified_wheel_sha256", "source_commit", "git_commit", "commit", "commit_sha", "image_id", "eval_id", "expected_host_commit", "content_sha256"})
PROVEN_HASH_VALUE_RE, RECENT_EVENT_WHITELIST_KEYS = re.compile(r"^(?:e-|sha256:|ruler-v\d+-)?[0-9a-fA-F]{7,64}$"), frozenset({"type", "toolName", "tool_name", "name", "status", "turn", "turns", "timestamp", "ts", "role", "exit_code"})
_BOUNDED_SECRET_PATTERNS = tuple((n, re.compile(p), r) for n, p, r in (
    ("pem_private_key", r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----", "[REDACTED_PRIVATE_KEY]"),
    ("data_uri_media", r"(?i)data:(?:image|audio|video|application/octet-stream)/[a-z0-9.+-]+;base64,[A-Za-z0-9+/=\s]{16,}", "[REDACTED_MEDIA_DATA_URI]"),
    ("bearer_or_basic_auth", r"(?i)\b(bearer|basic)\s+(?!\[REDACTED)[A-Za-z0-9._~+/=-]{8,}", r"\1 [REDACTED_TOKEN]"),
    ("url_userinfo", r"(?i)([a-z][a-z0-9+.-]*://)(?!\[REDACTED)[^/\s:@\"']+(?::[^/\s@\"']+)?@", r"\1[REDACTED_USERINFO]@"),
    ("openai_or_anthropic_key", r"(?<![A-Za-z0-9_])(?:sk|pk|rk)-(?:proj-|ant-|live-|test-|or-|svcacct-)?[A-Za-z0-9_-]{12,}", "[REDACTED_API_KEY]"),
    ("github_token", r"(?<![A-Za-z0-9_])(?:ghp|gho|ghu|ghs|ghr|github_pat)_[A-Za-z0-9_]{12,}", "[REDACTED_GH_TOKEN]"),
    ("hf_or_vendor_token", r"(?<![A-Za-z0-9_])(?:hf_[A-Za-z0-9]{12,}|KGAT_[A-Za-z0-9_-]{8,}|AIza[0-9A-Za-z_-]{20,}|(?:AKIA|ASIA)[0-9A-Z]{16}|xox[baprs]-[0-9A-Za-z-]{12,})", "[REDACTED_VENDOR_TOKEN]"),
    ("jwt_token", r"(?<![A-Za-z0-9_])eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}", "[REDACTED_JWT]"),
    ("kaggle_json_path", r"(?i)\.kaggle/kaggle\.json", "[REDACTED_KAGGLE_CRED_PATH]"),
    ("alt_worker_token", r"(?i)(\b(?:gen2[-_]?alt[-_]?worker[-_]?token|x[-_]rsi[-_]alt[-_]token|alt[-_]?worker[-_]?token)[\"']?[ \t]*[:=][ \t]*[\"']?)(?!\[REDACTED)[^\"\s,;\]}&'<>]{4,}", r"\1[REDACTED_ALT_TOKEN]"),
    ("alt_worker_state_path", r"(?i)alt[-_]worker[-_]state\.json", "[REDACTED_ALT_STATE_PATH]"),
    ("mnemonic_phrase", r"(?i)(\b(?:(?:coldkey|hotkey|wallet)[ _-]?)?(?:mnemonic|seed[ _-]?phrase|wallet[ _-]?seed|recovery[ _-]?phrase)\s*[:=\s]\s*[\"']?)[a-z]{3,12}(?:\s+[a-z]{3,12}){5,}", r"\1[REDACTED_MNEMONIC]"),
    ("email_address", r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}(?![A-Za-z0-9_-])", "[REDACTED_EMAIL]"),
))
_PRIVATE_IP_RE = re.compile(r"(?<![0-9.])(?:10(?:\.\d{1,3}){3}|172\.(?:1[6-9]|2\d|3[01])(?:\.\d{1,3}){2}|192\.168(?:\.\d{1,3}){2})(?![0-9.])")
_HOST_PATH_RE = re.compile(r"(?:/home/[A-Za-z0-9._-]+(?:/[^\s\"'`,;)}\]]*)?|/Users/[A-Za-z0-9._-]+(?:/[^\s\"'`,;)}\]]*)?|/mnt/[A-Za-z0-9._-]+(?:/[^\s\"'`,;)}\]]*)?|/media/[A-Za-z0-9._-]+(?:/[^\s\"'`,;)}\]]*)?)")
_AUTH_ENTROPY_RE = re.compile(r"(?i)((?:api_?key|access_?token|secret_?key|private_?key|client_?secret|password|passwd|kaggle_key|wallet_seed|token|secret)[\"']?[ \t]*[:=][ \t]*[\"']?)([^\s\"',;}\]]{12,})")
_B64_RE = re.compile(r"(?<![A-Za-z0-9+/_-])[A-Za-z0-9+/_-]{20,}={0,2}(?![A-Za-z0-9+/_=-])")
_DECODED_HINTS_RE = re.compile(r'(?i)(?:sk-|ghp_|hf_|KGAT_|AIza|AKIA|bearer\s|private key|password|api_key|kaggle|alt[-_]worker[-_]state|"username"|"key"|token|secret|@|172\.|192\.168\.|/home/|/mnt/)')
_MAPPED_ID_RE = re.compile(r"^(?:job|tc|sess|run|acct|user|ip|k)_[0-9a-f]{8,12}$")
_RAW_OPAQUE_MARKERS = ('"thinkingSignature"', '"thinking_signature"', '"encrypted_content"', '"creator_user_id"', '"creator_account_id"', '"runtime_workspace_roots"', '"recent_log_lines"')
_GENERIC_USERS = frozenset({"root", "admin", "user", "ubuntu", "debian", "nobody", "runner", "worker", "agent", "develop", "work"})

def _host_usernames() -> tuple[str, ...]:
    return tuple(sorted(u for u in ({os.environ.get(k, "").strip() for k in ("USER", "LOGNAME")} | {Path.home().name}) if len(u) >= 4 and u.lower() not in _GENERIC_USERS))
def shannon_entropy(s: str) -> float:
    return 0.0 if not s else -sum((s.count(c) / len(s)) * math.log2(s.count(c) / len(s)) for c in set(s))
def _is_high_entropy(val: str) -> bool:
    return "[REDACTED" not in val and not _MAPPED_ID_RE.fullmatch(val) and (shannon_entropy(val) >= 3.0 or bool(re.fullmatch(r"[0-9a-fA-F]{24,}", val)))
def _is_kaggle_cred(obj: dict[str, Any]) -> bool:
    lk = {str(k).lower(): v for k, v in obj.items()}
    return isinstance(lk.get("username"), str) and isinstance(lk.get("key"), str) and len(lk["key"].strip()) >= 8 and "[REDACTED" not in lk["key"]
def _safe_json(s: str) -> Any:
    try:
        return _c.strict_json_loads(s)
    except ValueError:
        return None

def _try_b64_utf8(tok: str) -> str | None:
    if re.fullmatch(r"[0-9a-fA-F]{24,64}", tok):
        return None
    pad = (tok + "=" * ((4 - len(tok) % 4) % 4)).encode("ascii")
    for fn in (base64.b64decode, base64.urlsafe_b64decode):
        try:
            if (dec := fn(pad).decode("utf-8")) and all(c.isprintable() or c in "\r\n\t" for c in dec):
                return dec
        except Exception:
            continue
    return None

def redact_string(text: str, *, mapper: ChainIdMapper, deny_list: LaneDenyList, stats: dict[str, int], field_name: str | None = None) -> str:
    if field_name and field_name.lower() in PROVEN_HASH_FIELDS and PROVEN_HASH_VALUE_RE.fullmatch(text.strip()):
        return text
    out = text
    for _, pat, rep in _BOUNDED_SECRET_PATTERNS:
        out, n = pat.subn(rep, out)
        stats["pattern_redactions"] += n
    for pat, rep, sk in ((_PRIVATE_IP_RE, lambda m: mapper.map_id("ip", m.group(0)), "ip_redactions"), (_HOST_PATH_RE, "[REDACTED_HOST_PATH]", "path_redactions"), *((re.compile(rf"(?<![A-Za-z0-9_]){re.escape(u)}(?![A-Za-z0-9_])", re.I), mapper.map_id("user", u), "path_redactions") for u in _host_usernames())):
        out, n = pat.subn(rep, out)
        stats[sk] += n
    out = _SS58_RE.sub(lambda m: (stats.__setitem__("ss58_redactions", stats["ss58_redactions"] + 1) or "[REDACTED_SS58]") if is_valid_ss58_address(m.group(0)) else m.group(0), out)
    out = _AUTH_ENTROPY_RE.sub(lambda m: (stats.__setitem__("entropy_redactions", stats["entropy_redactions"] + 1) or f"{m.group(1)}[REDACTED_ENTROPY]") if _is_high_entropy(m.group(2)) else m.group(0), out)
    out = _B64_RE.sub(lambda m: (stats.__setitem__("encoded_secret_redactions", stats["encoded_secret_redactions"] + 1) or "[REDACTED_ENCODED_SECRET]") if (d := _try_b64_utf8(m.group(0))) and (_DECODED_HINTS_RE.search(d) or deny_list.find_hit(d)) else m.group(0), out)
    for mk in _RAW_OPAQUE_MARKERS:
        out = out.replace(mk, "[REDACTED_OPAQUE_MARKER]")
    out, n = deny_list.redact(out)
    stats["deny_list_redactions"] += n
    return out

def _put_unique(out: dict[str, Any], k: str, v: Any) -> None:
    if k in out:
        i = 2
        while f"{k}#{i}" in out:
            i += 1
        k = f"{k}#{i}"
    out[k] = v

def _project(value: Any, loc: str, mapper: ChainIdMapper, deny: LaneDenyList, stats: dict[str, int], unknown: list[dict[str, str]], fn: str | None = None, depth: int = 0) -> Any:
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, (bytes, bytearray, memoryview)):
        unknown.append({"category": "binary_bytes_carrier", "carrier": "binary_object", "location": loc})
        return "[BLOCKED_BINARY]"
    if isinstance(value, str):
        if depth < 3 and len(st := value.strip()) >= 2 and st[0] + st[-1] in ("{}", "[]") and isinstance(parsed := _safe_json(st), (dict, list)):
            return json.dumps(_project(parsed, f"{loc}.embedded", mapper, deny, stats, unknown, None, depth + 1), ensure_ascii=False, sort_keys=True)
        if "recent_log_lines:" in value:
            hdr, tail = value.split("recent_log_lines:", 1)
            value = hdr + "parsed_recent_events:\n" + "\n".join(json.dumps({k: _project(v, "recent", mapper, deny, stats, unknown, k) for k, v in ev.items() if k in RECENT_EVENT_WHITELIST_KEYS}, ensure_ascii=False) for ln in tail.splitlines() if ln.strip().startswith("{") and isinstance(ev := _safe_json(ln.strip()), dict))
        return redact_string(value, mapper=mapper, deny_list=deny, stats=stats, field_name=fn)
    if isinstance(value, list):
        return [_project(e, f"{loc}[{i}]", mapper, deny, stats, unknown, fn, depth) for i, e in enumerate(value)]
    if not isinstance(value, dict):
        unknown.append({"category": "unsupported_python_type", "carrier": "python_object", "location": loc})
        return "[BLOCKED_UNKNOWN_TYPE]"
    out, is_kc, is_tc, is_sh = {}, _is_kaggle_cred(value), value.get("type") in ("toolCall", "tool_use"), value.get("type") in ("session", "session_meta")
    for i, (k, v) in enumerate(value.items()):
        cloc, ks = f"{loc}.entry[{i}]", str(k)
        kl = ks.lower()
        if kl in OPAQUE_DROP_KEYS:
            stats["dropped_opaque_fields"] += 1
        elif kl in METADATA_DROP_KEYS or (is_kc and kl == "key") or (isinstance(v, (str, dict, list)) and (kl in GENERIC_SECRET_VALUE_KEYS or (kl not in PROVEN_HASH_FIELDS and kl.endswith(SECRET_KEY_SUFFIXES)))):
            stats["dropped_metadata_fields"] += 1
        elif kl == "recent_log_lines":
            if isinstance(v, list):
                kept = [{ek: _project(evv, f"{cloc}[{ri}].{ek}", mapper, deny, stats, unknown, ek) for ek, evv in ev.items() if ek in RECENT_EVENT_WHITELIST_KEYS} for ri, rl in enumerate(v) if isinstance(rl, str) and isinstance(ev := _safe_json(rl.strip()), dict)]
                stats["dropped_truncated_lines"] += len(v) - len(kept)
                _put_unique(out, "parsed_recent_events", kept)
            else:
                stats["dropped_truncated_lines"] += 1
        elif kl in ("stderr", "stderr_tail", "stderr_log") and isinstance(v, str):
            lns = v.splitlines()[:-1] if (v.splitlines() and not v.endswith(("\n", "\r"))) else v.splitlines()
            _put_unique(out, ks, "\n".join(redact_string(ln, mapper=mapper, deny_list=deny, stats=stats) for ln in lns if not ln.lstrip().startswith(("...", "…"))))
        elif isinstance(v, str) and v and (ns := "job" if kl == "job_id" else "tool_call" if kl in ("toolcallid", "tool_call_id") or (kl == "id" and is_tc) else "session" if kl in SESSION_ID_FIELDS or (kl == "id" and is_sh) else "run" if kl in ("run_id", "prior_run_id") else "account" if kl in ("account", "account_name", "username", "user") else None):
            _put_unique(out, ks, mapper.map_id(ns, v))
        elif kl == "content" and isinstance(v, list):
            c_out = []
            for bi, blk in enumerate(v):
                if isinstance(blk, dict) and str(blk.get("type") or "") in OPAQUE_CONTENT_BLOCK_TYPES:
                    stats["dropped_opaque_fields"] += 1
                elif isinstance(blk, dict) and blk.get("type") is not None and str(blk["type"]) not in ALLOWED_CONTENT_BLOCK_TYPES:
                    unknown.append({"category": "unknown_content_block_type", "carrier": "content_block", "location": f"{cloc}[{bi}]"})
                else:
                    c_out.append(_project(blk, f"{cloc}[{bi}]", mapper, deny, stats, unknown))
            _put_unique(out, ks, c_out)
        else:
            rk = redact_string(ks, mapper=mapper, deny_list=deny, stats=stats)
            if rk != ks:
                tag = mapper.short_tag("key", ks)
                rk = f"{rk[:-1]}_{tag}]" if rk.startswith("[REDACTED") and rk.endswith("]") else f"{rk}_{tag}"
            _put_unique(out, rk, _project(v, cloc, mapper, deny, stats, unknown, ks))
    return out

class RuleStructuredScanner:
    def __init__(self, *, deny_list: LaneDenyList | None = None) -> None:
        self.deny_list = deny_list or LaneDenyList()
    def scan_record(self, record: Any, *, root_location: str = "record[0]") -> list[ScanFinding]:
        out: list[ScanFinding] = []
        self._walk(record, root_location, out, None)
        return out
    def _walk(self, val: Any, loc: str, out: list[ScanFinding], fn: str | None) -> None:
        if val is None or isinstance(val, (bool, int, float)):
            return
        if isinstance(val, (bytes, bytearray, memoryview)):
            out.append(ScanFinding("scanner_a", "unknown_binary_carrier", "binary_object", loc))
        elif isinstance(val, dict):
            out.extend([ScanFinding("scanner_a", "structured_kaggle_cred", "structured_cred_obj", loc)] if _is_kaggle_cred(val) else [])
            for i, (k, v) in enumerate(val.items()):
                ks, cloc = str(k), f"{loc}.entry[{i}]"
                kl = ks.lower()
                if cat := ("forbidden_opaque_key" if kl in OPAQUE_DROP_KEYS else "forbidden_metadata_key" if kl in METADATA_DROP_KEYS else "forbidden_generic_secret_key" if kl in GENERIC_SECRET_VALUE_KEYS and isinstance(v, (str, dict, list)) else "forbidden_secret_suffix_key" if kl not in PROVEN_HASH_FIELDS and kl.endswith(SECRET_KEY_SUFFIXES) and isinstance(v, (str, dict, list)) else "forbidden_raw_recent_log_lines" if kl == "recent_log_lines" else None):
                    out.append(ScanFinding("scanner_a", cat, "dict_key", cloc))
                self._scan_text(ks, cloc, out, "dict_key", None)
                self._walk(v, cloc, out, ks)
        elif isinstance(val, list):
            for i, e in enumerate(val):
                self._walk(e, f"{loc}[{i}]", out, fn)
        elif isinstance(val, str):
            self._scan_text(val, loc, out, "string_value", fn)
        else:
            out.append(ScanFinding("scanner_a", "unknown_object_carrier", "python_object", loc))
    def _scan_text(self, text: str, loc: str, out: list[ScanFinding], carrier: str, fn: str | None) -> None:
        if fn and fn.lower() in PROVEN_HASH_FIELDS and PROVEN_HASH_VALUE_RE.fullmatch(text.strip()):
            return
        out.extend(ScanFinding("scanner_a", c, carrier, loc) for c, p, _ in _BOUNDED_SECRET_PATTERNS if any("[REDACTED" not in m.group(0) for m in p.finditer(text)))
        checks = (("bittensor_ss58", any(is_valid_ss58_address(m.group(0)) for m in _SS58_RE.finditer(text))), ("encoded_base64_secret", any((d := _try_b64_utf8(m.group(0))) and (_DECODED_HINTS_RE.search(d) or self.deny_list.find_hit(d)) for m in _B64_RE.finditer(text))), ("private_ip", bool(_PRIVATE_IP_RE.search(text))), ("host_absolute_path", bool(_HOST_PATH_RE.search(text))), ("local_host_username", any(re.search(rf"(?<![A-Za-z0-9_]){re.escape(u)}(?![A-Za-z0-9_])", text, re.I) for u in _host_usernames())), ("auth_high_entropy", any(_is_high_entropy(m.group(2)) for m in _AUTH_ENTROPY_RE.finditer(text))), ("lane_deny_list", self.deny_list.find_hit(text)), ("embedded_opaque_json_marker", any(mk in text for mk in _RAW_OPAQUE_MARKERS)))
        out.extend(ScanFinding("scanner_a", c, carrier, loc) for c, hit in checks if hit)
        if len(st := text.strip()) >= 2 and st[0] + st[-1] in ("{}", "[]") and isinstance(emb := _safe_json(st), (dict, list)):
            self._walk(emb, f"{loc}.embedded", out, None)

class IndependentByteEntropyScanner:
    """Scanner B: Self-contained independent scanner (zero shared regexes/validators with Scanner A)."""
    _B58_I = {c: i for i, c in enumerate("123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz")}
    _MK = (("surviving_thinking_signature", b'"thinkingSignature"'), ("surviving_thinking_signature_snake", b'"thinking_signature"'), ("surviving_encrypted_content", b'"encrypted_content"'), ("surviving_creator_user_id", b'"creator_user_id"'), ("surviving_creator_account_id", b'"creator_account_id"'), ("surviving_runtime_workspace_roots", b'"runtime_workspace_roots"'), ("surviving_recent_log_lines", b'"recent_log_lines"'), ("surviving_pem_header", b"PRIVATE KEY-----"))
    _CK = frozenset({"api_key", "apikey", "token", "secret", "password", "passwd", "authorization", "cookie", "kaggle_key", "private_key", "x-rsi-alt-token", "x_rsi_alt_token", "gen2_alt_worker_token", "gen2-alt-worker-token", "alt_worker_token", "alt-worker-token"})
    _R = tuple((n, re.compile(p)) for n, p in (
        ("ind_data_media_b64", r"(?i)data:(?:image|audio|video|application/octet-stream)/[a-z0-9.+-]+;base64,[A-Za-z0-9+/=\s]{16,}"),
        ("ind_sk_key", r"(?<![A-Za-z0-9_])(?:sk|pk|rk)-(?:proj-|ant-|live-|test-|or-|svcacct-)?[A-Za-z0-9_-]{12,}"),
        ("ind_gh_tok", r"(?<![A-Za-z0-9_])(?:ghp|gho|ghu|ghs|ghr|github_pat)_[A-Za-z0-9_]{12,}"),
        ("ind_vendor_tok", r"(?<![A-Za-z0-9_])(?:hf_[A-Za-z0-9]{12,}|KGAT_[A-Za-z0-9_-]{8,}|AIza[0-9A-Za-z_-]{20,}|(?:AKIA|ASIA)[0-9A-Z]{16}|xox[baprs]-[0-9A-Za-z-]{12,})"),
        ("ind_jwt", r"(?<![A-Za-z0-9_])eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}"),
        ("ind_bearer_basic", r"(?i)\b(?:bearer|basic)\s+(?!\[REDACTED)[A-Za-z0-9._~+/=-]{8,}"),
        ("ind_url_userinfo", r"(?i)[a-z][a-z0-9+.-]*://(?!\[REDACTED)[^/\s:@\"']+(?::[^/\s@\"']+)?@"),
        ("ind_kaggle_path", r"(?i)\.kaggle/kaggle\.json"),
        ("ind_alt_worker_state_path", r"(?i)alt[-_]worker[-_]state\.json"),
        ("ind_alt_worker_token", r"(?i)\b(?:gen2[-_]?alt[-_]?worker[-_]?token|x[-_]rsi[-_]alt[-_]token|alt[-_]?worker[-_]?token)[\"']?[ \t]*[:=][ \t]*[\"']?(?!\[REDACTED)[^\"\s,;\]}&'<>]{4,}"),
        ("ind_host_path", r"(?:/home/[A-Za-z0-9._-]+|/Users/[A-Za-z0-9._-]+|/mnt/[A-Za-z0-9._-]+(?:/|$)|/media/[A-Za-z0-9._-]+(?:/|$))"),
        ("ind_private_ip", r"(?<![0-9.])(?:10(?:\.\d{1,3}){3}|172\.(?:1[6-9]|2\d|3[01])(?:\.\d{1,3}){2}|192\.168(?:\.\d{1,3}){2})(?![0-9.])"),
        ("ind_mnemonic", r"(?i)\b(?:mnemonic|seed[ _-]?phrase|wallet[ _-]?seed|recovery[ _-]?phrase)\s*[:=]\s*[\"']?[a-z]{3,12}(?:\s+[a-z]{3,12}){5,}"),
    ))
    _EM, _B64, _SS = re.compile(r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}(?![A-Za-z0-9_-])"), re.compile(r"(?<![A-Za-z0-9+/_-])[A-Za-z0-9+/_-]{20,}={0,2}(?![A-Za-z0-9+/_=-])"), re.compile(r"(?<![1-9A-HJ-NP-Za-km-z])[1-9A-HJ-NP-Za-km-z]{46,50}(?![1-9A-HJ-NP-Za-km-z])")
    _AKV = re.compile(r"(?i)(?:api_?key|access_?token|secret_?key|private_?key|client_?secret|password|passwd|kaggle_key|wallet_seed|token|secret)[ \t]*[\"']?[ \t]*[:=][ \t]*[\"']?([^\s\"',;}\]]{12,})")
    def __init__(self, *, deny_list: LaneDenyList | None = None) -> None:
        self.deny_list = deny_list or LaneDenyList()
    @classmethod
    def _ss58_ok(cls, cand: str) -> bool:
        v = 0
        for ch in cand:
            if (i := cls._B58_I.get(ch)) is None:
                return False
            v = v * 58 + i
        f = b"\x00" * (len(cand) - len(cand.lstrip("1"))) + (v.to_bytes((v.bit_length() + 7) // 8, "big") if v else b"")
        return ((len(f) == 35 and f[0] < 64) or (len(f) == 36 and 64 <= f[0] < 128)) and hashlib.blake2b(b"SS58PRE" + f[:-2], digest_size=64).digest()[:2] == f[-2:]
    @classmethod
    def _extract(cls, obj: Any, loc: str, out: list[ScanFinding], strs: list[str]) -> None:
        if isinstance(obj, str):
            strs.append(obj)
        elif isinstance(obj, list):
            for i, e in enumerate(obj):
                cls._extract(e, f"{loc}[{i}]", out, strs)
        elif isinstance(obj, dict):
            lk = {str(k).lower(): v for k, v in obj.items()}
            if isinstance(lk.get("username"), str) and isinstance(lk.get("key"), str) and len(lk["key"].strip()) >= 8 and "[REDACTED" not in lk["key"]:
                out.append(ScanFinding("scanner_b", "ind_structured_kaggle_cred", "structured_cred_obj", loc))
            for i, (k, v) in enumerate(obj.items()):
                strs.append(ks := str(k))
                if (ks.lower() in cls._CK or ks.lower().endswith(SECRET_KEY_SUFFIXES)) and isinstance(v, (str, dict, list)):
                    out.append(ScanFinding("scanner_b", "ind_structured_cred_key", "dict_key", f"{loc}.entry[{i}]"))
                cls._extract(v, f"{loc}.entry[{i}]", out, strs)
    def scan_record(self, record: Any, *, root_location: str = "record[0]") -> list[ScanFinding]:
        out, strs = [], []
        try:
            raw_b = json.dumps(record, ensure_ascii=False, sort_keys=True).encode("utf-8")
        except (TypeError, ValueError):
            return [ScanFinding("scanner_b", "unserializable_carrier", "json_bytes", root_location)]
        self._extract(record, root_location, out, strs)
        joined = "\n".join(strs)
        out.extend(ScanFinding("scanner_b", c, "json_bytes", root_location) for c, m in self._MK if m in raw_b or m.decode("utf-8") in joined)
        views = [("utf8_stream", raw_b.decode("utf-8", errors="replace"), False), ("unescaped_stream", joined, True), ("url_decoded_stream", unquote(joined), True)]
        for bm in self._B64.finditer(joined):
            if not re.fullmatch(r"[0-9a-f]{32,64}", tok := bm.group(0)):
                pad = (tok + "=" * ((4 - len(tok) % 4) % 4)).encode("ascii")
                for fn in (base64.b64decode, base64.urlsafe_b64decode):
                    try:
                        if (dec := fn(pad).decode("utf-8")) and all(c.isprintable() or c in "\r\n\t" for c in dec):
                            views.append(("base64_decoded_view", dec, True))
                            break
                    except Exception:
                        continue
        unames, seen = _host_usernames(), set()
        for carrier, vt, chk_em in views:
            for cat in [c for c, p in self._R if p.search(vt)] + [cat for cond, cat in ((chk_em and bool(self._EM.search(vt)), "ind_email"), (any(self._ss58_ok(m.group(0)) for m in self._SS.finditer(vt)), "ind_ss58"), (any(_is_high_entropy(m.group(1)) for m in self._AKV.finditer(vt)), "ind_auth_entropy"), (self.deny_list.find_hit(vt), "ind_lane_deny"), (any(re.search(rf"(?<![A-Za-z0-9_]){re.escape(u)}(?![A-Za-z0-9_])", vt, re.I) for u in unames), "ind_local_username")) if cond]:
                if (cat, carrier) not in seen:
                    seen.add((cat, carrier))
                    out.append(ScanFinding("scanner_b", cat, carrier, root_location))
        return out

def redact_batch(records: list[Any], *, context: ChainRedactionContext, mapper: ChainIdMapper | None = None) -> dict[str, Any]:
    if not isinstance(context, ChainRedactionContext):
        raise TypeError("context must be an explicit ChainRedactionContext")
    exp = context.build_mapper()
    if mapper is not None and (mapper.lane != context.lane or mapper.chain_root != context.chain_root or mapper._key != exp._key):
        raise ValueError("Cross-lane or mismatched ChainIdMapper rejected")
    am, ad = mapper or exp, context.resolve_deny_list()
    stats = {**dict.fromkeys(("dropped_opaque_fields", "dropped_metadata_fields", "dropped_truncated_lines", "pattern_redactions", "ss58_redactions", "encoded_secret_redactions", "entropy_redactions", "ip_redactions", "path_redactions", "deny_list_redactions"), 0), "input_records": len(records)}
    unknown, perrs, redacted = [], [], []
    for i, rec in enumerate(records):
        loc = f"record[{i}]"
        if isinstance(rec, str):
            try:
                rec = _c.strict_json_loads(rec)
            except ValueError:
                perrs.append({"category": "jsonl_parse_error", "carrier": "raw_line", "location": loc})
                continue
        redacted.append(_project(rec, loc, am, ad, stats, unknown))
    sa, sb = RuleStructuredScanner(deny_list=ad), IndependentByteEntropyScanner(deny_list=ad)
    fa, fb = [f for i, r in enumerate(redacted) for f in sa.scan_record(r, root_location=f"record[{i}]")], [f for i, r in enumerate(redacted) for f in sb.scan_record(r, root_location=f"record[{i}]")]
    blocked = bool(unknown or perrs or fa or fb)
    return {"status": "quarantined" if blocked else "passed", "lane": context.lane, "stats": stats, "unknown_carrier_count": len(unknown), "parse_error_count": len(perrs), "scanner_a_hits": len(fa), "scanner_b_hits": len(fb), "quarantine_events": [*({"scanner": "step1_projector", **u} for u in unknown), *({"scanner": "step1_parser", **p} for p in perrs), *(asdict(f) for f in fa), *(asdict(f) for f in fb)], "published_records": [] if blocked else redacted}

def dry_run_redact_jsonl_sample(jsonl_path: Path, *, context: ChainRedactionContext, max_lines: int = 200) -> dict[str, Any]:
    path, recs, in_b, in_l, bad, bev = Path(jsonl_path), [], 0, 0, 0, []
    with path.open("rb") as fh:
        for raw in fh:
            if in_l >= max_lines:
                break
            in_b, in_l = in_b + len(raw), in_l + 1
            if not raw.strip():
                continue
            try:
                if not isinstance(obj := _c.strict_json_loads(raw.decode("utf-8")), dict):
                    raise ValueError("jsonl_non_object_line")
                recs.append(obj)
            except (UnicodeDecodeError, ValueError) as exc:
                bad += 1
                bev.append({"scanner": "step1_parser", "category": "jsonl_decode_error" if isinstance(exc, UnicodeDecodeError) else ("jsonl_non_object_line" if "non_object" in str(exc) else "jsonl_parse_error"), "carrier": "raw_line", "location": f"line[{in_l}]"})
    res = redact_batch(recs, context=context)
    return {"source_file_name": path.name, "status": "quarantined" if (res["status"] != "passed" or bad > 0) else "passed", "input_lines": in_l, "input_bytes": in_b, "parsed_records": len(recs), "bad_line_count": bad, "parse_error_count": int(res["parse_error_count"]) + bad, "stats": {**res["stats"], "corrupt_jsonl_lines": bad}, "unknown_carrier_count": res["unknown_carrier_count"], "scanner_a_hits": res["scanner_a_hits"], "scanner_b_hits": res["scanner_b_hits"], "quarantine_events": [*bev, *res["quarantine_events"]]}
