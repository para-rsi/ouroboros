#!/usr/bin/env python3
"""Read-only pre-deadline Kaggle final selection reconciliation & receipt audit.

Strictly read-only against Kaggle: ONLY calls ListSubmissions (and optional
competitions metadata lookup). NEVER submits, pushes kernels, selects
submissions, or prints/logs any credentials or token contents.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import sys
import time
from typing import Any, Callable

DEFAULT_POOL_PATH = Path.home() / ".config" / "kaggle-pool" / "pool.json"
DEFAULT_PRIMARY_ACCOUNT = "zhitaoz"
DEFAULT_HARVEST_JOBS_PATH = Path(
    "/mnt/disk1/zengzhitao/rsi-lab/experiment-board/.cache/harvest_jobs.json"
)
DEFAULT_BENCHMARK_CACHE_PATH = Path(
    "/mnt/disk1/zengzhitao/rsi-lab/experiment-board/.cache/kaggle_live_cache.json"
)
DEFAULT_COMPETITION_MEMORY_DIR = Path(
    "/mnt/disk1/zengzhitao/rsi-lab/memory/competitions"
)
DEFAULT_ROOTS = ["/mnt/disk3/zengzhitao"]
DEFAULT_WINDOW_HOURS = 24.0
DEFAULT_REQUEST_TIMEOUT_SECONDS = 30.0
DEFAULT_AUDIT_TIMEOUT_SECONDS = 120.0
DEFAULT_MAX_PAGES = 50
KAGGLE_WEB_BASE = "https://www.kaggle.com"


class _AuditError(RuntimeError):
    """Structured audit error whose safe code never contains credentials."""

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


class _AuditAuthError(_AuditError):
    pass


class _AuditIdentityError(_AuditError):
    pass


class _AuditIncompleteError(_AuditError):
    pass


def _sanitize_error_reason(exc: BaseException) -> str:
    """Return only exception class / HTTP status / safe internal code (never raw body or headers)."""
    if isinstance(exc, _AuditError):
        return exc.code
    if isinstance(exc, SystemExit):
        return "sdk_auth_system_exit"
    resp = getattr(exc, "response", None)
    status = getattr(resp, "status_code", None)
    if isinstance(status, int):
        return f"{type(exc).__name__}(status={status})"
    return type(exc).__name__

_SKIP_SCAN_DIRS = frozenset({
    ".git",
    ".venv",
    "__pycache__",
    "candidates",
    "mid-staging",
    "worktree",
    "pr_worktree",
    "harvest-staging",
    "node_modules",
})


def _is_finite(val: Any) -> bool:
    try:
        f = float(val)
    except (TypeError, ValueError):
        return False
    return math.isfinite(f)


def _to_float_or_none(val: Any) -> float | None:
    if val is None or val == "":
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _is_better_score(a: float, b: float, direction: str) -> bool:
    return a < b if str(direction).lower() == "min" else a > b


def _parse_deadline_epoch(deadline_str: str | None) -> float | None:
    if not deadline_str:
        return None
    text = str(deadline_str).strip().replace(" ", "T")
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    for candidate in (text, text + ":00+00:00" if len(text) == 16 else text):
        try:
            dt = datetime.fromisoformat(candidate)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.timestamp()
        except ValueError:
            continue
    return None


def _utc_iso(ts: float | None = None) -> str:
    dt = datetime.fromtimestamp(time.time() if ts is None else float(ts), tz=timezone.utc)
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _field(obj: Any, *names: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        for n in names:
            if n in obj and obj[n] is not None:
                return obj[n]
        return default
    for n in names:
        val = getattr(obj, n, None)
        if val is not None:
            return val
    return default


def _normalize_status(raw: Any) -> str:
    text = str(raw or "").strip().lower()
    if "." in text:
        text = text.rsplit(".", 1)[-1]
    if text in {"complete", "succeeded", "scored"}:
        return "complete"
    if text in {"pending", "running", "queued"}:
        return "pending"
    if text in {"error", "failed"}:
        return "error"
    return text or "unknown"


def normalize_platform_submission(raw: Any) -> dict[str, Any]:
    ref_raw = _field(raw, "ref", "submission_ref", "id", default="")
    ref_str = str(ref_raw).strip() if ref_raw is not None else ""
    date_raw = _field(raw, "date", "submitted_at", default="")
    if isinstance(date_raw, datetime):
        dt = date_raw if date_raw.tzinfo else date_raw.replace(tzinfo=timezone.utc)
        date_str = dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    else:
        date_str = str(date_raw or "").strip()
    return {
        "ref": ref_str,
        "date": date_str,
        "description": str(_field(raw, "description", "submit_message", default="") or "").strip(),
        "file_name": str(_field(raw, "file_name", "fileName", default="") or "").strip(),
        "public_score": _to_float_or_none(_field(raw, "public_score", "publicScore")),
        "private_score": _to_float_or_none(_field(raw, "private_score", "privateScore")),
        "status": _normalize_status(_field(raw, "status")),
        "submitted_by": str(_field(raw, "submitted_by", "submittedBy", default="") or "").strip(),
        "team_name": str(_field(raw, "team_name", "teamName", default="") or "").strip(),
        "url": str(_field(raw, "url", default="") or "").strip(),
        "error_description": str(_field(raw, "error_description", "errorDescription", default="") or "").strip(),
    }


def _discover_mid_ledgers(roots: list[str | Path], max_depth: int = 5) -> list[Path]:
    found: list[Path] = []
    seen: set[Path] = set()
    for root_raw in roots:
        root = Path(root_raw).expanduser()
        if not root.is_dir():
            continue
        base_depth = len(root.parts)
        for cur_str, dirnames, filenames in os.walk(root):
            cur = Path(cur_str)
            depth = len(cur.parts) - base_depth
            if "MID_LEDGER.json" in filenames and cur.name == "control":
                p = (cur / "MID_LEDGER.json").resolve()
                if p not in seen:
                    seen.add(p)
                    found.append(p)
            if depth >= max_depth:
                dirnames[:] = []
                continue
            dirnames[:] = [d for d in dirnames if d not in _SKIP_SCAN_DIRS and not d.startswith(".")]
    return sorted(found)


class LocalArtifactIndex:
    """In-memory index over MID_LEDGER.json and harvest_jobs.json for one competition."""

    def __init__(self, records: list[dict[str, Any]]) -> None:
        self.records = records
        self.by_ref: dict[str, dict[str, Any]] = {}
        self.by_owner_message: dict[tuple[str, str], list[dict[str, Any]]] = {}
        self.by_owner_kernel_ver: dict[tuple[str, str, int], list[dict[str, Any]]] = {}
        self.by_owner_kernel_slug: dict[tuple[str, str], list[dict[str, Any]]] = {}

        for rec in records:
            ref = str(rec.get("submission_ref") or "").strip()
            if ref and (ref not in self.by_ref or (not self.by_ref[ref].get("fingerprint") and rec.get("fingerprint"))):
                self.by_ref[ref] = rec
            owners = {
                str(o).strip().lower()
                for o in (rec.get("owner"), rec.get("account_name"))
                if str(o or "").strip()
            }
            if not owners:
                owners = {""}
            msg = str(rec.get("submit_message") or "").strip()
            if msg:
                for ow in owners:
                    self.by_owner_message.setdefault((ow, msg), []).append(rec)
            kernel = str(rec.get("kernel") or "").strip().lower()
            kver = rec.get("kernel_version")
            if kernel:
                slug = kernel.split("/", 1)[-1]
                for ow in owners:
                    self.by_owner_kernel_slug.setdefault((ow, slug), []).append(rec)
                    if kver is not None:
                        try:
                            self.by_owner_kernel_ver.setdefault((ow, slug, int(kver)), []).append(rec)
                        except (TypeError, ValueError):
                            pass

    @staticmethod
    def _pick_unique(candidates: list[dict[str, Any]]) -> dict[str, Any] | None:
        if not candidates:
            return None
        # Deduplicate identical ledger+candidate entries; refuse ambiguous multiple distinct fingerprints/artifacts.
        uniq: dict[tuple[str, str], dict[str, Any]] = {}
        for rec in candidates:
            key = (str(rec.get("fingerprint") or ""), str(rec.get("artifact_path") or rec.get("candidate_id") or ""))
            uniq.setdefault(key, rec)
        if len(uniq) == 1:
            return next(iter(uniq.values()))
        return None

    def match(self, sub: dict[str, Any], *, owner: str = "", account_name: str = "") -> tuple[dict[str, Any] | None, str | None]:
        ref = str(sub.get("ref") or "").strip()
        if ref and ref in self.by_ref:
            return self.by_ref[ref], "submission_ref"

        owner_keys = [
            k for k in dict.fromkeys([owner.strip().lower(), account_name.strip().lower(), ""])
            if k is not None
        ]
        desc = str(sub.get("description") or "").strip()
        if desc:
            for ow in owner_keys:
                hit = self._pick_unique(self.by_owner_message.get((ow, desc), []))
                if hit is not None:
                    return hit, "description"

        # Match kernel slug + exact version token within same owner (never fall back from kvN to another version).
        hay = " ".join(
            [
                desc.lower(),
                str(sub.get("file_name") or "").lower(),
                str(sub.get("url") or "").lower(),
            ]
        )
        kv_match = re.search(r"\bkv(\d+)\b", hay)
        kv_num = int(kv_match.group(1)) if kv_match else None
        for ow in owner_keys:
            matched_slugs = [
                slug for (rec_ow, slug) in self.by_owner_kernel_slug.keys()
                if rec_ow == ow and slug and slug in hay
            ]
            for slug in matched_slugs:
                if kv_num is not None:
                    hit = self._pick_unique(self.by_owner_kernel_ver.get((ow, slug, kv_num), []))
                    if hit is not None:
                        return hit, "kernel_version"
                    # Explicit kvN was requested; do NOT guess an older version.
                    continue
                hit = self._pick_unique(self.by_owner_kernel_slug.get((ow, slug), []))
                if hit is not None:
                    return hit, "kernel"

        return None, None


def load_local_artifact_index(
    competition: str,
    *,
    mid_ledger_paths: list[str | Path] | None = None,
    roots: list[str | Path] | None = None,
    harvest_jobs_path: str | Path | None = None,
) -> LocalArtifactIndex:
    records: list[dict[str, Any]] = []
    comp_l = str(competition).strip().lower()

    ledger_files: list[Path] = []
    seen_ledgers: set[Path] = set()
    for p in mid_ledger_paths or []:
        rp = Path(p).expanduser().resolve()
        if rp.is_file() and rp not in seen_ledgers:
            seen_ledgers.add(rp)
            ledger_files.append(rp)
    if roots:
        for rp in _discover_mid_ledgers(list(roots)):
            if rp not in seen_ledgers:
                seen_ledgers.add(rp)
                ledger_files.append(rp)

    for lp in ledger_files:
        try:
            data = json.loads(lp.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(data, dict):
            continue
        if str(data.get("competition") or "").strip().lower() != comp_l:
            continue
        items = data.get("items")
        if not isinstance(items, dict):
            continue
        run_dir = lp.parent.parent
        for item_key, item in items.items():
            if not isinstance(item, dict):
                continue
            art = (
                item.get("bundle_dir")
                or item.get("submission_csv")
                or item.get("artifact_path")
                or item.get("workspace")
                or ""
            )
            fp = (
                item.get("bundle_fingerprint")
                or item.get("artifact_fingerprint")
                or item.get("submission_fingerprint")
                or ""
            )
            records.append(
                {
                    "source": "mid_ledger",
                    "ledger_path": str(lp),
                    "run_id": run_dir.parent.name if run_dir.name == "run" else run_dir.name,
                    "candidate_id": str(item.get("candidate") or item_key),
                    "account_name": str(item.get("account_name") or item.get("kaggle_owner") or ""),
                    "owner": str(item.get("kaggle_owner") or item.get("account_owner") or ""),
                    "submission_ref": str(item.get("submission_ref") or "").strip() or None,
                    "submit_message": str(item.get("submit_message") or "").strip(),
                    "kernel": str(item.get("kernel") or "").strip() or None,
                    "kernel_version": item.get("kernel_version"),
                    "artifact_path": str(art).strip() or None,
                    "fingerprint": str(fp).strip() or None,
                    "public_score": _to_float_or_none(item.get("public_score")),
                }
            )

    if harvest_jobs_path:
        hp = Path(harvest_jobs_path).expanduser()
        if hp.is_file():
            try:
                hdata = json.loads(hp.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                hdata = {}
            jobs = hdata.get("jobs") if isinstance(hdata, dict) else {}
            if isinstance(jobs, dict):
                for job_id, job in jobs.items():
                    if not isinstance(job, dict):
                        continue
                    if str(job.get("competition") or "").strip().lower() != comp_l:
                        continue
                    art = job.get("artifact_path") or job.get("bundle_dir") or job.get("submission_csv") or ""
                    fp = job.get("bundle_fingerprint") or job.get("artifact_fingerprint") or ""
                    records.append(
                        {
                            "source": "harvest_jobs",
                            "ledger_path": str(hp),
                            "run_id": str(job.get("run_name") or job.get("run_id") or job_id),
                            "candidate_id": str(job.get("candidate_id") or job_id),
                            "account_name": str(job.get("kaggle_owner") or DEFAULT_PRIMARY_ACCOUNT),
                            "owner": str(job.get("kaggle_owner") or DEFAULT_PRIMARY_ACCOUNT),
                            "submission_ref": str(job.get("submission_ref") or "").strip() or None,
                            "submit_message": str(job.get("submit_message") or "").strip(),
                            "kernel": str(job.get("kernel") or "").strip() or None,
                            "kernel_version": job.get("kernel_version"),
                            "artifact_path": str(art).strip() or None,
                            "fingerprint": str(fp).strip() or None,
                            "public_score": _to_float_or_none(job.get("public_score")),
                        }
                    )

    return LocalArtifactIndex(records)


def reconcile_submission(
    sub: dict[str, Any],
    index: LocalArtifactIndex,
    *,
    owner: str = "",
    account_name: str = "",
) -> dict[str, Any]:
    matched, method = index.match(sub, owner=owner, account_name=account_name)
    out = dict(sub)
    if matched is not None:
        art_path = matched.get("artifact_path")
        exists_on_disk = bool(art_path and Path(art_path).exists())
        out.update(
            {
                "match_source": matched["source"],
                "match_method": method,
                "local_artifact_path": art_path,
                "artifact_exists_on_disk": exists_on_disk,
                "fingerprint": matched.get("fingerprint"),
                "candidate_id": matched.get("candidate_id"),
                "run_id": matched.get("run_id"),
                "kernel": matched.get("kernel"),
                "missing_local": not exists_on_disk,
            }
        )
    else:
        out.update(
            {
                "match_source": "missing_local",
                "match_method": None,
                "local_artifact_path": None,
                "artifact_exists_on_disk": False,
                "fingerprint": None,
                "candidate_id": None,
                "run_id": None,
                "kernel": None,
                "missing_local": True,
            }
        )
    return out


def _is_valid_scored_submission(sub: dict[str, Any]) -> bool:
    return sub.get("status") == "complete" and _is_finite(sub.get("public_score")) and bool(sub.get("ref"))


def select_recommended_top2(
    submissions: list[dict[str, Any]],
    *,
    direction: str = "max",
    max_selections: int | None = None,
) -> list[dict[str, Any]]:
    """Select up to `max_selections` (default cap 2 when unknown) distinct-fingerprint top submissions."""
    valid = [s for s in submissions if _is_valid_scored_submission(s)]
    if not valid:
        return []
    slot_cap = int(max_selections) if isinstance(max_selections, int) and max_selections > 0 else 2
    sign = 1.0 if str(direction).lower() == "min" else -1.0
    ordered = sorted(
        valid,
        key=lambda s: (
            sign * float(s["public_score"]),
            -(int(s["ref"]) if str(s["ref"]).isdigit() else 0),
            str(s.get("date") or ""),
        ),
    )
    chosen: list[dict[str, Any]] = []
    used_fps: set[str] = set()
    for cand in ordered:
        if len(chosen) >= slot_cap:
            break
        fp_c = str(cand.get("fingerprint") or "").strip()
        if fp_c and fp_c in used_fps:
            continue
        chosen.append(cand)
        if fp_c:
            used_fps.add(fp_c)
    return chosen


def load_receipt(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _find_receipt_account_entry(
    receipt_accounts: dict[str, Any], account_name: str, owner: str
) -> dict[str, Any] | None:
    if not isinstance(receipt_accounts, dict):
        return None
    targets = {t.strip().lower() for t in (account_name, owner) if str(t or "").strip()}
    for k, v in receipt_accounts.items():
        if not isinstance(v, dict):
            continue
        keys = {
            str(k).strip().lower(),
            str(v.get("account") or "").strip().lower(),
            str(v.get("owner") or "").strip().lower(),
        }
        if keys & targets:
            return v
    return None


def validate_confirmed_refs(
    account_name: str,
    confirmed_refs: list[str],
    valid_submissions: list[dict[str, Any]],
    *,
    receipt_fingerprints: dict[str, str] | None = None,
    max_selections: int | None = None,
) -> list[dict[str, Any]]:
    """Validate confirmed submission refs for one account (no mutation)."""
    issues: list[dict[str, Any]] = []
    valid_by_ref = {str(s["ref"]): s for s in valid_submissions if s.get("ref")}
    slots_known = isinstance(max_selections, int) and max_selections > 0
    max_allowed = int(max_selections) if slots_known else 2
    expected_slots = min(max_allowed, len(valid_by_ref)) if slots_known else min(1, len(valid_by_ref))
    clean_refs = [str(r).strip() for r in confirmed_refs if str(r or "").strip()]

    if not clean_refs:
        issues.append(
            {
                "account": account_name,
                "reason": "empty_refs",
                "detail": f"账号 {account_name} 回执未登记任何提交编号（需登记 {expected_slots} 席）。",
            }
        )
        return issues

    if len(set(clean_refs)) != len(clean_refs):
        issues.append(
            {
                "account": account_name,
                "reason": "duplicate_ref",
                "refs": clean_refs,
                "detail": f"账号 {account_name} 回执包含重复提交编号：{clean_refs}。",
            }
        )

    if len(clean_refs) < expected_slots or len(clean_refs) > max_allowed:
        issues.append(
            {
                "account": account_name,
                "reason": "incomplete_selection",
                "refs": clean_refs,
                "expected_slots": expected_slots,
                "max_selections": max_allowed if slots_known else None,
                "detail": (
                    f"账号 {account_name} 需确认 {expected_slots} 席（比赛上限 {max_allowed} 席），"
                    f"当前登记 {len(clean_refs)} 席。"
                ),
            }
        )

    fps_seen: dict[str, list[str]] = {}
    rec_fps = receipt_fingerprints if isinstance(receipt_fingerprints, dict) else {}
    for ref in clean_refs:
        if ref not in valid_by_ref:
            issues.append(
                {
                    "account": account_name,
                    "reason": "invalid_ref",
                    "ref": ref,
                    "detail": f"账号 {account_name} 回执编号 {ref} 不在平台有效已出分提交列表中。",
                }
            )
            continue
        fp = str(valid_by_ref[ref].get("fingerprint") or rec_fps.get(ref) or "").strip()
        if fp:
            fps_seen.setdefault(fp, []).append(ref)

    for fp, dup_refs in fps_seen.items():
        if len(dup_refs) >= 2:
            issues.append(
                {
                    "account": account_name,
                    "reason": "duplicate_fingerprint",
                    "fingerprint": fp,
                    "refs": dup_refs,
                    "detail": (
                        f"账号 {account_name} 所选两席 {dup_refs} 对应同一制品指纹 {fp[:12]}，"
                        "请改选异质次优提交。"
                    ),
                }
            )
    return issues


def load_account_specs(
    *,
    primary_account: str = DEFAULT_PRIMARY_ACCOUNT,
    pool_path: Path | None = DEFAULT_POOL_PATH,
) -> list[dict[str, Any]]:
    """Enumerate primary + enabled pool accounts without reading or exposing secrets."""
    specs: list[dict[str, Any]] = [
        {"name": primary_account, "owner": primary_account, "is_primary": True}
    ]
    seen = {primary_account.strip().lower()}
    if pool_path and Path(pool_path).is_file():
        try:
            raw = json.loads(Path(pool_path).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            raw = {}
        for acc in raw.get("accounts") or []:
            if not isinstance(acc, dict) or acc.get("enabled", True) is False:
                continue
            name = str(acc.get("name") or "").strip()
            owner = str(acc.get("owner") or name).strip()
            if not name or name.lower() in seen or owner.lower() in seen:
                continue
            token_file = acc.get("token_file")
            if token_file:
                tf = Path(str(token_file)).expanduser()
                if not tf.is_absolute():
                    tf = (Path(pool_path).parent / tf).resolve()
                token_file = str(tf)
            specs.append(
                {
                    "name": name,
                    "owner": owner,
                    "is_primary": False,
                    "token_file": token_file,
                    "token_env": str(acc.get("token_env") or "").strip() or None,
                }
            )
            seen.add(name.lower())
            seen.add(owner.lower())
    return specs


def _disable_sdk_verbose_env() -> None:
    """Disable Kaggle SDK verbose switches before import so tokens are never printed to stdout."""
    os.environ["VERBOSE"] = "false"
    os.environ["VERBOSE_OUTPUT"] = "false"


def _import_kaggle_api_quietly():
    """Import KaggleApi with verbose logging suppressed and class-level --verbose stripped."""
    _disable_sdk_verbose_env()
    from kaggle.api.kaggle_api_extended import KaggleApi

    if hasattr(KaggleApi, "args") and isinstance(KaggleApi.args, list):
        KaggleApi.args = [a for a in KaggleApi.args if a not in ("--verbose", "-v")]
    return KaggleApi


def _build_quiet_kaggle_client(
    api,
    *,
    username: str | None = None,
    password: str | None = None,
    api_token: str | None = None,
    request_timeout: float = DEFAULT_REQUEST_TIMEOUT_SECONDS,
):
    """Build a kagglesdk KaggleClient with verbose=False and an explicit per-request HTTP timeout."""
    safe_args = [a for a in (getattr(api, "args", None) or []) if a not in ("--verbose", "-v")]
    client = type(api).build_kaggle_client_with_params(
        args=safe_args,
        username=username,
        password=password,
        api_token=api_token,
        response_processor=api.get_response_processor() if hasattr(api, "get_response_processor") else None,
    )
    http_client = getattr(client, "_http_client", None)
    if http_client is not None:
        if hasattr(http_client, "_verbose"):
            http_client._verbose = False
        orig_init = getattr(http_client, "_init_session", None)
        if callable(orig_init):
            def _wrapped_init_session():
                orig_init()
                sess = getattr(http_client, "_session", None)
                if sess is not None and not getattr(sess, "_rsi_timeout_wrapped", False):
                    orig_send = sess.send
                    def _send_with_timeout(request, **kwargs):
                        if kwargs.get("timeout") is None:
                            kwargs["timeout"] = float(request_timeout)
                        return orig_send(request, **kwargs)
                    sess.send = _send_with_timeout
                    sess._rsi_timeout_wrapped = True
            http_client._init_session = _wrapped_init_session
    return client


def _introspect_token_quiet(api, access_token: str, *, request_timeout: float) -> str | None:
    """Introspect an explicit Kaggle API token without falling back to any other machine credentials."""
    from kagglesdk.security.types.oauth_service import IntrospectTokenRequest

    with _build_quiet_kaggle_client(api, request_timeout=request_timeout) as kaggle:
        req = IntrospectTokenRequest()
        req.token = access_token
        try:
            resp = kaggle.security.oauth_client.introspect_token(req)
        except Exception as exc:
            status = getattr(getattr(exc, "response", None), "status_code", None)
            if status in (400, 401, 403, 404):
                return None
            raise
        if not getattr(resp, "active", False) or not getattr(resp, "username", None):
            return None
        return str(resp.username).strip() or None


def _build_readonly_kaggle_api(
    account_spec: dict[str, Any],
    *,
    request_timeout: float = DEFAULT_REQUEST_TIMEOUT_SECONDS,
) -> tuple[Any, str]:
    """Instantiate an isolated, quiet, identity-verified read-only KaggleApi (returns (api, actual_user))."""
    KaggleApi = _import_kaggle_api_quietly()
    expected_owner = str(account_spec.get("owner") or account_spec.get("name") or "").strip()

    api = KaggleApi()
    api.args = [a for a in (getattr(api, "args", None) or []) if a not in ("--verbose", "-v")]

    if account_spec.get("is_primary"):
        try:
            api.authenticate()
        except SystemExit as exc:
            raise _AuditAuthError("sdk_auth_system_exit") from exc
        actual_user = str(api.config_values.get(api.CONFIG_NAME_USER) or "").strip()
        if not actual_user:
            tok = str(api.config_values.get(api.CONFIG_NAME_TOKEN) or "").strip()
            if tok:
                actual_user = _introspect_token_quiet(api, tok, request_timeout=request_timeout) or ""
        if not actual_user:
            raise _AuditAuthError("unverified_primary_identity")
        if expected_owner and actual_user.lower() != expected_owner.lower():
            raise _AuditIdentityError(
                f"identity_mismatch:expected={expected_owner},actual={actual_user}"
            )
        return api, actual_user

    # Pool account: strictly explicit token only — NEVER fall back to ~/.kaggle/kaggle.json or other creds.
    token = ""
    tf = account_spec.get("token_file")
    if tf:
        p = Path(str(tf))
        if not p.is_file():
            raise _AuditAuthError("missing_token_file")
        token = p.read_text(encoding="utf-8").strip()
    elif account_spec.get("token_env"):
        token = str(os.environ.get(str(account_spec["token_env"])) or "").strip()
    if not token:
        raise _AuditAuthError("empty_pool_token")

    actual_user = _introspect_token_quiet(api, token, request_timeout=request_timeout)
    if not actual_user:
        raise _AuditAuthError("invalid_or_expired_pool_token")
    if expected_owner and actual_user.lower() != expected_owner.lower():
        raise _AuditIdentityError(
            f"identity_mismatch:expected={expected_owner},actual={actual_user}"
        )
    api.config_values = {
        api.CONFIG_NAME_TOKEN: token,
        api.CONFIG_NAME_USER: actual_user,
    }
    api._authenticated = True
    return api, actual_user


def _default_list_submissions_request(competition: str, page_size: int, page_token: str):
    from kagglesdk.competitions.types.competition_api_service import ApiListSubmissionsRequest
    from kagglesdk.competitions.types.competition_enums import SubmissionGroup, SubmissionSortBy

    req = ApiListSubmissionsRequest()
    req.competition_name = competition
    req.group = SubmissionGroup.SUBMISSION_GROUP_ALL
    req.sort_by = SubmissionSortBy.SUBMISSION_SORT_BY_DATE
    req.page_size = int(page_size)
    if page_token:
        req.page_token = page_token
    return req


def _list_all_submissions_via_client(
    api,
    competition: str,
    *,
    page_size: int = 50,
    max_pages: int = DEFAULT_MAX_PAGES,
    request_timeout: float = DEFAULT_REQUEST_TIMEOUT_SECONDS,
    deadline_monotonic: float | None = None,
    request_builder: Callable[[str, int, str], Any] | None = None,
) -> list[dict[str, Any]]:
    """Paginate ListSubmissions via next_page_token until exhausted; raise on truncation/failure."""
    build_req = request_builder or _default_list_submissions_request
    all_subs: list[dict[str, Any]] = []
    page_token = ""
    seen_tokens: set[str] = set()
    username = api.config_values.get(api.CONFIG_NAME_USER)
    password = api.config_values.get(api.CONFIG_NAME_KEY)
    api_token = api.config_values.get(api.CONFIG_NAME_TOKEN)

    with _build_quiet_kaggle_client(
        api,
        username=username,
        password=password,
        api_token=api_token,
        request_timeout=request_timeout,
    ) as kaggle:
        for _ in range(max_pages):
            if deadline_monotonic is not None and time.monotonic() > deadline_monotonic:
                raise _AuditIncompleteError("audit_timeout_during_pagination")
            req = build_req(competition, int(page_size), page_token)
            resp = kaggle.competitions.competition_api_client.list_submissions(req)
            page_items = getattr(resp, "submissions", None) or []
            for item in page_items:
                if item is not None:
                    all_subs.append(normalize_platform_submission(item))
            next_tok = str(getattr(resp, "next_page_token", "") or "").strip()
            if not next_tok:
                return all_subs
            if next_tok in seen_tokens:
                raise _AuditIncompleteError("pagination_token_loop")
            seen_tokens.add(next_tok)
            page_token = next_tok
    raise _AuditIncompleteError("pagination_max_pages_exceeded")


def fetch_submissions_readonly(
    competition: str,
    account_spec: dict[str, Any],
    *,
    page_size: int = 50,
    request_timeout: float = DEFAULT_REQUEST_TIMEOUT_SECONDS,
    deadline_monotonic: float | None = None,
) -> list[dict[str, Any]]:
    """Strictly read-only paginated ListSubmissions call for a single verified account."""
    api, _actual_user = _build_readonly_kaggle_api(account_spec, request_timeout=request_timeout)
    return _list_all_submissions_via_client(
        api,
        competition,
        page_size=page_size,
        request_timeout=request_timeout,
        deadline_monotonic=deadline_monotonic,
    )


def lookup_cached_competition_meta(
    competition: str, cache_path: Path | None = DEFAULT_BENCHMARK_CACHE_PATH
) -> dict[str, Any]:
    if not cache_path or not cache_path.is_file():
        return {}
    try:
        data = json.loads(cache_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(data, dict):
        return {}
    out: dict[str, Any] = {}
    os_rec = (data.get("open_source") or {}).get(competition) if isinstance(data.get("open_source"), dict) else None
    st_rec = (data.get("standings") or {}).get(competition) if isinstance(data.get("standings"), dict) else None
    eg_comps = (data.get("egguo") or {}).get("competitions") if isinstance(data.get("egguo"), dict) else None
    eg_rec = eg_comps.get(competition) if isinstance(eg_comps, dict) else None

    for rec in (os_rec, st_rec, eg_rec):
        if not isinstance(rec, dict):
            continue
        if rec.get("deadline") and not out.get("deadline"):
            out["deadline"] = str(rec["deadline"])
        raw_dir = str(rec.get("direction") or "").strip().lower()
        if raw_dir in ("min", "max") and not out.get("direction"):
            out["direction"] = raw_dir
        raw_slots = rec.get("num_scored_submissions")
        if isinstance(raw_slots, int) and raw_slots > 0 and "num_scored_submissions" not in out:
            out["num_scored_submissions"] = raw_slots
    return out


def audit_competition(
    competition: str,
    *,
    direction: str = "max",
    deadline: str | None = None,
    max_selections: int | None = None,
    window_hours: float = DEFAULT_WINDOW_HOURS,
    audit_timeout_seconds: float = DEFAULT_AUDIT_TIMEOUT_SECONDS,
    primary_account: str = DEFAULT_PRIMARY_ACCOUNT,
    pool_path: Path | None = DEFAULT_POOL_PATH,
    mid_ledger_paths: list[str | Path] | None = None,
    roots: list[str | Path] | None = None,
    harvest_jobs_path: str | Path | None = DEFAULT_HARVEST_JOBS_PATH,
    receipt_path: Path | None = None,
    confirm_account: str | None = None,
    confirm_refs: list[str] | None = None,
    confirmed_by: str = "human",
    confirm_note: str = "",
    strict: bool = False,
    now: float | None = None,
    account_specs: list[dict[str, Any]] | None = None,
    submissions_fetcher: Callable[[str, dict[str, Any]], list[dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    now_ts = time.time() if now is None else float(now)
    dl_epoch = _parse_deadline_epoch(deadline)
    deadline_known = dl_epoch is not None
    hours_to_deadline = ((dl_epoch - now_ts) / 3600.0) if dl_epoch is not None else None
    within_window = (
        hours_to_deadline is not None and 0.0 <= hours_to_deadline <= float(window_hours)
    )
    slots_known = isinstance(max_selections, int) and max_selections > 0
    eff_max_slots = int(max_selections) if slots_known else None
    audit_deadline_mono = time.monotonic() + max(5.0, float(audit_timeout_seconds))

    index = load_local_artifact_index(
        competition,
        mid_ledger_paths=mid_ledger_paths,
        roots=roots,
        harvest_jobs_path=harvest_jobs_path,
    )
    specs = account_specs if account_specs is not None else load_account_specs(
        primary_account=primary_account, pool_path=pool_path
    )
    if submissions_fetcher is not None:
        fetcher = submissions_fetcher
    else:
        fetcher = lambda comp, sp: fetch_submissions_readonly(
            comp, sp, deadline_monotonic=audit_deadline_mono
        )

    accounts_report: dict[str, dict[str, Any]] = {}
    failed_accounts: list[dict[str, Any]] = []
    missing_local_gaps: list[dict[str, Any]] = []

    for spec in specs:
        acct_name = str(spec["name"])
        owner = str(spec.get("owner") or acct_name)
        if time.monotonic() > audit_deadline_mono:
            failed_accounts.append(
                {
                    "account": acct_name,
                    "owner": owner,
                    "reason": "audit_timeout_exceeded",
                }
            )
            continue
        try:
            raw_subs = fetcher(competition, spec)
        except (Exception, SystemExit) as exc:
            failed_accounts.append(
                {
                    "account": acct_name,
                    "owner": owner,
                    "reason": _sanitize_error_reason(exc),
                }
            )
            continue

        norm_subs = [normalize_platform_submission(s) for s in (raw_subs or [])]
        if not norm_subs:
            continue
        reconciled = [reconcile_submission(s, index, owner=owner, account_name=acct_name) for s in norm_subs]
        valid_subs = [s for s in reconciled if _is_valid_scored_submission(s)]
        rec_top = select_recommended_top2(
            reconciled, direction=direction, max_selections=eff_max_slots
        )
        best_score = rec_top[0]["public_score"] if rec_top else None
        target_slots = min(eff_max_slots or 2, len(valid_subs))
        distinct_shortfall = bool(len(valid_subs) >= target_slots and len(rec_top) < target_slots)

        for s in valid_subs:
            if s.get("missing_local"):
                missing_local_gaps.append(
                    {
                        "account": acct_name,
                        "ref": s["ref"],
                        "public_score": s["public_score"],
                        "date": s["date"],
                        "description": s["description"],
                    }
                )

        accounts_report[acct_name] = {
            "account": acct_name,
            "owner": owner,
            "is_primary": bool(spec.get("is_primary")),
            "total_submissions": len(reconciled),
            "valid_submission_count": len(valid_subs),
            "best_public_score": best_score,
            "recommended_top2": rec_top,
            "distinct_slots_shortfall": distinct_shortfall,
            "submissions": reconciled,
        }

    # Detect unsynced primary gaps: pool account has better valid score than primary (or primary has none).
    primary_entry = next(
        (a for a in accounts_report.values() if a.get("is_primary")),
        accounts_report.get(primary_account),
    )
    primary_best = primary_entry.get("best_public_score") if primary_entry else None
    unsynced_primary_gaps: list[dict[str, Any]] = []
    for acct_name, info in accounts_report.items():
        if info.get("is_primary") or acct_name.lower() == primary_account.lower():
            continue
        abest = info.get("best_public_score")
        if abest is None:
            continue
        if primary_best is None or _is_better_score(float(abest), float(primary_best), direction):
            top = info["recommended_top2"][0]
            unsynced_primary_gaps.append(
                {
                    "account": acct_name,
                    "owner": info["owner"],
                    "account_best_score": abest,
                    "primary_best_score": primary_best,
                    "top_ref": top["ref"],
                    "top_fingerprint": top.get("fingerprint"),
                    "top_artifact_path": top.get("local_artifact_path"),
                }
            )

    eff_receipt_path = receipt_path or (
        DEFAULT_COMPETITION_MEMORY_DIR / competition / "FINAL_SELECTION_RECEIPT.json"
    )
    receipt = load_receipt(eff_receipt_path)
    receipt.setdefault("schema_version", 1)
    receipt["competition"] = competition
    receipt["direction"] = direction
    if deadline:
        receipt["deadline"] = deadline
    if eff_max_slots is not None:
        receipt["max_selections"] = eff_max_slots
    receipt["submissions_url"] = f"{KAGGLE_WEB_BASE}/competitions/{competition}/submissions"
    receipt.setdefault("accounts", {})
    receipt.setdefault("observed_accounts", {})

    # Optional human confirmation registration (validated strictly before persisting).
    confirm_error: str | None = None
    confirm_saved = False
    if confirm_account:
        failed_target = next(
            (
                f
                for f in failed_accounts
                if confirm_account.strip().lower()
                in {str(f.get("account") or "").lower(), str(f.get("owner") or "").lower()}
            ),
            None,
        )
        target_key = next(
            (
                k
                for k, v in accounts_report.items()
                if confirm_account.strip().lower() in {k.lower(), str(v.get("owner") or "").lower()}
            ),
            None,
        )
        if failed_target is not None:
            confirm_error = (
                f"Account {confirm_account!r} failed platform fetch ({failed_target['reason']}); cannot confirm."
            )
        elif target_key is None:
            confirm_error = (
                f"Account {confirm_account!r} has no observed submissions for competition {competition!r}."
            )
        else:
            acct_info = accounts_report[target_key]
            valid_subs = [s for s in acct_info["submissions"] if _is_valid_scored_submission(s)]
            req_refs = [r.strip() for r in (confirm_refs or []) if str(r).strip()]
            c_issues = validate_confirmed_refs(
                target_key, req_refs, valid_subs, max_selections=eff_max_slots
            )
            if c_issues:
                confirm_error = "; ".join(i["detail"] for i in c_issues)
            else:
                valid_by_ref = {str(s["ref"]): s for s in valid_subs}
                receipt["accounts"][target_key] = {
                    "account": target_key,
                    "owner": acct_info["owner"],
                    "confirmed_refs": req_refs,
                    "confirmed_fingerprints": {
                        r: str(valid_by_ref[r].get("fingerprint") or "")
                        for r in req_refs
                        if valid_by_ref[r].get("fingerprint")
                    },
                    "confirmed_scores": {r: valid_by_ref[r]["public_score"] for r in req_refs},
                    "confirmed_at": _utc_iso(now_ts),
                    "confirmed_epoch": now_ts,
                    "confirmed_by": confirmed_by,
                    "note": confirm_note,
                    "expected_slots": min(eff_max_slots or 2, len(valid_subs)),
                    "max_selections": eff_max_slots,
                }
                for k, info in accounts_report.items():
                    vsubs = [s for s in info["submissions"] if _is_valid_scored_submission(s)]
                    if not vsubs:
                        continue
                    receipt["observed_accounts"][k] = {
                        "owner": info["owner"],
                        "valid_submission_count": len(vsubs),
                        "valid_refs": [s["ref"] for s in vsubs],
                        "best_public_score": info["best_public_score"],
                        "ref_fingerprints": {
                            s["ref"]: s["fingerprint"] for s in vsubs if s.get("fingerprint")
                        },
                        "last_audited_epoch": now_ts,
                    }
                receipt["updated_at"] = _utc_iso(now_ts)
                receipt["updated_epoch"] = now_ts
                _atomic_write_json(eff_receipt_path, receipt)
                confirm_saved = True

    # Audit every account with valid scored submissions against the receipt.
    receipt_issues: list[dict[str, Any]] = []
    confirmed_accounts: list[str] = []
    unconfirmed_accounts: list[str] = []
    for acct_name, info in accounts_report.items():
        valid_subs = [s for s in info["submissions"] if _is_valid_scored_submission(s)]
        if not valid_subs:
            info["receipt_status"] = "no_valid_submissions"
            info["receipt_issues"] = []
            continue
        entry = _find_receipt_account_entry(receipt.get("accounts") or {}, acct_name, info["owner"])
        if entry is None:
            issue = {
                "account": acct_name,
                "reason": "unconfirmed_account",
                "detail": f"账号 {acct_name} 有 {len(valid_subs)} 条有效提交，但尚未登记最终勾选回执。",
            }
            info["receipt_status"] = "unconfirmed"
            info["receipt_issues"] = [issue]
            receipt_issues.append(issue)
            unconfirmed_accounts.append(acct_name)
            continue
        raw_refs = entry.get("confirmed_refs")
        refs_list = list(raw_refs) if isinstance(raw_refs, list) else []
        issues = validate_confirmed_refs(
            acct_name,
            refs_list,
            valid_subs,
            receipt_fingerprints=entry.get("confirmed_fingerprints"),
            max_selections=eff_max_slots,
        )
        info["receipt_issues"] = issues
        info["confirmed_refs"] = refs_list
        if issues:
            info["receipt_status"] = "invalid"
            receipt_issues.extend(issues)
            unconfirmed_accounts.append(acct_name)
        else:
            info["receipt_status"] = "confirmed"
            confirmed_accounts.append(acct_name)

    has_fetch_failures = bool(failed_accounts)
    should_fail = (
        bool(confirm_error)
        or (has_fetch_failures and (within_window or strict or not deadline_known))
        or (bool(receipt_issues) and (within_window or strict))
        or (not deadline_known and strict)
    )
    if should_fail:
        verdict_status = "failed"
    elif not deadline_known:
        verdict_status = "incomplete_unknown_deadline"
    elif has_fetch_failures:
        verdict_status = "warn_fetch_failed_outside_window"
    elif receipt_issues:
        verdict_status = "warn_outside_window"
    else:
        verdict_status = "ok"

    return {
        "schema_version": 1,
        "competition": competition,
        "direction": direction,
        "deadline": deadline,
        "deadline_known": deadline_known,
        "hours_to_deadline": round(hours_to_deadline, 2) if hours_to_deadline is not None else None,
        "window_hours": float(window_hours),
        "within_deadline_window": within_window,
        "max_selections": eff_max_slots,
        "selection_slots_known": slots_known,
        "submissions_url": f"{KAGGLE_WEB_BASE}/competitions/{competition}/submissions",
        "receipt_path": str(eff_receipt_path),
        "receipt_exists": eff_receipt_path.is_file(),
        "confirm_saved": confirm_saved,
        "confirm_error": confirm_error,
        "accounts": accounts_report,
        "failed_accounts": failed_accounts,
        "skipped_accounts": failed_accounts,
        "confirmed_accounts": confirmed_accounts,
        "unconfirmed_accounts": unconfirmed_accounts,
        "receipt_issues": receipt_issues,
        "missing_local_gaps": missing_local_gaps,
        "unsynced_primary_gaps": unsynced_primary_gaps,
        "status": verdict_status,
        "exit_code": 2 if should_fail else 0,
    }


def format_audit_report(report: dict[str, Any]) -> str:
    lines: list[str] = []
    comp = report["competition"]
    hrs = report.get("hours_to_deadline")
    hrs_str = f"{hrs:.1f}h" if hrs is not None else "unknown"
    max_sel = report.get("max_selections")
    slots_str = str(max_sel) if isinstance(max_sel, int) and max_sel > 0 else "unknown (verify on web)"
    lines.append(f"=== Pre-Deadline Final Selection Audit: {comp} ===")
    lines.append(
        f"Direction: {report['direction']} | Max Selections: {slots_str} | "
        f"Deadline: {report.get('deadline') or 'unknown'} "
        f"(remaining: {hrs_str}, within_{int(report['window_hours'])}h={report['within_deadline_window']})"
    )
    if not report.get("deadline_known", True):
        lines.append("[WARN] 截止时间未知，本次核验不完整；请显式传入 --deadline 'YYYY-MM-DD HH:MM'（UTC）。")
    if not report.get("selection_slots_known", True):
        lines.append("[WARN] 比赛允许席数（num_scored_submissions）未知，请核对网页提示或传入 --max-selections。")
    lines.append(f"Kaggle Submissions URL: {report['submissions_url']}")
    lines.append(f"Receipt File: {report['receipt_path']} (exists={report['receipt_exists']})")

    if report.get("confirm_error"):
        lines.append(f"[ERROR] Confirmation rejected: {report['confirm_error']}")
    elif report.get("confirm_saved"):
        lines.append("[OK] Confirmation saved to receipt.")

    if report.get("failed_accounts"):
        lines.append("")
        lines.append(f"[FETCH FAILED] {len(report['failed_accounts'])} account(s) failed platform fetch:")
        for fa in report["failed_accounts"]:
            lines.append(
                f"  - account={fa['account']} (owner={fa.get('owner') or fa['account']}) status=fetch_failed reason={fa['reason']}"
            )

    for acct_name, info in (report.get("accounts") or {}).items():
        lines.append("")
        lines.append(
            f"--- Account: {acct_name} (owner={info['owner']}, valid={info['valid_submission_count']}/"
            f"{info['total_submissions']}, best={info['best_public_score']}, receipt={info.get('receipt_status')}) ---"
        )
        lines.append("Ref | Date | Score | Status | Match | Fingerprint | Local Artifact | Description")
        for s in info["submissions"][:20]:
            fp_short = (s.get("fingerprint") or "-")[:12]
            art = s.get("local_artifact_path") or "(MISSING_LOCAL)"
            if s.get("local_artifact_path") and not s.get("artifact_exists_on_disk", True):
                art = f"{art} [MISSING_ON_DISK]"
            score_s = f"{s['public_score']}" if s.get("public_score") is not None else "-"
            lines.append(
                f"{s['ref']} | {s['date']} | {score_s} | {s['status']} | {s['match_source']} | "
                f"{fp_short} | {art} | {s['description']}"
            )
        rec_top = info.get("recommended_top2") or []
        if rec_top:
            slot_label = f"{max_sel}-slot" if isinstance(max_sel, int) and max_sel > 0 else "selection (verify slot count on web)"
            lines.append(f"Recommended {slot_label} checklist:")
            for idx, s in enumerate(rec_top, start=1):
                fp_short = (s.get("fingerprint") or "-")[:12]
                lines.append(
                    f"  [{idx}] ref={s['ref']} | date={s['date']} | score={s['public_score']} | "
                    f"fp={fp_short} | desc={s['description']}"
                )
            if info.get("distinct_slots_shortfall"):
                lines.append(
                    "  [GAP] 剩余提交均为同一制品指纹，缺少异质次优席位，请先补交不同制品后再确认。"
                )
            else:
                refs_csv = ",".join(s["ref"] for s in rec_top)
                lines.append(
                    f"  Confirm after ticking on web: --confirm-account {acct_name} --refs {refs_csv}"
                )

    if report.get("missing_local_gaps"):
        lines.append("")
        lines.append(f"[GAP] {len(report['missing_local_gaps'])} valid submission(s) missing local ledger/harvest match:")
        for g in report["missing_local_gaps"]:
            lines.append(
                f"  - account={g['account']} ref={g['ref']} score={g['public_score']} date={g['date']} desc={g['description']}"
            )

    if report.get("unsynced_primary_gaps"):
        lines.append("")
        lines.append("[GAP] Pool account(s) beat primary account (sync to primary before deadline):")
        for g in report["unsynced_primary_gaps"]:
            lines.append(
                f"  - account={g['account']} best={g['account_best_score']} vs primary={g['primary_best_score']} "
                f"(ref={g['top_ref']}, fp={(g.get('top_fingerprint') or '-')[:12]}, artifact={g.get('top_artifact_path') or 'unknown'})"
            )

    if report.get("receipt_issues"):
        lines.append("")
        lines.append(f"[ALERT] {len(report['receipt_issues'])} receipt issue(s):")
        for issue in report["receipt_issues"]:
            lines.append(f"  - [{issue['reason']}] {issue['detail']}")
        lines.append(f"Open {report['submissions_url']} to verify ticks, then register via --confirm-account.")

    lines.append("")
    lines.append(f"Verdict: {report['status']} (exit_code={report['exit_code']})")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Read-only pre-deadline Kaggle multi-account submission reconciliation & final selection receipt audit."
    )
    ap.add_argument("--competition", required=True, help="Kaggle competition slug")
    ap.add_argument("--direction", choices=("max", "min"), default="", help="Metric direction (max/min)")
    ap.add_argument("--deadline", default="", help="UTC deadline (e.g. '2026-12-14 23:59' or ISO-8601)")
    ap.add_argument("--max-selections", type=int, default=None, help="Competition max final selection slots (auto-read from cache if omitted)")
    ap.add_argument("--window-hours", type=float, default=DEFAULT_WINDOW_HOURS, help="Deadline enforcement window in hours (default 24)")
    ap.add_argument("--audit-timeout", type=float, default=DEFAULT_AUDIT_TIMEOUT_SECONDS, help=f"Overall audit timeout seconds (default {DEFAULT_AUDIT_TIMEOUT_SECONDS})")
    ap.add_argument("--primary-account", default=DEFAULT_PRIMARY_ACCOUNT)
    ap.add_argument("--pool-config", type=Path, default=DEFAULT_POOL_PATH)
    ap.add_argument("--no-pool", action="store_true", help="Only inspect primary account")
    ap.add_argument("--root", dest="roots", action="append", default=[], help="Root directory to scan for MID_LEDGER.json")
    ap.add_argument("--mid-ledger", dest="mid_ledgers", action="append", default=[], help="Explicit MID_LEDGER.json path(s)")
    ap.add_argument("--harvest-jobs", type=Path, default=DEFAULT_HARVEST_JOBS_PATH)
    ap.add_argument("--receipt", type=Path, default=None, help="Path to FINAL_SELECTION_RECEIPT.json")
    ap.add_argument("--confirm-account", default="", help="Register human confirmation receipt for this account")
    ap.add_argument("--refs", default="", help="Comma-separated submission refs confirmed on Kaggle web UI")
    ap.add_argument("--confirmed-by", default="human")
    ap.add_argument("--note", default="")
    ap.add_argument("--strict", action="store_true", help="Exit non-zero on receipt issues even outside the 24h deadline window")
    ap.add_argument("--offline-submissions-json", type=Path, default=None, help="Offline JSON mapping account -> submissions list (read-only replay; cannot combine with --confirm-account)")
    ap.add_argument("--json", dest="as_json", action="store_true", help="Print JSON report to stdout")
    ap.add_argument("--json-out", type=Path, default=None, help="Optional file path to save JSON report")
    args = ap.parse_args(argv)

    if args.offline_submissions_json is not None and args.confirm_account.strip():
        ap.error("--confirm-account cannot be combined with --offline-submissions-json")

    cached_meta = lookup_cached_competition_meta(args.competition)
    direction = args.direction or str(cached_meta.get("direction") or "max")
    deadline = args.deadline or cached_meta.get("deadline")
    max_selections = (
        args.max_selections
        if args.max_selections is not None
        else cached_meta.get("num_scored_submissions")
    )
    roots = args.roots if args.roots else (None if args.mid_ledgers else DEFAULT_ROOTS)

    fetcher = None
    specs = None
    if args.offline_submissions_json is not None:
        raw_map = json.loads(args.offline_submissions_json.read_text(encoding="utf-8"))
        specs = [
            {
                "name": k,
                "owner": k,
                "is_primary": k.lower() == args.primary_account.lower(),
            }
            for k in raw_map.keys()
        ]
        fetcher = lambda _comp, spec, _m=raw_map: list(_m.get(spec["name"]) or [])

    confirm_refs = [r.strip() for r in args.refs.split(",") if r.strip()] if args.refs else None
    report = audit_competition(
        args.competition,
        direction=direction,
        deadline=deadline,
        max_selections=max_selections,
        window_hours=args.window_hours,
        audit_timeout_seconds=args.audit_timeout,
        primary_account=args.primary_account,
        pool_path=None if args.no_pool else args.pool_config,
        mid_ledger_paths=args.mid_ledgers,
        roots=roots,
        harvest_jobs_path=args.harvest_jobs,
        receipt_path=args.receipt,
        confirm_account=args.confirm_account.strip() or None,
        confirm_refs=confirm_refs,
        confirmed_by=args.confirmed_by,
        confirm_note=args.note,
        strict=args.strict,
        account_specs=specs,
        submissions_fetcher=fetcher,
    )
    if args.json_out is not None:
        _atomic_write_json(args.json_out, report)
    if args.as_json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        print(format_audit_report(report))
    return int(report["exit_code"])


if __name__ == "__main__":
    raise SystemExit(main())
