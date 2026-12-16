#!/usr/bin/env python3
"""Thin same-source Host launcher for prep-agent reusing ouroboros_core (0-GPU, network=none, zero-submission).

Reuses rsi-system-agent/integrations/ouroboros_core (Docker, gen2-dev:full, pi-1.10.0,
ModelRelay with gpt-6.3-astra subscription + telemetry_export, HostSocket exposing
WebSearch/WebFetch/PaperSearch/DeepResearchManager/ReadOnlyAdvisor/read-only asset catalog
search) with signature-adaptive compatibility for #476 (gpt_researcher & github search),
pre-mount zero-credential gating, Pi JSON event verification, and shared DR daily ledger.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import ExitStack, suppress
from datetime import datetime, timezone
from hashlib import sha256
import inspect
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Callable, Sequence
import urllib.request
from uuid import uuid4

PREP_AGENT_ROOT = Path(__file__).resolve().parent
if str(PREP_AGENT_ROOT) not in sys.path:
    sys.path.insert(0, str(PREP_AGENT_ROOT))

DEFAULT_RSI_SYSTEM_AGENT_ROOT = Path("/mnt/disk1/zengzhitao/rsi-lab/rsi-system-agent")
DEFAULT_PI_RUNTIME_DIR = Path("/mnt/zt/disk4/runtimes/pi-1.10.0")
DEFAULT_PI_VERSION = "1.10.0"
DEFAULT_SKILLS_RO_DIR = Path("/mnt/zt/disk4/runtimes/rsi-skills-2.0.2")
DEFAULT_DOCKER_IMAGE = "gen2-dev:full"
DEFAULT_MODEL_ID = "gpt-6.3-astra"
DEFAULT_MODEL_API = "openai-responses"
DEFAULT_CONTEXT_WINDOW = 272_000
DEFAULT_MAX_OUTPUT_TOKENS = 32_768
DEFAULT_SEARCH_ENV_FILE = Path("~/.config/rsi-secrets/rsi-lab-provider.env")
DEFAULT_DR_GATEWAY_HEALTH_URLS = (
    "http://127.0.0.1:18795/health",
    "http://127.0.0.1:18792/health",
)
DEFAULT_WEB_RESEARCH_BIN = str(Path("~/.local/bin/web-research").expanduser())
DEFAULT_GPTR_PYTHON = Path("~/.local/share/rsi-runtime/gpt-researcher-venv/bin/python")
DEFAULT_ADVISOR_PROXY_URL = "http://127.0.0.1:17891"
DEFAULT_PHANTHY_ORIGIN = "http://127.0.0.1:8789"
DEFAULT_PHANTHY_KEY_FILE = Path("~/.config/phanthy-local-api/api-key")
DEFAULT_STATE_BASE = Path("~/.local/state/gen2-prep")
DEFAULT_DR_DAILY_LEDGER = DEFAULT_STATE_BASE / "dr-daily-ledger.json"
DEFAULT_DR_PROVIDERS_CSV = "auto,gpt_researcher,chatgpt_dr,gemini_dr"
DEFAULT_GENERIC_SKILL_NAMES = ("rsi-public-research",)
MAX_ADVISOR_CALLS_CAP = 30
ALLOWED_EXISTING_BRIEF_SUFFIXES = frozenset({".md", ".txt", ".json", ".yaml", ".yml", ".csv"})

HARD_BOUNDARIES = {
    "gpu_count": 0,
    "network_mode": "none",
    "egress_proxy_in_container": False,
    "platform": False,
    "submission": False,
    "eval": "disabled",
    "asset_mode": "search_only",
    "zero_credentials_in_container": True,
}


def _utc_iso(ts: float | None = None) -> str:
    return datetime.fromtimestamp(time.time() if ts is None else ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _file_sha256(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def _atomic_write_json(path: Path, obj: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _safe_rmtree(path: Path) -> None:
    if not path.exists():
        return
    for root, _dirs, files in os.walk(path):
        with suppress(OSError):
            os.chmod(root, 0o755)
        for fn in files:
            with suppress(OSError):
                os.chmod(Path(root) / fn, 0o644)
    shutil.rmtree(path, ignore_errors=True)


def _read_jsonl_lf(path: Path) -> list[dict[str, Any]]:
    """Read JSONL strictly splitting on LF (\\n), never Unicode splitlines()."""
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    raw = path.read_text(encoding="utf-8", errors="replace")
    for line in raw.split("\n"):
        s = line.rstrip("\r").strip()
        if not s or not s.startswith("{"):
            continue
        with suppress(ValueError):
            obj = json.loads(s)
            if isinstance(obj, dict):
                rows.append(obj)
    return rows


def parse_pi_json_events(log_text: str) -> dict[str, Any]:
    """Parse Pi 1.10.0 `--mode json` event stream strictly from LF-delimited JSON lines.

    Distinguishes assistant messages from user prompts, verifies stopReason (rejecting error/aborted/length),
    and counts successful vs failed tool calls.
    """
    assistant_messages: list[dict[str, Any]] = []
    tool_executions: list[dict[str, Any]] = []
    fallback_tool_results: list[dict[str, Any]] = []
    errors: list[str] = []
    event_count = 0

    def _extract_texts(content: Any) -> list[str]:
        if isinstance(content, str):
            return [content] if content.strip() else []
        if isinstance(content, list):
            return [
                str(part["text"])
                for part in content
                if isinstance(part, dict) and part.get("type") == "text" and isinstance(part.get("text"), str) and part["text"].strip()
            ]
        return []

    for raw_line in (log_text or "").split("\n"):
        s = raw_line.rstrip("\r").strip()
        if not s.startswith("{"):
            continue
        try:
            ev = json.loads(s)
        except ValueError:
            continue
        if not isinstance(ev, dict):
            continue
        event_count += 1
        etype = str(ev.get("type") or "")

        if etype == "error":
            errors.append(str(ev.get("error") or ev.get("message") or "pi_error_event")[:240])
            continue

        if etype == "tool_execution_end":
            tool_executions.append({
                "tool_name": str(ev.get("toolName") or ev.get("tool") or ""),
                "is_error": bool(ev.get("isError", False)),
            })
            continue

        if etype == "message_end" and isinstance(ev.get("message"), dict):
            msg = ev["message"]
            role = str(msg.get("role") or "")
            if role == "assistant":
                stop_reason = str(msg.get("stopReason") or "")
                err_msg = str(msg.get("errorMessage") or "").strip()
                texts = _extract_texts(msg.get("content"))
                assistant_messages.append({
                    "stop_reason": stop_reason,
                    "error_message": err_msg or None,
                    "text": "\n".join(texts).strip(),
                })
                if stop_reason in {"error", "aborted", "length"} or err_msg:
                    errors.append(err_msg or f"assistant_stop_reason:{stop_reason}")
            elif role == "toolResult":
                fallback_tool_results.append({
                    "tool_name": str(msg.get("toolName") or ""),
                    "is_error": bool(msg.get("isError", False)),
                })
            continue

        # Fallback if a Pi build only emitted agent_end without message_end
        if etype == "agent_end" and not assistant_messages and isinstance(ev.get("messages"), list):
            for msg in ev["messages"]:
                if isinstance(msg, dict) and msg.get("role") == "assistant":
                    stop_reason = str(msg.get("stopReason") or "")
                    err_msg = str(msg.get("errorMessage") or "").strip()
                    texts = _extract_texts(msg.get("content"))
                    assistant_messages.append({
                        "stop_reason": stop_reason,
                        "error_message": err_msg or None,
                        "text": "\n".join(texts).strip(),
                    })
                    if stop_reason in {"error", "aborted", "length"} or err_msg:
                        errors.append(err_msg or f"assistant_stop_reason:{stop_reason}")

    tools_used = tool_executions if tool_executions else fallback_tool_results
    successful_tools = sum(1 for t in tools_used if not t.get("is_error"))
    failed_tools = sum(1 for t in tools_used if t.get("is_error"))
    last_tool_ok = bool(tools_used) and not bool(tools_used[-1].get("is_error"))
    final_msg = assistant_messages[-1] if assistant_messages else None
    final_stop_reason = final_msg["stop_reason"] if final_msg else None
    final_text = final_msg["text"] if final_msg else ""
    all_assistant_text = "\n".join(m["text"] for m in assistant_messages if m.get("text"))
    ok = (
        len(assistant_messages) >= 1
        and final_stop_reason not in {None, "", "error", "aborted", "length"}
        and len(errors) == 0
    )
    return {
        "ok": ok,
        "event_count": event_count,
        "assistant_messages_count": len(assistant_messages),
        "final_stop_reason": final_stop_reason,
        "final_assistant_text": final_text,
        "all_assistant_text": all_assistant_text,
        "tool_calls_total": len(tools_used),
        "successful_tool_calls": successful_tools,
        "failed_tool_calls": failed_tools,
        "last_tool_ok": last_tool_ok,
        "errors": errors,
    }


def _bootstrap_imports(rsi_root: Path, pi_runtime_dir: Path = DEFAULT_PI_RUNTIME_DIR) -> None:
    os.environ["RSI_PI_RUNTIME_DIR"] = str(pi_runtime_dir)
    root = Path(rsi_root).expanduser().resolve()
    for p in (str(PREP_AGENT_ROOT), str(root), str(root / "integrations")):
        if p not in sys.path:
            sys.path.insert(0, p)


def _parse_csv(raw: str | None) -> tuple[str, ...]:
    if not raw:
        return ()
    return tuple(dict.fromkeys(x.strip().lower() for x in str(raw).split(",") if x.strip()))


def _probe_http_health(urls: Sequence[str], *, timeout: float = 3.0) -> dict[str, Any]:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    last_err: str | None = None
    for url in urls:
        try:
            with opener.open(urllib.request.Request(url, method="GET"), timeout=timeout) as resp:
                raw = resp.read(16384).decode("utf-8", errors="replace").strip()
                doc = json.loads(raw) if raw.startswith("{") else {}
                ok = int(resp.status) == 200 and (doc.get("ok") is not False if isinstance(doc, dict) else True)
                if ok:
                    return {
                        "ok": True,
                        "url": url,
                        "http_status": int(resp.status),
                        "service": doc.get("service") if isinstance(doc, dict) else None,
                    }
                last_err = f"{url}: http={resp.status}"
        except Exception as exc:
            last_err = f"{url}: {type(exc).__name__}"
    return {"ok": False, "url": urls[0] if urls else None, "error": last_err or "unreachable"}


def call_search_adaptive(
    search_fn: Callable[..., dict[str, Any]],
    provider: str | None,
    query: str | None,
    *,
    limit: int | None = None,
) -> dict[str, Any]:
    """Call WebSearch/BoundedWebSearch cleanly across pre-#476 and post-#476 signatures."""
    sig = inspect.signature(search_fn)
    params = sig.parameters
    accepts_limit = "limit" in params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    try:
        if accepts_limit and limit is not None:
            return search_fn(provider, query, limit=int(limit))
        return search_fn(provider, query)
    except ValueError as exc:
        return {
            "ok": False,
            "error_code": "search_invalid_request",
            "message": str(exc),
            "http_status": 400,
        }


def build_web_search_adaptive(
    bounded_cls: type,
    env_path: Path,
    *,
    max_calls_per_run: int = 40,
    audit_log: Path | None = None,
) -> Any:
    """Always instantiate BoundedWebSearch (so #476 GitHub search works even without paid search env)."""
    sig = inspect.signature(bounded_cls.__init__)
    params = sig.parameters
    accepts_kwargs = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    kw: dict[str, Any] = {"max_calls_per_run": int(max_calls_per_run)}
    if audit_log is not None and (accepts_kwargs or "audit_log" in params):
        kw["audit_log"] = audit_log
    return bounded_cls(env_path, **kw)


def build_dr_manager_adaptive(
    dr_cls: type,
    *,
    run_dir: Path,
    private_dir: Path,
    live: bool,
    requested_providers: Sequence[str],
    max_per_run: int,
    max_per_day: int,
    gateway_health_url: str,
    web_research_bin: str,
    search_env_file: Path,
    deadline: float,
    daily_ledger_path: Path | None = None,
    known_providers: Sequence[str] | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Construct DeepResearchManager while adapting to pre-#476 and post-#476 init signatures & shared daily ledger."""
    sig = inspect.signature(dr_cls.__init__)
    params = sig.parameters
    accepts_kwargs = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    valid_set = set(known_providers) if known_providers is not None else {
        "auto", "chatgpt_dr", "chatgpt_pro", "gemini_dr", "gemini_chat", "gpt_researcher",
    }
    aliases = {"gptr": "gpt_researcher", "gpt-researcher": "gpt_researcher", "chatgpt": "chatgpt_dr", "gemini": "gemini_dr"}
    filtered: list[str] = []
    skipped: list[str] = []
    for raw in requested_providers:
        norm = aliases.get(raw.strip().lower(), raw.strip().lower())
        if norm in valid_set:
            if norm not in filtered:
                filtered.append(norm)
        else:
            skipped.append(raw)
    if not filtered:
        filtered = ["auto"] if "auto" in valid_set else sorted(valid_set)[:1]
    default_prov = "auto" if "auto" in filtered else filtered[0]

    # P1-07: Use a stable cross-run shared daily ledger (never per-run private_dir!)
    shared_ledger = (daily_ledger_path or DEFAULT_DR_DAILY_LEDGER).expanduser().resolve()
    shared_ledger.parent.mkdir(mode=0o700, parents=True, exist_ok=True)

    candidate_kwargs: dict[str, Any] = {
        "live": live,
        "web_research_bin": web_research_bin,
        "max_per_run": max(0, int(max_per_run)),
        "max_per_day": max(int(max_per_day), int(max_per_run)),
        "default_provider": default_prov,
        "allowed_providers": tuple(filtered),
        "daily_ledger_path": shared_ledger,
        "gateway_health_url": gateway_health_url,
        "research_end": deadline,
        "search_env_file": search_env_file,
        "gptr_proxy": DEFAULT_ADVISOR_PROXY_URL,
    }
    accepted = {k: v for k, v in candidate_kwargs.items() if accepts_kwargs or k in params}
    meta = {
        "allowed_providers": filtered,
        "skipped_providers": skipped,
        "default_provider": default_prov,
        "daily_ledger_path": str(shared_ledger),
        "passed_kwargs": sorted(accepted.keys()),
    }
    return dr_cls(run_dir, private_dir, **accepted), meta


def search_asset_catalog_readonly(
    catalog_path: Path,
    query: str = "",
    *,
    remote: str | None = None,
    kind: str | None = None,
    limit: int = 30,
    hf_search_fn: Callable[..., dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Read-only search over ASSET_CATALOG.json, catalog dir, or anonymous HF metadata (zero downloads)."""
    rem = (str(remote).strip().lower() if remote is not None else "") or "local"
    if rem == "hf":
        if kind is not None and kind not in ("model", "dataset"):
            return {"ok": False, "error_code": "invalid_asset_kind", "message": f"invalid kind: {kind!r}", "http_status": 400}
        if hf_search_fn is None:
            from integrations.ouroboros_ops.public_asset import search_hf_public

            hf_search_fn = search_hf_public
        res = hf_search_fn(str(query or ""), kind=kind or "model", limit=max(1, min(10, int(10 if limit is None else limit))))
        return {**res, "read_only": True, "count": len(res.get("results") or ())}
    if rem != "local":
        return {"ok": False, "error_code": "invalid_asset_search_remote", "message": f"unsupported remote: {remote!r}", "http_status": 400}
    q = str(query or "").strip().lower()
    cap = max(1, min(50, int(30 if limit is None else limit)))
    cp = Path(catalog_path).expanduser()
    results: list[dict[str, Any]] = []
    if cp.is_file() and cp.suffix.lower() == ".json":
        with suppress(OSError, ValueError, TypeError):
            doc = json.loads(cp.read_text(encoding="utf-8"))
            if isinstance(doc, dict):
                for section, sec_kind in (("models", "model"), ("datasets", "dataset")):
                    if kind is not None and kind != sec_kind:
                        continue
                    for row in doc.get(section) or ():
                        if not isinstance(row, dict):
                            continue
                        name = str(row.get("name") or "")
                        topics = row.get("topics") if isinstance(row.get("topics"), list) else []
                        hay = f"{row.get('id') or ''} {name} {' '.join(str(t) for t in topics)} {row.get('format') or ''}".lower()
                        if not q or q in hay:
                            results.append({
                                "kind": str(row.get("kind") or sec_kind),
                                "name": name,
                                "size_bytes": row.get("size_bytes"),
                                "format": row.get("format"),
                                "complete": row.get("complete"),
                                "topics": topics[:6],
                            })
                            if len(results) >= cap:
                                break
                    if len(results) >= cap:
                        break
    elif cp.is_dir():
        for entry in sorted(cp.iterdir()):
            if not q or q in entry.name.lower():
                results.append({"kind": "directory" if entry.is_dir() else "file", "name": entry.name})
                if len(results) >= cap:
                    break
    return {"ok": True, "source": "local", "query": query, "read_only": True, "count": len(results), "results": results}


def stage_existing_brief_safe(src_path: Path, stage_dir: Path) -> Path:
    """Stage --existing-brief using strict text/doc suffix whitelist; reject symlinks & credential files."""
    import guard as prep_guard

    raw_src = Path(src_path).expanduser()
    if raw_src.is_symlink():
        raise PermissionError(f"existing_brief symlink forbidden: {raw_src}")
    if not raw_src.exists():
        raise FileNotFoundError(f"existing_brief not found: {raw_src}")
    resolved_src = raw_src.resolve()
    stage_dir.mkdir(mode=0o755, parents=True, exist_ok=True)

    if resolved_src.is_file():
        if prep_guard._is_forbidden_cred_file(resolved_src):
            raise PermissionError(f"forbidden credential file in existing_brief: {resolved_src.name}")
        if resolved_src.suffix.lower() not in ALLOWED_EXISTING_BRIEF_SUFFIXES:
            raise PermissionError(f"disallowed suffix {resolved_src.suffix!r} in existing_brief: {resolved_src.name}")
        dst = stage_dir / resolved_src.name
        shutil.copy2(resolved_src, dst)
        dst.chmod(0o444)
        return stage_dir

    # Directory: validate EVERY entry fail-closed before copying
    for item in sorted(resolved_src.rglob("*")):
        rel = item.relative_to(resolved_src)
        if item.is_symlink():
            raise PermissionError(f"symlink forbidden in existing_brief: {rel}")
        if item.is_dir():
            continue
        if prep_guard._is_forbidden_cred_file(item):
            raise PermissionError(f"forbidden credential file in existing_brief: {rel}")
        if item.suffix.lower() not in ALLOWED_EXISTING_BRIEF_SUFFIXES:
            raise PermissionError(f"disallowed file suffix {item.suffix!r} in existing_brief: {rel}")
        dst = stage_dir / rel
        dst.parent.mkdir(mode=0o755, parents=True, exist_ok=True)
        shutil.copy2(item, dst)
        dst.chmod(0o444)
    return stage_dir


def run_pre_mount_zero_cred_gate(
    *,
    fetched_dir: Path,
    public_cfg: Path,
    skills_dir_host: Path,
    existing_brief_staged: Path | None = None,
) -> dict[str, Any]:
    """Unified pre-mount zero-credential gate executed BEFORE Docker.create() in both smoke and formal runs."""
    import guard as prep_guard

    targets: list[tuple[str, Path, frozenset[str] | None]] = [
        ("prep_fetched", fetched_dir, None),
        ("public_config", public_cfg, None),
        ("skills", skills_dir_host, None),
    ]
    if existing_brief_staged is not None:
        targets.append(("existing_brief", existing_brief_staged, ALLOWED_EXISTING_BRIEF_SUFFIXES))

    violations: list[dict[str, Any]] = []
    scanned_total = 0
    per_mount: dict[str, dict[str, Any]] = {}
    for label, root, allowed_sfx in targets:
        rep = prep_guard.scan_directory_for_secrets(root, label_prefix=label, allowed_suffixes=allowed_sfx)
        scanned_total += int(rep.get("scanned_files") or 0)
        per_mount[label] = {"ok": rep["ok"], "scanned_files": rep["scanned_files"], "violations_count": len(rep["violations"])}
        violations.extend(rep["violations"])
    return {
        "ok": len(violations) == 0,
        "scanned_files": scanned_total,
        "mounts": per_mount,
        "violations": violations,
    }


def _check_fetch_manifest_integrity(fetched_dir: Path) -> tuple[bool, str | None]:
    fman = fetched_dir / "FETCH_MANIFEST.json"
    if not fman.is_file():
        return True, None
    try:
        doc = json.loads(fman.read_text(encoding="utf-8"))
        if not isinstance(doc, dict):
            return False, "FETCH_MANIFEST.json is not a JSON object"
        if doc.get("ok") is False:
            return False, "FETCH_MANIFEST.json reports ok=false"
        sources = doc.get("sources")
        if isinstance(sources, dict):
            for key in ("leaderboard", "topics"):
                st = (sources.get(key) or {}).get("status")
                if st == "failed":
                    return False, f"critical fetch source {key!r} has status='failed'"
        return True, None
    except (OSError, ValueError, TypeError) as exc:
        return False, f"invalid FETCH_MANIFEST.json: {exc}"


class PrepHostAdapter:
    """Strict read-only research HostSocket handler for prep-agent (0-GPU, zero-submit, zero-eval, asset search-only)."""

    BLOCKED_PREFIXES = ("submit", "eval.", "gpu", "platform.", "batch_llm.", "asset.request")

    def __init__(
        self,
        *,
        run_id: str,
        private: Path,
        deadline: float,
        relay: Any = None,
        dr: Any = None,
        advisor: Any = None,
        search: Callable[..., dict[str, Any]] | None = None,
        fetch: Callable[..., dict[str, Any]] | None = None,
        paper: Callable[..., dict[str, Any]] | None = None,
        asset_search: Callable[[str], dict[str, Any]] | None = None,
    ):
        self.run_id = run_id
        self.private = Path(private)
        self.deadline = float(deadline)
        self.relay = relay
        self.dr = dr
        self.advisor = advisor
        self.search = search
        self.fetch = fetch
        self.paper = paper
        self.asset_search = asset_search
        self.errors: Counter[str] = Counter()
        self.finish_requested: dict[str, Any] | None = None

    def status(self) -> dict[str, Any]:
        now = time.time()
        cost = {}
        with suppress(Exception):
            cost = self.relay.cost_summary() if self.relay is not None and hasattr(self.relay, "cost_summary") else {}
        out: dict[str, Any] = {
            "ok": True,
            "mode": "prep-agent",
            "run_id": self.run_id,
            "now_utc": _utc_iso(now),
            "deadline_utc": _utc_iso(self.deadline),
            "remaining_sec": round(max(0.0, self.deadline - now), 1),
            "boundaries": dict(HARD_BOUNDARIES),
            "cost_summary": cost,
            "dr_enabled": self.dr is not None,
            "search_enabled": self.search is not None,
            "asset_search_enabled": self.asset_search is not None,
            "finish_requested": self.finish_requested,
        }
        if self.advisor is not None:
            out["advisor"] = self.advisor.lightweight_status()
        return out

    def _blocked(self, op: str) -> dict[str, Any]:
        return {
            "ok": False,
            "error_code": "disabled_in_prep_box",
            "message": f"operation {op!r} is disabled in prep-agent (0-GPU, zero-submit, zero-eval, read-only assets)",
            "http_status": 403,
        }

    def http_dispatch(self, method: str, target: str, payload: dict[str, Any] | None = None) -> tuple[int, dict[str, Any]]:
        path = target.split("?", 1)[0].rstrip("/") or "/"
        pl = payload if isinstance(payload, dict) else {}
        routes = {
            ("GET", "/v1/status"): "status",
            ("POST", "/v1/finish"): "finish",
            ("GET", "/v1/advisor/status"): "advisor.status",
            ("POST", "/v1/advisor/consult"): "advisor.consult",
            ("POST", "/v1/dr/submit"): "dr.submit",
            ("POST", "/v1/dr/finish"): "dr.finish",
            ("GET", "/v1/dr/list"): "dr.list",
            ("POST", "/v1/asset/search"): "asset.search",
        }
        if (op := routes.get((method, path))) is not None:
            res = self.dispatch(op, pl if method == "POST" else {})
            return (200 if res.get("ok") is not False else int(res.get("http_status") or 400)), res
        if method == "GET" and path.startswith("/v1/dr/status/"):
            res = self.dispatch("dr.status", {"job_id": path[len("/v1/dr/status/") :]})
            return (200 if res.get("ok") is not False else int(res.get("http_status") or 400)), res
        if any(path.startswith(p) for p in ("/v1/gpu", "/v1/eval", "/v1/platform", "/v1/asset/request", "/v1/batch_llm")):
            res = self._blocked(f"{method} {path}")
            return 403, res
        return 404, {"ok": False, "error_code": "not_found", "message": f"unsupported endpoint {method} {path}", "http_status": 404}

    def dispatch(self, op: str, data: dict[str, Any]) -> dict[str, Any]:
        if op == "status":
            return self.status()
        if op == "finish":
            self.finish_requested = {"ts_utc": _utc_iso(), "reason": str(data.get("reason") or "completed")[:500]}
            return {"ok": True, "finish_requested": True, **self.finish_requested}
        if op == "submit" or op == "gpu" or op.startswith(self.BLOCKED_PREFIXES):
            return self._blocked(op)
        if op == "asset.search":
            if self.asset_search is None:
                return {"ok": False, "error_code": "asset_search_unavailable", "message": "asset search not configured", "http_status": 403}
            try:
                sig = inspect.signature(self.asset_search)
                params = sig.parameters
                accepts_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
                kw = {k: data[k] for k in ("remote", "kind", "limit") if k in data and (accepts_kw or k in params)}
                return self.asset_search(str(data.get("query") or ""), **kw)
            except Exception as exc:
                code = str(getattr(exc, "error_code", "asset_search_error"))
                status = int(getattr(exc, "http_status", 400 if isinstance(exc, ValueError) else (403 if isinstance(exc, PermissionError) else 502)))
                self.errors[f"asset_search:{code}"] += 1
                return {"ok": False, "error_code": code, "message": str(exc), "http_status": status}
        if op == "search":
            if self.search is None:
                return {"ok": False, "error_code": "search_unavailable", "message": "search not configured", "http_status": 403}
            try:
                return call_search_adaptive(self.search, data.get("provider"), data.get("query"), limit=data.get("limit"))
            except Exception as exc:
                code = str(getattr(exc, "error_code", "search_error"))
                status = int(getattr(exc, "http_status", 502))
                self.errors[f"search:{code}"] += 1
                return {"ok": False, "error_code": code, "message": str(exc), "http_status": status}
        if op == "fetch":
            if self.fetch is None:
                return {"ok": False, "error_code": "fetch_unavailable", "message": "fetch not configured", "http_status": 403}
            try:
                return self.fetch(data.get("url"), max_chars=data.get("max_chars", 12000))
            except Exception as exc:
                code = str(getattr(exc, "error_code", "fetch_error"))
                status = int(getattr(exc, "http_status", 502))
                self.errors[f"fetch:{code}"] += 1
                return {"ok": False, "error_code": code, "message": str(exc), "http_status": status}
        if op == "paper":
            if self.paper is None:
                return {"ok": False, "error_code": "paper_unavailable", "message": "paper not configured", "http_status": 403}
            try:
                return self.paper(query=data.get("query", ""), limit=data.get("limit", 8))
            except Exception as exc:
                code = str(getattr(exc, "error_code", "paper_error"))
                status = int(getattr(exc, "http_status", 502))
                self.errors[f"paper:{code}"] += 1
                return {"ok": False, "error_code": code, "message": str(exc), "http_status": status}
        if op in {"dr.submit", "dr.finish", "dr.status", "dr.list"}:
            if self.dr is None:
                return {"ok": False, "error_code": "dr_disabled", "message": "deep research disabled", "http_status": 403}
            try:
                if op == "dr.submit":
                    opts = {k: data[k] for k in ("keep_open", "conversation_url", "model") if k in data}
                    return self.dr.submit(data.get("topic"), provider=data.get("provider", "auto"), **opts)
                if op == "dr.finish":
                    return self.dr.finish(data.get("job_id_or_url"), provider=data.get("provider", "auto"), model=data.get("model"))
                if op == "dr.status":
                    return self.dr.status(data.get("job_id"))
                return self.dr.list_jobs()
            except Exception as exc:
                code = str(getattr(exc, "error_code", "dr_error"))
                status = int(getattr(exc, "http_status", 500))
                self.errors[f"dr:{code}"] += 1
                return {"ok": False, "error_code": code, "message": str(exc), "http_status": status}
        if op in {"advisor.status", "advisor.consult"}:
            if self.advisor is None:
                return {"ok": False, "error_code": "advisor_disabled", "message": "advisor disabled", "http_status": 403}
            try:
                if op == "advisor.status":
                    return self.advisor.status(force_refresh=bool(data.get("force")))
                return self.advisor.consult(
                    data.get("prompt") or "",
                    model=data.get("model"),
                    workdir=data.get("workdir"),
                    thinking=data.get("thinking") or "high",
                    timeout_sec=data.get("timeout_sec"),
                    caller=str(data.get("caller") or "prep-agent"),
                )
            except Exception as exc:
                code = str(getattr(exc, "error_code", "advisor_error"))
                status = int(getattr(exc, "http_status", 500))
                self.errors[f"advisor:{code}"] += 1
                return {
                    "ok": False,
                    "error_code": code,
                    "message": str(exc),
                    "http_status": status,
                    "retryable": bool(getattr(exc, "retryable", False)),
                }
        return self._blocked(op)


def _stage_prep_skills(stage_root: Path, skills_ro_dir: Path) -> tuple[Path, tuple[str, ...], str]:
    from integrations.ouroboros_ops.run_routing import stage_skills

    generic_dirs = [skills_ro_dir / "skills" / name for name in DEFAULT_GENERIC_SKILL_NAMES if (skills_ro_dir / "skills" / name / "SKILL.md").is_file()]
    if generic_dirs:
        skills_dir_host, generic_container_paths = stage_skills(generic_dirs, stage_root)
        assert skills_dir_host is not None
    else:
        skills_dir_host = stage_root / "public-skills"
        skills_dir_host.mkdir(mode=0o755, parents=True, exist_ok=True)
        generic_container_paths = ()

    prep_skill_dir = skills_dir_host / "prep-agent"
    prep_skill_dir.mkdir(mode=0o755, parents=True, exist_ok=True)
    skill_src = (PREP_AGENT_ROOT / "SKILL.md").resolve(strict=True)
    skill_dst = prep_skill_dir / "SKILL.md"
    shutil.copy2(skill_src, skill_dst)
    skill_dst.chmod(0o444)
    prep_skill_dir.chmod(0o555)
    return skills_dir_host, (*generic_container_paths, "/inputs/skills/prep-agent/SKILL.md"), _file_sha256(skill_dst)


def _build_opening_prompt(slug: str, run_id: str, *, has_existing_brief: bool, budget_minutes: int) -> str:
    extra = "\n- 可选只读历史简报已挂载在 `/inputs/existing_brief/`，仅作交叉核对补充。" if has_existing_brief else ""
    return (
        f"# Prep-Agent 赛前开场客观调研任务：`{slug}` (`run_id={run_id}`)\n\n"
        f"- 预算上限：约 {budget_minutes} 分钟，严格 0-GPU、断网、零提交、Rule 0 零策略指挥。\n"
        "- 请先阅读 `/inputs/skills/prep-agent/SKILL.md`，查看 `/inputs/prep_fetched/` 下的公榜快照、讨论区与公开 Notebook 索引。"
        f"{extra}\n"
        "- 按需使用 `rsi search`（含 `--provider github` / `tavily` / `serper`）、`rsi fetch`、`rsi paper`、`rsi dr`、`rsi advisor` 与 `rsi asset search`（只读查目录）。\n"
        f"- 最终将 4 份纯客观交付物落盘到 `/work/prep_out/`：`DEV_BRIEF_OBJECTIVE.md`、`PUBLIC_RESEARCH_SUMMARY.md`、`PUBLIC_ASSETS_MAP.md`、`PREP_MANIFEST.json`（含 `\"run_id\": \"{run_id}\"`、`\"slug\": \"{slug}\"`、`\"rule0_no_strategy_coaching\": true`、`\"zero_credentials\": true`、`\"submissions_performed\": 0`），完成后调用 `rsi finish` 并退出。\n"
    )


def run_preflight(
    args: argparse.Namespace,
    *,
    fetched_dir: Path,
    pi_runtime_dir: Path = DEFAULT_PI_RUNTIME_DIR,
    skills_ro_dir: Path = DEFAULT_SKILLS_RO_DIR,
    docker_image: str = DEFAULT_DOCKER_IMAGE,
) -> tuple[bool, dict[str, Any]]:
    """Verify runtime, image, Pi 1.10.0, Host auth/services, parameter caps, and hard isolation boundaries without LLM spend."""
    rsi_root = Path(args.rsi_system_agent_root).expanduser().resolve()
    run_dir = Path(args.run_dir).expanduser().resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    _bootstrap_imports(rsi_root, pi_runtime_dir)

    checks: dict[str, bool] = {}
    notes: list[str] = []

    checks["rsi_system_agent_root_exists"] = (rsi_root / "integrations" / "ouroboros_core" / "service.py").is_file()
    skill_path = PREP_AGENT_ROOT / "SKILL.md"
    guard_path = PREP_AGENT_ROOT / "guard.py"
    checks["prep_skill_and_guard_present"] = skill_path.is_file() and guard_path.is_file()
    checks["prep_skill_has_frontmatter"] = (
        skill_path.is_file()
        and skill_path.read_text(encoding="utf-8", errors="ignore").lstrip().startswith("---\n")
        and "description:" in skill_path.read_text(encoding="utf-8", errors="ignore")[:400]
    )
    checks["rsi_skills_ro_present"] = (skills_ro_dir / "skills").is_dir()
    checks["max_advisor_within_cap"] = 0 <= int(args.max_advisor) <= MAX_ADVISOR_CALLS_CAP

    fetched_resolved = Path(fetched_dir).expanduser().resolve()
    fetch_integrity_err: str | None = None
    if args.skip_fetch:
        files_ok = (
            (fetched_resolved / "LEADERBOARD_SNAPSHOT.md").is_file()
            and (fetched_resolved / "public_intel" / "INDEX.md").is_file()
        )
        integ_ok, fetch_integrity_err = _check_fetch_manifest_integrity(fetched_resolved)
        checks["fetched_intel_present"] = files_ok and integ_ok
        if fetch_integrity_err:
            notes.append(f"fetch manifest integrity error: {fetch_integrity_err}")
    else:
        checks["fetched_intel_present"] = True

    if args.existing_brief is not None:
        checks["existing_brief_present"] = Path(args.existing_brief).expanduser().exists() and not Path(args.existing_brief).expanduser().is_symlink()
    else:
        checks["existing_brief_present"] = True

    # Verify Pi 1.10.0 binary
    pi_bin = pi_runtime_dir / "bin" / "pi"
    pi_version_actual = ""
    if pi_bin.is_file():
        cp = subprocess.run([str(pi_bin), "--version"], capture_output=True, text=True, timeout=10, check=False)
        pi_version_actual = cp.stdout.strip()
        checks["pi_1_10_0_verified"] = cp.returncode == 0 and pi_version_actual == DEFAULT_PI_VERSION
    else:
        checks["pi_1_10_0_verified"] = False

    # Verify Docker image & 0-GPU isolation
    image_id = ""
    docker_err = None
    try:
        from integrations.ouroboros_core.box import Docker

        image_id = Docker(docker_image, image_profile="full").verify_image()
        checks["docker_image_present"] = bool(image_id)
    except Exception as exc:
        docker_err = str(exc)
        checks["docker_image_present"] = False

    # Verify subscription auth (for gpt-6.3-astra ModelRelay)
    auth_err = None
    try:
        from integrations.ouroboros_ops.subscription_auth import TokenStore

        TokenStore().validate()
        checks["subscription_auth_ok"] = True
    except Exception as exc:
        auth_err = str(exc)
        checks["subscription_auth_ok"] = False

    dr_health = _probe_http_health(DEFAULT_DR_GATEWAY_HEALTH_URLS)
    gptr_python = DEFAULT_GPTR_PYTHON.expanduser()
    gptr_available = gptr_python.is_file() and os.access(gptr_python, os.X_OK)
    search_env = DEFAULT_SEARCH_ENV_FILE.expanduser()
    search_env_present = search_env.is_file() and not search_env.is_symlink()

    dr_providers_supported: list[str] = []
    search_providers_supported: list[str] = []
    with suppress(Exception):
        from integrations.ouroboros_core.deep_research import DR_PROVIDERS
        dr_providers_supported = list(DR_PROVIDERS)
    with suppress(Exception):
        from integrations.ouroboros_ops.research_tools import SEARCH_PROVIDERS
        search_providers_supported = list(SEARCH_PROVIDERS)

    advisor_state: dict[str, Any] = {}
    advisor_ready = False
    with suppress(Exception):
        from integrations.ouroboros_core.advisor import DEFAULT_PI_ULTRA_STATE_PATH, resolve_pi_auth_path

        pi_auth = resolve_pi_auth_path()
        st_path = DEFAULT_PI_ULTRA_STATE_PATH.expanduser()
        if st_path.is_file():
            advisor_state = json.loads(st_path.read_text(encoding="utf-8"))
        advisor_ready = bool(pi_auth.is_file() and advisor_state.get("ready") is True)
    if not advisor_ready:
        notes.append("Host ReadOnlyAdvisor Pi Ultra state not ready (non-blocking for preflight; advisor may degrade/skip).")

    if not dr_health.get("ok") and not gptr_available:
        notes.append("Neither web DR gateway nor gpt_researcher venv detected (DR will be disabled).")

    checks["hard_boundaries_enforced"] = (
        HARD_BOUNDARIES["gpu_count"] == 0
        and HARD_BOUNDARIES["network_mode"] == "none"
        and HARD_BOUNDARIES["platform"] is False
        and HARD_BOUNDARIES["submission"] is False
        and HARD_BOUNDARIES["eval"] == "disabled"
        and HARD_BOUNDARIES["zero_credentials_in_container"] is True
    )
    overall_pass = all(checks.values())

    receipt = {
        "schema": "prep-agent-preflight-v1",
        "verified_at_utc": _utc_iso(),
        "slug": args.slug,
        "run_dir": str(run_dir),
        "fetched_dir": str(fetched_resolved),
        "overall_pass": overall_pass,
        "formal_run_started": False,
        "llm_calls": 0,
        "dr_calls": 0,
        "boundaries": dict(HARD_BOUNDARIES),
        "checks": checks,
        "runtime": {
            "rsi_system_agent_root": str(rsi_root),
            "pi_runtime_dir": str(pi_runtime_dir),
            "pi_version": pi_version_actual,
            "docker_image": docker_image,
            "docker_image_id": image_id,
            "docker_error": docker_err,
            "model_id": DEFAULT_MODEL_ID,
            "model_api": DEFAULT_MODEL_API,
            "prep_skill_sha256": _file_sha256(skill_path) if skill_path.is_file() else None,
            "subscription_auth_error": auth_err,
            "search_env_present": search_env_present,
            "search_providers_supported": search_providers_supported,
            "dr_providers_supported": dr_providers_supported,
            "dr_daily_ledger_path": str(DEFAULT_DR_DAILY_LEDGER.expanduser()),
            "dr_gateway_health": dr_health,
            "gptr_python_available": gptr_available,
            "advisor_ready": advisor_ready,
            "advisor_max_calls": int(args.max_advisor),
            "dr_max_calls": int(args.max_dr),
            "budget_minutes": int(args.budget_minutes),
        },
        "notes": notes,
    }
    _atomic_write_json(run_dir / "PREP_PREFLIGHT.json", receipt)
    return overall_pass, receipt


def build_container_mounts(
    *,
    public_cfg: Path,
    fetched_dir: Path,
    dr_dir: Path,
    skills_dir_host: Path,
    exts_dir_host: Path | None,
    skills_ro_dir: Path,
    existing_brief_staged: Path | None = None,
) -> dict[str, Path]:
    mounts: dict[str, Path] = {
        "/inputs/gen2": public_cfg,
        "/inputs/gen2/dr": dr_dir,
        "/inputs/prep_fetched": fetched_dir,
        "/inputs/skills": skills_dir_host,
        "/readonly/rsi-skills-2.0.2": skills_ro_dir,
    }
    if exts_dir_host is not None:
        mounts["/inputs/pi-extensions"] = exts_dir_host
    if existing_brief_staged is not None:
        mounts["/inputs/existing_brief"] = existing_brief_staged
    return mounts


def verify_formal_run_outcome(
    *,
    container_rc: int | None,
    pi_events: dict[str, Any],
    finish_requested: dict[str, Any] | None,
    prep_out_dir: Path,
    fetched_dir: Path,
    run_id: str,
    slug: str,
    run_started_at: float,
) -> tuple[bool, dict[str, Any], dict[str, Any]]:
    """Verify formal run outputs: guard ok + fresh artifacts + run/slug binding + clean completion."""
    import guard as prep_guard

    guard_report = prep_guard.audit_prep_outputs(
        prep_out_dir,
        fetch_dir=fetched_dir,
        expected_run_id=run_id,
        expected_slug=slug,
    )
    fresh_artifacts: dict[str, bool] = {}
    for rel in prep_guard.REQUIRED_PREP_FILES:
        fp = prep_out_dir / rel
        fresh_artifacts[rel] = fp.is_file() and fp.stat().st_mtime >= (run_started_at - 1.0)
    all_fresh = all(fresh_artifacts.values())
    completion_verified = bool(
        finish_requested is not None
        or (pi_events.get("ok") is True and pi_events.get("final_stop_reason") == "stop" and all_fresh)
    )
    checks = {
        "container_rc_zero": container_rc == 0,
        "pi_events_ok": pi_events.get("ok") is True,
        "all_required_artifacts_fresh": all_fresh,
        "completion_verified": completion_verified,
        "guard_ok": guard_report.get("ok") is True,
    }
    return all(checks.values()), checks, guard_report


def verify_turn0_smoke_outcome(
    *,
    container_rc: int | None,
    pi_events: dict[str, Any],
    final_cost: dict[str, Any],
    relay_rows: list[dict[str, Any]],
    telemetry_path: Path | None,
    pre_mount_gate: dict[str, Any],
) -> tuple[bool, dict[str, Any]]:
    """Verify real Turn-0 smoke: assistant PREP_TURN0_OK, clean stopReason, tool execution, relay tokens, telemetry."""
    reqs = int(final_cost.get("requests", len(relay_rows)))
    errs = int(final_cost.get("errors", 0))
    in_tok = int(final_cost.get("input_tokens", 0))
    out_tok = int(final_cost.get("output_tokens", 0))
    tel_rows = _read_jsonl_lf(telemetry_path) if telemetry_path is not None else []
    tel_msg_rows = [r for r in tel_rows if r.get("type") == "message"]

    assistant_marker = "PREP_TURN0_OK" in str(pi_events.get("final_assistant_text") or "") or (
        "PREP_TURN0_OK" in str(pi_events.get("all_assistant_text") or "")
    )
    checks = {
        "pre_mount_zero_cred_ok": pre_mount_gate.get("ok") is True,
        "container_rc_zero": container_rc == 0,
        "pi_events_ok": pi_events.get("ok") is True,
        "assistant_marker_present": assistant_marker,
        "tool_call_succeeded": int(pi_events.get("successful_tool_calls") or 0) >= 1 and bool(pi_events.get("last_tool_ok")),
        "model_response_ok": reqs >= 1 and errs == 0 and in_tok > 0 and out_tok > 0,
        "telemetry_exported": len(tel_msg_rows) >= 1,
    }
    return all(checks.values()), {
        **checks,
        "telemetry_message_rows": len(tel_msg_rows),
    }


def run_container_session(args: argparse.Namespace, *, fetched_dir: Path, preflight_receipt: dict[str, Any]) -> int:
    """Launch 0-GPU isolated Pi 1.10.0 container backed by ouroboros_core Host services, then run strict verification."""
    rsi_root = Path(args.rsi_system_agent_root).expanduser().resolve()
    _bootstrap_imports(rsi_root, DEFAULT_PI_RUNTIME_DIR)

    from integrations.ouroboros_core.advisor import PiUltraAuthTracker, ReadOnlyAdvisor, SharedCallBudget
    from integrations.ouroboros_core.boundary import CATALOG
    from integrations.ouroboros_core.box import Docker, Limits
    from integrations.ouroboros_core.deep_research import DR_PROVIDERS, DeepResearchManager
    from integrations.ouroboros_core.executor import DEFAULT_RUNTIME_EXTENSIONS, ENDPOINT, Pi
    from integrations.ouroboros_core.model_budget import RequestBudget
    from integrations.ouroboros_core.model_relay import ModelRelay, serve
    from integrations.ouroboros_core.service import HostSocket
    from integrations.ouroboros_core.telemetry_export import default_telemetry_dir, safe_run_id
    from integrations.ouroboros_ops.research_tools import PaperSearch, WebFetch
    from integrations.ouroboros_ops.run_routing import BoundedWebSearch, stage_extensions
    from integrations.ouroboros_ops.subscription_auth import Subscription, TokenStore

    run_dir = Path(args.run_dir).expanduser().resolve()
    work_dir = run_dir / "work"
    prep_out_dir = work_dir / "prep_out"
    dr_dir = run_dir / "dr"
    is_smoke = bool(args.turn0_smoke)

    # P1-02: Fail-closed before launching formal run if work/prep_out is non-empty
    if not is_smoke and prep_out_dir.exists():
        existing_entries = list(prep_out_dir.iterdir())
        if existing_entries:
            err_receipt = {
                "schema": "prep-agent-receipt-v1",
                "mode": "formal",
                "ok": False,
                "error_code": "non_empty_prep_out",
                "error": f"Refusing to reuse non-empty prep_out directory ({len(existing_entries)} existing items): {prep_out_dir}",
                "slug": args.slug,
                "boundaries": dict(HARD_BOUNDARIES),
            }
            _atomic_write_json(run_dir / "PREP_RECEIPT.json", err_receipt)
            print(json.dumps(err_receipt, indent=2, ensure_ascii=False))
            return 1

    work_dir.mkdir(parents=True, exist_ok=True)
    prep_out_dir.mkdir(parents=True, exist_ok=True)
    dr_dir.mkdir(parents=True, exist_ok=True)

    safe_slug = "".join(c if c.isalnum() or c in "-_" else "_" for c in args.slug)[:40]
    run_id = f"prep-{safe_slug}-{'smoke' if is_smoke else 'run'}-{int(time.time())}"
    private_dir = (DEFAULT_STATE_BASE.expanduser() / run_id).resolve()
    private_dir.mkdir(mode=0o700, parents=True, exist_ok=True)

    started_at = time.time()
    wall_sec = 120 if is_smoke else max(60, int(args.budget_minutes) * 60)
    deadline = started_at + wall_sec
    session_id = str(uuid4())

    stage_root = run_dir / ("smoke-stage" if is_smoke else "runtime-stage")
    _safe_rmtree(stage_root)
    stage_root.mkdir(mode=0o755, parents=True, exist_ok=True)
    public_cfg = stage_root / "public-config"
    public_cfg.mkdir(mode=0o755, parents=True, exist_ok=True)
    # Pre-create nested mountpoint so runc can bind-mount /inputs/gen2/dr over read-only /inputs/gen2
    (public_cfg / "dr").mkdir(mode=0o755, exist_ok=True)

    # P1-03: Whitelisted staging of --existing-brief + unified pre-mount zero-credential gate
    existing_brief_staged: Path | None = None
    try:
        if args.existing_brief is not None:
            existing_brief_staged = stage_existing_brief_safe(args.existing_brief, stage_root / "existing-brief")
    except (OSError, PermissionError) as exc:
        err_doc = {
            "schema": "prep-agent-receipt-v1",
            "mode": "turn0_smoke" if is_smoke else "formal",
            "ok": False,
            "error_code": "pre_mount_existing_brief_rejected",
            "error": str(exc),
            "slug": args.slug,
            "run_id": run_id,
            "boundaries": dict(HARD_BOUNDARIES),
        }
        _atomic_write_json(run_dir / ("PREP_SMOKE_RECEIPT.json" if is_smoke else "PREP_RECEIPT.json"), err_doc)
        print(json.dumps(err_doc, indent=2, ensure_ascii=False))
        return 1

    skills_dir_host, container_skill_paths, skill_sha = _stage_prep_skills(stage_root, DEFAULT_SKILLS_RO_DIR)
    exts_dir_host, container_ext_paths = stage_extensions(DEFAULT_RUNTIME_EXTENSIONS, stage_root)

    opening_text = _build_opening_prompt(
        args.slug,
        run_id,
        has_existing_brief=existing_brief_staged is not None,
        budget_minutes=int(args.budget_minutes),
    )
    pi = Pi(
        model=DEFAULT_MODEL_ID,
        api=DEFAULT_MODEL_API,
        context_window=DEFAULT_CONTEXT_WINDOW,
        max_output_tokens=DEFAULT_MAX_OUTPUT_TOKENS,
        vision_input=True,
        skills=container_skill_paths,
        thinking="low" if is_smoke else "high",
        extensions=container_ext_paths,
    )
    pi.configure(public_cfg, opening_text)

    pre_mount_gate = run_pre_mount_zero_cred_gate(
        fetched_dir=fetched_dir,
        public_cfg=public_cfg,
        skills_dir_host=skills_dir_host,
        existing_brief_staged=existing_brief_staged,
    )
    if not pre_mount_gate["ok"]:
        err_doc = {
            "schema": "prep-agent-receipt-v1",
            "mode": "turn0_smoke" if is_smoke else "formal",
            "ok": False,
            "error_code": "pre_mount_zero_cred_gate_failed",
            "slug": args.slug,
            "run_id": run_id,
            "boundaries": dict(HARD_BOUNDARIES),
            "pre_mount_gate": pre_mount_gate,
        }
        _atomic_write_json(run_dir / ("PREP_SMOKE_RECEIPT.json" if is_smoke else "PREP_RECEIPT.json"), err_doc)
        print(json.dumps(err_doc, indent=2, ensure_ascii=False))
        return 1

    token_store = TokenStore()
    token_store.validate()
    subscription = Subscription(token_store, policy="pause", used_percent_limit=0.0)

    budget = RequestBudget(
        private_dir / "budget.sqlite",
        run_id,
        deadline,
        max_requests=8 if is_smoke else 160,
        max_cost_usd="0",
        account=f"prep-{'smoke' if is_smoke else 'formal'}",
        account_max_cost_usd="0",
        account_max_in_flight=4,
        max_in_flight=4,
        pricing={
            "model": DEFAULT_MODEL_ID,
            "context_window": DEFAULT_CONTEXT_WINDOW,
            "max_output_tokens": DEFAULT_MAX_OUTPUT_TOKENS,
            "input_per_million": "0",
            "output_per_million": "0",
            "cached_input_per_million": "0",
            "cache_write_per_million": "0",
        },
        allowed_models=[DEFAULT_MODEL_ID],
    )

    smoke_prompt = (
        "执行极短 Turn-0 只读自检（严禁写入 /work/prep_out，严禁调用 `rsi dr submit` 或 `rsi advisor consult`）：\n"
        "用一条 bash 命令依次验证：\n"
        "1. `\"$GEN2_PI_CLI_BIN\" --version` 等于 `1.10.0`；\n"
        "2. `/inputs/skills/prep-agent/SKILL.md` 可读且含 `name: prep-agent` 与 `description:`；\n"
        "3. `rsi status` 返回 `ok: true` 且 `boundaries.gpu_count == 0`；\n"
        "4. `python3 /inputs/prep_fetched/public_intel/lookup.py summary --json` 返回有效 JSON；\n"
        "5. `rsi search --provider github --query \"wellbore curve tracing\" --limit 3` 返回 `ok: true`；\n"
        "6. `rsi asset search resnet` 返回 `ok: true`；\n"
        "7. `rsi advisor status` 返回 `ok: true`；\n"
        "8. 确认 `~/.pi/agent/auth.json` 不存在，且 `/scratch/pi/models.json` 中所有 provider 的 `apiKey` 均为占位符 `rsi-local-relay`（无真实密钥）。\n"
        "全部命令执行成功后，仅输出一行 `PREP_TURN0_OK` 紧跟紧凑 JSON 摘要，立即结束。"
    )
    container_cmd = [
        "/usr/bin/timeout",
        "--kill-after=5s",
        f"{wall_sec}s",
        *pi.argv(
            session_id,
            prompt=smoke_prompt if is_smoke else None,
            session_dir="/scratch/smoke-sessions" if is_smoke else "/work/.pi/sessions",
        ),
    ]

    docker = Docker(DEFAULT_DOCKER_IMAGE, image_profile="full")
    limits = Limits(cpus=8, memory_gib=16, shm_gib=4, pids=512)
    container_name = f"prep-agent-{safe_slug}-{'smoke' if is_smoke else 'run'}-{os.getpid()}"
    container_id: str | None = None
    container_rc: int | None = None
    final_cost: dict[str, Any] = {}
    telemetry_dir = default_telemetry_dir()
    telemetry_path = telemetry_dir / f"{safe_run_id(run_id)}.jsonl"

    stop_event = threading.Event()
    signal.signal(signal.SIGTERM, lambda _s, _f: stop_event.set())
    signal.signal(signal.SIGINT, lambda _s, _f: stop_event.set())

    public_mounts = build_container_mounts(
        public_cfg=public_cfg,
        fetched_dir=fetched_dir,
        dr_dir=dr_dir,
        skills_dir_host=skills_dir_host,
        exts_dir_host=exts_dir_host,
        skills_ro_dir=DEFAULT_SKILLS_RO_DIR,
        existing_brief_staged=existing_brief_staged,
    )

    relay_audit_path = private_dir / "model-relay.jsonl"
    log_path = run_dir / ("PREP_SMOKE.log" if is_smoke else "PREP_SESSION.log")

    with ExitStack() as stack:
        sockets = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="prep-sock-", dir="/tmp")))
        scratch_dir = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="prep-scratch-", dir="/tmp")))

        relay = ModelRelay(
            sockets / "model.sock",
            None,
            relay_audit_path,
            budget=budget,
            subscription=subscription,
            endpoint=ENDPOINT[pi.api],
            session=session_id,
            cost_summary_path=run_dir / ("SMOKE_COST_SUMMARY.json" if is_smoke else "COST_SUMMARY.json"),
            telemetry_export_dir=telemetry_dir,
            run_id=run_id,
            run_dir=run_dir,
        )
        stack.enter_context(serve(relay))

        # P2-01: Always construct BoundedWebSearch so #476 GitHub provider works even without Tavily/Serper env
        search_env = DEFAULT_SEARCH_ENV_FILE.expanduser()
        research_audit = private_dir / "research-audit.jsonl"
        search_fn = build_web_search_adaptive(
            BoundedWebSearch,
            search_env,
            max_calls_per_run=40,
            audit_log=research_audit,
        ).search
        web_fetch = WebFetch(audit_log=research_audit)
        stack.callback(web_fetch.close)
        paper_search = PaperSearch(audit_log=research_audit)

        dr_manager = None
        dr_meta: dict[str, Any] = {}
        dr_health = preflight_receipt.get("runtime", {}).get("dr_gateway_health") or {}
        if not is_smoke and int(args.max_dr) > 0 and (dr_health.get("ok") or preflight_receipt.get("runtime", {}).get("gptr_python_available")):
            dr_manager, dr_meta = build_dr_manager_adaptive(
                DeepResearchManager,
                run_dir=run_dir,
                private_dir=private_dir,
                live=True,
                requested_providers=_parse_csv(args.dr_providers),
                max_per_run=int(args.max_dr),
                max_per_day=max(12, int(args.max_dr) * 2),
                gateway_health_url=str(dr_health.get("url") or DEFAULT_DR_GATEWAY_HEALTH_URLS[0]),
                web_research_bin=DEFAULT_WEB_RESEARCH_BIN,
                search_env_file=search_env,
                deadline=deadline,
                daily_ledger_path=DEFAULT_DR_DAILY_LEDGER,
                known_providers=DR_PROVIDERS,
            )
            stack.callback(dr_manager.close)

        advisor = None
        if int(args.max_advisor) > 0:
            pi_bin_host = DEFAULT_PI_RUNTIME_DIR / "bin" / "pi"
            adv_budget = SharedCallBudget(
                max_calls_per_run=int(args.max_advisor),
                max_concurrent_calls=2,
                state_path=private_dir / "advisor-budget.json",
                audit_logs=(private_dir / "advisor-audit.jsonl",),
            )
            auth_tracker = PiUltraAuthTracker(
                pi_bin=pi_bin_host,
                proxy_url=DEFAULT_ADVISOR_PROXY_URL,
                **({"state_path": private_dir / "smoke-pi-ultra-state.json"} if is_smoke else {}),
            )
            advisor = ReadOnlyAdvisor(
                workspace_root=work_dir,
                run_id=run_id,
                pi_bin=pi_bin_host,
                proxy_url=DEFAULT_ADVISOR_PROXY_URL,
                phanthy_origin=DEFAULT_PHANTHY_ORIGIN,
                phanthy_key_file=str(DEFAULT_PHANTHY_KEY_FILE.expanduser()),
                auth_tracker=auth_tracker,
                audit_log=private_dir / "advisor-audit.jsonl",
                shared_budget=adv_budget,
            )

        adapter = PrepHostAdapter(
            run_id=run_id,
            private=private_dir,
            deadline=deadline,
            relay=relay,
            dr=dr_manager,
            advisor=advisor,
            search=search_fn,
            fetch=web_fetch.fetch,
            paper=paper_search.search,
            asset_search=lambda q="", **kw: search_asset_catalog_readonly(CATALOG, q, **kw),
        )
        stack.enter_context(serve(HostSocket(sockets / "host.sock", adapter)))

        try:
            # Strict 0-GPU (gpu=None, lease=None), NetworkMode=none (enforced by Docker.create + no egress.sock)
            container_id = docker.create(
                container_name,
                container_cmd,
                work=work_dir,
                scratch=scratch_dir,
                sockets=sockets,
                public=public_mounts,
                assets={},
                gpu=None,
                lease=None,
                limits=limits,
                extra_env={"PREP_RUN_ID": run_id, "PREP_SLUG": args.slug},
            )
            with log_path.open("wb") as log_fh:
                proc = docker.attach(container_id, log_fh)
                while proc.poll() is None:
                    if stop_event.is_set() or time.time() >= deadline + 10:
                        docker.stop(container_id)
                        break
                    time.sleep(0.5 if is_smoke else 2.0)
                container_rc = proc.wait(timeout=15)
            final_cost = relay.cost_summary()
        finally:
            if container_id is not None:
                docker.stop(container_id)
                docker.remove(container_id)

    log_text = log_path.read_text(encoding="utf-8", errors="replace") if log_path.is_file() else ""
    pi_events = parse_pi_json_events(log_text)
    relay_rows = _read_jsonl_lf(relay_audit_path)

    if is_smoke:
        ok, smoke_checks = verify_turn0_smoke_outcome(
            container_rc=container_rc,
            pi_events=pi_events,
            final_cost=final_cost,
            relay_rows=relay_rows,
            telemetry_path=telemetry_path,
            pre_mount_gate=pre_mount_gate,
        )
        guard_report = None
        outcome_checks = smoke_checks
    else:
        ok, outcome_checks, guard_report = verify_formal_run_outcome(
            container_rc=container_rc,
            pi_events=pi_events,
            finish_requested=adapter.finish_requested,
            prep_out_dir=prep_out_dir,
            fetched_dir=fetched_dir,
            run_id=run_id,
            slug=args.slug,
            run_started_at=started_at,
        )

    receipt = {
        "schema": "prep-agent-receipt-v1",
        "mode": "turn0_smoke" if is_smoke else "formal",
        "ok": ok,
        "slug": args.slug,
        "run_id": run_id,
        "finished_at_utc": _utc_iso(),
        "elapsed_sec": round(time.time() - started_at, 2),
        "container_name": container_name,
        "container_rc": container_rc,
        "prep_skill_sha256": skill_sha,
        "boundaries": dict(HARD_BOUNDARIES),
        "pre_mount_gate": pre_mount_gate,
        "pi_events": {k: v for k, v in pi_events.items() if k != "all_assistant_text"},
        "finish_requested": adapter.finish_requested,
        "checks": outcome_checks,
        "dr_config": dr_meta,
        "cost_summary": final_cost,
        "telemetry_path": str(telemetry_path),
        "guard_report": guard_report,
    }
    receipt_path = run_dir / ("PREP_SMOKE_RECEIPT.json" if is_smoke else "PREP_RECEIPT.json")
    _atomic_write_json(receipt_path, receipt)
    print(json.dumps(receipt, indent=2, ensure_ascii=False))
    return 0 if ok else 1


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Same-source 0-GPU launcher for prep-agent (reuses ouroboros_core).")
    ap.add_argument("--slug", required=True, help="Kaggle competition slug")
    ap.add_argument("--run-dir", required=True, type=Path, help="Output directory for this prep run")
    ap.add_argument("--existing-brief", type=Path, default=None, help="Optional existing read-only brief file or directory")
    ap.add_argument("--owned-receipts-dir", type=Path, default=None, help="Optional owned submission receipts directory")
    ap.add_argument("--extra-dataset-slug", action="append", default=[], help="Extra linked Kaggle dataset slug(s) <owner/slug>")
    ap.add_argument("--budget-minutes", type=int, default=40, help="Wall-clock budget in minutes (default 40)")
    ap.add_argument("--fetch-only", action="store_true", help="Only run deterministic Kaggle fetch and exit")
    ap.add_argument("--skip-fetch", action="store_true", help="Skip Kaggle fetch and reuse --fetched-dir")
    ap.add_argument("--fetched-dir", type=Path, default=None, help="Existing fetched intel dir (required with --skip-fetch)")
    ap.add_argument("--preflight-only", action="store_true", help="Run read-only preflight checks without LLM/container")
    ap.add_argument("--turn0-smoke", action="store_true", help="Run <=120s 0-GPU Turn-0 container smoke")
    ap.add_argument("--dr-providers", default=DEFAULT_DR_PROVIDERS_CSV, help=f"Comma-separated DR providers (default {DEFAULT_DR_PROVIDERS_CSV})")
    ap.add_argument("--max-dr", type=int, default=6, help="Max DR jobs per run (default 6)")
    ap.add_argument("--max-advisor", type=int, default=4, help=f"Max ReadOnlyAdvisor calls per run (0..{MAX_ADVISOR_CALLS_CAP}, default 4)")
    ap.add_argument(
        "--rsi-system-agent-root",
        type=Path,
        default=DEFAULT_RSI_SYSTEM_AGENT_ROOT,
        help=f"Path to rsi-system-agent repo (default {DEFAULT_RSI_SYSTEM_AGENT_ROOT})",
    )
    args = ap.parse_args(argv)
    if args.skip_fetch and args.fetched_dir is None:
        ap.error("--skip-fetch requires --fetched-dir")
    if args.budget_minutes <= 0:
        ap.error("--budget-minutes must be > 0")
    if args.max_dr < 0:
        ap.error("--max-dr must be >= 0")
    if not (0 <= args.max_advisor <= MAX_ADVISOR_CALLS_CAP):
        ap.error(f"--max-advisor must be in 0..{MAX_ADVISOR_CALLS_CAP} (got {args.max_advisor})")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    run_dir = Path(args.run_dir).expanduser().resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    fetched_dir = Path(args.fetched_dir).expanduser().resolve() if args.skip_fetch else (run_dir / "fetched")

    if not args.skip_fetch and not args.preflight_only:
        import fetch_kaggle_intel as fki

        cred = fki.load_kaggle_credential()
        client = fki.KaggleReadClient(cred)
        manifest = fki.fetch_kaggle_intel(
            slug=args.slug,
            out_dir=fetched_dir,
            client=client,
            owned_receipts_dir=args.owned_receipts_dir,
            extra_dataset_slugs=args.extra_dataset_slug,
        )
        fetch_ok = manifest.get("ok") is True
        _atomic_write_json(run_dir / "PREP_FETCH_RECEIPT.json", {
            "schema": "prep-fetch-receipt-v1",
            "ok": fetch_ok,
            "slug": args.slug,
            "fetched_dir": str(fetched_dir),
            "sources": manifest.get("sources"),
            "counts": manifest.get("counts"),
            "discovered_datasets": manifest.get("discovered_datasets"),
            "warnings": manifest.get("warnings"),
        })
        if not fetch_ok:
            print(json.dumps({"ok": False, "error": "critical_fetch_source_failed", "sources": manifest.get("sources")}, indent=2, ensure_ascii=False))
            return 1
        if args.fetch_only:
            print(json.dumps({"ok": True, "mode": "fetch_only", "fetched_dir": str(fetched_dir), "sources": manifest.get("sources"), "counts": manifest.get("counts")}, indent=2, ensure_ascii=False))
            return 0
    elif args.fetch_only:
        print(json.dumps({"ok": True, "mode": "fetch_only_skipped", "fetched_dir": str(fetched_dir)}, indent=2, ensure_ascii=False))
        return 0

    overall_preflight, preflight_receipt = run_preflight(args, fetched_dir=fetched_dir)
    if args.preflight_only:
        print(json.dumps(preflight_receipt, indent=2, ensure_ascii=False))
        return 0 if overall_preflight else 1

    if not overall_preflight:
        print(json.dumps({"ok": False, "error": "preflight_failed", "preflight": preflight_receipt}, indent=2, ensure_ascii=False))
        return 1

    return run_container_session(args, fetched_dir=fetched_dir, preflight_receipt=preflight_receipt)


if __name__ == "__main__":
    raise SystemExit(main())
