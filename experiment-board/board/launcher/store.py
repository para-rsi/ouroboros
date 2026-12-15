"""Safe file I/O helpers and atomic file-locked persistence mixin for LauncherManager."""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import os
import re
import stat
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

try:
    import yaml  # type: ignore
except ImportError:  # pragma: no cover
    yaml = None  # type: ignore

from board.io_utils import atomic_write_json_secure as _atomic_write_json
from board.launcher import astra63
from board.launcher.schema import (
    _ACTIVE_PHASES,
    _KAGGLE_MAIN_ACCOUNT,
    _PARAM_BY_KEY,
    _PARAM_GROUPS,
    _PLAN_TTL_SECONDS,
    _SAFE_LABEL_RE,
    _SAFE_RUN_ID_RE,
    _SECRET_FIELD_SUBSTRINGS,
    _coerce_param,
    _redact_secrets,
)

@contextlib.contextmanager
def _flock_path(path: Optional[Path]) -> Iterator[None]:
    if path is None:
        yield
        return
    lock_file = path.parent / f".{path.name}.lock"
    lock_file.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(lock_file), os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


def _read_json_safe(path: Path) -> Optional[Dict[str, Any]]:
    try:
        if path.is_symlink() or not path.is_file():
            return None
        raw = json.loads(path.read_text(encoding="utf-8", errors="replace"))
        return raw if isinstance(raw, dict) else None
    except (OSError, ValueError):
        return None


def _read_yaml_safe(path: Path) -> Optional[Dict[str, Any]]:
    try:
        if path.is_symlink() or not path.is_file():
            return None
        text = path.read_text(encoding="utf-8", errors="replace")
        if yaml is not None:
            doc = yaml.safe_load(text)
            return doc if isinstance(doc, dict) else None
    except Exception:
        return None
    return None


def _safe_resolve_under(
    target: Path,
    allowed_roots: Sequence[Path],
    *,
    expect: str = "any",
    allow_missing_leaf: bool = False,
    allow_dot_segments: bool = False,
) -> Optional[Path]:
    """Strictly verify `target` resides under one of `allowed_roots` without symlink or dot-dir escapes."""
    raw_str = str(target)
    if not raw_str or "\x00" in raw_str:
        return None
    if ".." in target.parts:
        return None
    try:
        resolved = target.resolve(strict=not allow_missing_leaf)
    except OSError:
        return None

    matched_root: Optional[Path] = None
    for root in allowed_roots:
        try:
            r_root = root.resolve()
        except OSError:
            continue
        if resolved == r_root or resolved.is_relative_to(r_root):
            matched_root = r_root
            break
    if matched_root is None:
        return None

    # Walk segments strictly below matched_root to reject symlinks and hidden dot-directories.
    try:
        rel_parts = resolved.relative_to(matched_root).parts
    except ValueError:
        return None
    if not allow_dot_segments:
        for seg in rel_parts:
            if seg.startswith("."):
                return None

    # Also verify no symlink along the original path from matched_root downward (when target itself is under root)
    try:
        orig_abs = target if target.is_absolute() else (Path.cwd() / target)
        # Check leaf symlink directly if it exists
        if orig_abs.is_symlink():
            return None
        cur = matched_root
        for seg in rel_parts:
            cur = cur / seg
            if cur.is_symlink():
                return None
    except OSError:
        return None

    if expect == "file":
        if not resolved.is_file():
            return None
    elif expect == "dir":
        if not resolved.is_dir():
            return None
    elif expect == "missing":
        if resolved.exists():
            return None
    return resolved


def _resolve_snapshot_script_under_run(
    snap_path_raw: Any,
    *,
    run_dir: Path,
    allowed_roots: Sequence[Path],
) -> Optional[Tuple[Path, Path]]:
    """Validate frozen host_snapshot dir & scripts/gen2_run.py strictly inside run_dir and allowed_roots."""
    if not isinstance(snap_path_raw, str) or not snap_path_raw.strip():
        return None
    resolved_run_dir = _safe_resolve_under(run_dir, allowed_roots, expect="dir")
    if resolved_run_dir is None:
        return None
    snap_dir = _safe_resolve_under(Path(snap_path_raw.strip()), [resolved_run_dir], expect="dir", allow_dot_segments=False)
    if snap_dir is None:
        return None
    snap_script = _safe_resolve_under(snap_dir / "scripts" / "gen2_run.py", [snap_dir], expect="file", allow_dot_segments=False)
    return (snap_dir, snap_script) if snap_script is not None else None


_IMAGE_ID_RE = re.compile(r"^sha256:[A-Za-z0-9]{4,}$")
_GW_KEY_VARS = frozenset({"RSI_MODEL_API_KEY", "KAGGLE_PHANROUTER_API_KEY", "PHANROUTER_API_KEY", "OPENAI_API_KEY"})
_SEARCH_KEY_VARS = frozenset({"TAVILY_API_KEY", "SERPER_API_KEY"})


def _is_valid_image_id(raw: Any) -> bool:
    return isinstance(raw, str) and bool(_IMAGE_ID_RE.match(raw.strip()))


def _hash_file_bytes(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _dir_tree_sha256(root: Path) -> str:
    """Deterministic digest over a directory tree without following symlinks."""
    h = hashlib.sha256()

    def _walk(cur: Path, prefix: str) -> None:
        with os.scandir(cur) as it:
            entries = sorted(it, key=lambda e: e.name)
        for entry in entries:
            rel = f"{prefix}/{entry.name}" if prefix else entry.name
            st = os.lstat(entry.path)
            if stat.S_ISLNK(st.st_mode):
                target = os.readlink(entry.path)
                h.update(f"L\0{rel}\0{target}\n".encode("utf-8", errors="surrogateescape"))
            elif stat.S_ISDIR(st.st_mode):
                h.update(f"D\0{rel}\0{int(st.st_mtime_ns)}\n".encode("utf-8", errors="surrogateescape"))
                _walk(Path(entry.path), rel)
            elif stat.S_ISREG(st.st_mode):
                fhash = _hash_file_bytes(Path(entry.path))
                h.update(
                    f"F\0{rel}\0{int(st.st_size)}\0{int(st.st_mtime_ns)}\0{fhash}\n".encode(
                        "utf-8", errors="surrogateescape"
                    )
                )
            else:
                h.update(f"O\0{rel}\0{int(st.st_mode)}\n".encode("utf-8", errors="surrogateescape"))

    _walk(root, "")
    return h.hexdigest()


def _input_fingerprint(path: Path, *, allow_dir: bool = True) -> Optional[Dict[str, Any]]:
    """Single canonical fingerprint generator for regular files and (optionally) directories.

    Rejects symlinks and special files. Preserves mtime_ns and content digest for both
    regular files and directory trees so unchanged inputs never false-409 while real drift
    (content, mtime_ns, missing, symlink swap, or nested dir change) is rejected fail-closed.
    """
    try:
        st = os.lstat(path)
        if stat.S_ISLNK(st.st_mode):
            return None
        resolved_str = str(path.resolve())
        if stat.S_ISREG(st.st_mode):
            return {
                "path": resolved_str,
                "kind": "file",
                "mtime_ns": int(st.st_mtime_ns),
                "size": int(st.st_size),
                "sha256": _hash_file_bytes(path),
            }
        if allow_dir and stat.S_ISDIR(st.st_mode):
            return {
                "path": resolved_str,
                "kind": "dir",
                "mtime_ns": int(st.st_mtime_ns),
                "tree_sha256": _dir_tree_sha256(path),
            }
        return None
    except OSError:
        return None


def _file_fingerprint(path: Path) -> Optional[Dict[str, Any]]:
    return _input_fingerprint(path, allow_dir=False)


def _verify_input_fingerprints(fps: Sequence[Dict[str, Any]]) -> Optional[str]:
    """Verify frozen preflight input fingerprints (files, directories, and legacy file entries)."""
    for item in fps:
        if not isinstance(item, dict):
            return "changed:invalid"
        raw_path = str(item.get("path") or "").strip()
        if not raw_path:
            return "missing:"
        p = Path(raw_path)
        kind = str(item.get("kind") or "file")
        if kind == "dir":
            cur = _input_fingerprint(p, allow_dir=True)
            if cur is None or cur.get("kind") != "dir":
                return f"missing:{p.name}"
            if cur["path"] != raw_path:
                return f"changed:{p.name}"
            if cur["mtime_ns"] != item.get("mtime_ns"):
                return f"changed:{p.name}"
            if "tree_sha256" in item and cur.get("tree_sha256") != item.get("tree_sha256"):
                return f"changed:{p.name}"
            continue
        if kind == "file":
            cur = _input_fingerprint(p, allow_dir=False)
            if cur is None:
                return f"missing:{p.name}"
            if cur["path"] != raw_path:
                return f"changed:{p.name}"
            if cur["sha256"] != item.get("sha256") or cur["mtime_ns"] != item.get("mtime_ns"):
                return f"changed:{p.name}"
            if "size" in item and cur["size"] != item.get("size"):
                return f"changed:{p.name}"
            continue
        return f"changed:{p.name}"
    return None


def _parse_iso_utc(raw: Any) -> Optional[float]:
    if not isinstance(raw, str) or not raw.strip():
        return None
    s = raw.strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    except ValueError:
        return None


def _natural_sort_key(text: str) -> Tuple[Any, ...]:
    parts = re.split(r"(\d+)", text.lower())
    return tuple((0, int(p)) if p.isdigit() else (1, p) for p in parts)


def _slugify_unit(raw: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", str(raw or "").strip()).strip("-.")
    if not cleaned:
        cleaned = "run"
    return cleaned[:96]


def _default_dr_health_fetcher(url: str, timeout: float = 2.0) -> Dict[str, Any]:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    req = urllib.request.Request(url, method="GET", headers={"Accept": "application/json"})
    try:
        with opener.open(req, timeout=timeout) as resp:
            raw = json.loads(resp.read().decode("utf-8", errors="replace"))
            if isinstance(raw, dict):
                return {
                    "ok": bool(raw.get("ok")),
                    "service": raw.get("service"),
                    "daily_usage": raw.get("daily_usage"),
                    "queues": raw.get("queues"),
                    "url": url,
                }
            return {"ok": False, "error": "invalid_response", "url": url}
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
        return {"ok": False, "error": str(exc)[:160], "url": url}


def _default_subprocess_runner(
    cmd: Sequence[str],
    *,
    cwd: Optional[str] = None,
    env: Optional[Dict[str, str]] = None,
    timeout: float = 15.0,
) -> subprocess.CompletedProcess:
    return subprocess.run(
        list(cmd),
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
        shell=False,
    )


def _probe_python_binary(
    py_path: Path,
    runner: Callable[..., subprocess.CompletedProcess],
) -> Dict[str, Any]:
    """Require Python >= 3.12 running inside a real venv (sys.prefix != sys.base_prefix) with hashlib.file_digest."""
    info: Dict[str, Any] = {
        "path": str(py_path),
        "exists": py_path.is_file(),
        "ok": False,
        "version": None,
        "has_file_digest": False,
        "in_venv": False,
        "error": None,
    }
    if not py_path.is_file() or not os.access(py_path, os.X_OK):
        info["error"] = "not_executable"
        return info
    try:
        proc = runner(
            [
                str(py_path),
                "-c",
                "import sys, hashlib; print(f'{sys.version_info[0]}.{sys.version_info[1]}.{sys.version_info[2]}|{int(hasattr(hashlib, \"file_digest\"))}|{int(sys.prefix != sys.base_prefix)}')",
            ],
            timeout=5.0,
        )
        if proc.returncode != 0:
            info["error"] = (proc.stderr or proc.stdout or f"rc={proc.returncode}").strip()[:120]
            return info
        lines = [ln.strip() for ln in (proc.stdout or "").splitlines() if ln.strip()]
        if not lines:
            info["error"] = "empty_probe_output"
            return info
        parts_raw = lines[-1].split("|")
        ver_str = parts_raw[0].strip()
        ver_parts = [int(x) for x in ver_str.split(".")[:3]]
        has_fd = len(parts_raw) >= 2 and parts_raw[1].strip() == "1"
        in_venv = len(parts_raw) >= 3 and parts_raw[2].strip() == "1"
        info["version"] = ver_str
        info["has_file_digest"] = has_fd
        info["in_venv"] = in_venv
        ver_ok = len(ver_parts) >= 2 and (ver_parts[0], ver_parts[1]) >= (3, 12)
        info["ok"] = bool(ver_ok and has_fd and in_venv)
        if not ver_ok:
            info["error"] = f"python_below_3_12:{ver_str}"
        elif not has_fd:
            info["error"] = f"missing_file_digest:{ver_str}"
        elif not in_venv:
            info["error"] = f"not_in_venv:{ver_str}"
        return info
    except Exception as exc:
        info["error"] = str(exc)[:120]
        return info


def _telemetry_freshness(updated_at: Any, now_ts: float) -> Tuple[Optional[int], str, Optional[str]]:
    if not isinstance(updated_at, (int, float)) or isinstance(updated_at, bool):
        return None, "unknown", None
    age = max(0, int(round(now_ts - float(updated_at))))
    if age <= 180:
        return age, "fresh", None
    mins = max(1, int(round(age / 60.0)))
    if age <= 600:
        return age, "lagging", f"遥测 {mins} 分钟未刷新，可能处于长评测或等待配额中"
    return age, "stale", f"遥测 {mins} 分钟未刷新，可能处于长评测/等待配额或外部进程已静默"


class LauncherStoreMixin:
    """Atomic file-locked CRUD for launcher jobs, plans, views, templates, and alerts."""

    # ── Atomic File-Locked Persistence ───────────────────────────────────────

    def _load_jobs_locked(self) -> None:
        if self.jobs_path is None or not self.jobs_path.is_file():
            self._jobs = []
            return
        try:
            doc = json.loads(self.jobs_path.read_text(encoding="utf-8"))
            if isinstance(doc, dict) and isinstance(doc.get("jobs"), list):
                self._jobs = [j for j in doc["jobs"] if isinstance(j, dict)]
            elif isinstance(doc, list):
                self._jobs = [j for j in doc if isinstance(j, dict)]
        except (OSError, ValueError):
            self._jobs = []

    def _save_jobs_locked(self) -> None:
        if self.jobs_path is None:
            return
        _atomic_write_json(
            self.jobs_path,
            {
                "schema": "rsi-launcher-jobs-v2",
                "updated_at": round(self._clock(), 3),
                "jobs": self._jobs[:200],
            },
            mode=0o600,
        )

    def _load_plans_locked(self) -> None:
        if self.plans_path is None or not self.plans_path.is_file():
            return
        try:
            doc = json.loads(self.plans_path.read_text(encoding="utf-8"))
            raw = doc.get("plans") if isinstance(doc, dict) else None
            if isinstance(raw, dict):
                cutoff = self._clock() - 300.0
                self._plans = {k: v for k, v in raw.items() if isinstance(k, str) and isinstance(v, dict) and float(v.get("expires_at") or 0.0) >= cutoff}
                if len(self._plans) < len(raw):
                    try:
                        self._save_plans_locked()
                    except OSError:
                        pass
        except (OSError, ValueError, TypeError):
            self._plans = {}

    def _save_plans_locked(self) -> None:
        now = self._clock()
        cutoff = now - 300.0
        self._plans = {pid: rec for pid, rec in self._plans.items() if float(rec.get("expires_at") or 0.0) >= cutoff}
        if len(self._plans) > 100:
            self._plans = dict(sorted(self._plans.items(), key=lambda kv: float(kv[1].get("created_at") or 0.0), reverse=True)[:100])
        if self.plans_path is not None:
            _atomic_write_json(self.plans_path, {"schema": "rsi-launcher-plans-v1", "updated_at": round(now, 3), "plans": self._plans}, mode=0o600)

    def get_plans(self) -> Dict[str, Any]:
        with self._lock:
            now = self._clock()
            return {"plans": [
                {"plan_id": plan_id, "expires_at": plan["expires_at"], "can_start": plan["can_start"]}
                for plan_id, plan in self._plans.items()
                if not plan.get("consumed") and float(plan.get("expires_at") or 0.0) > now
            ]}

    # ── Server-Side Views, Named Templates & Completion Alerts ───────────────

    @staticmethod
    def _default_line_view() -> Dict[str, Any]:
        return {
            "preset": "essential",
            "visible_keys": None,
            "active_view_id": None,
            "saved_views": [],
        }

    def _default_views_doc(self) -> Dict[str, Any]:
        return {
            "schema": "rsi-launcher-views-v1",
            "updated_at": 0.0,
            "by_line": {
                "kaggle": self._default_line_view(),
                "darvin": self._default_line_view(),
            },
        }

    @classmethod
    def _normalize_line_view(cls, raw: Any) -> Dict[str, Any]:
        fb = cls._default_line_view()
        if not isinstance(raw, dict):
            return fb
        preset = str(raw.get("preset") or "essential").strip().lower()
        if preset not in {"essential", "standard", "all", "custom", "saved"}:
            preset = "essential"
        vk_raw = raw.get("visible_keys")
        visible_keys: Optional[List[str]] = None
        if isinstance(vk_raw, list):
            seen: set[str] = set()
            visible_keys = []
            for k in vk_raw:
                if isinstance(k, str) and k.strip() in _PARAM_BY_KEY and k.strip() not in seen:
                    seen.add(k.strip())
                    visible_keys.append(k.strip())
        saved_views: List[Dict[str, Any]] = []
        seen_ids: set[str] = set()
        for sv in (raw.get("saved_views") or ()):
            if not isinstance(sv, dict):
                continue
            vid = str(sv.get("id") or "").strip()
            name = str(sv.get("name") or "").strip()[:32]
            keys_raw = sv.get("keys")
            if not vid or not name or not isinstance(keys_raw, list) or vid in seen_ids:
                continue
            seen_ids.add(vid)
            clean_keys = []
            k_seen: set[str] = set()
            for k in keys_raw:
                if isinstance(k, str) and k.strip() in _PARAM_BY_KEY and k.strip() not in k_seen:
                    k_seen.add(k.strip())
                    clean_keys.append(k.strip())
            saved_views.append(
                {
                    "id": vid[:48],
                    "name": name,
                    "keys": clean_keys,
                    "updated_at": float(sv.get("updated_at") or 0.0),
                }
            )
        active_vid = raw.get("active_view_id")
        if not isinstance(active_vid, str) or active_vid not in seen_ids:
            active_vid = None
        return {
            "preset": preset,
            "visible_keys": visible_keys,
            "active_view_id": active_vid,
            "saved_views": saved_views[:40],
        }

    def _load_views_locked(self) -> None:
        if self.views_path is None or not self.views_path.is_file():
            self._views_cache = self._default_views_doc()
            return
        try:
            doc = json.loads(self.views_path.read_text(encoding="utf-8"))
            by_line = doc.get("by_line") if isinstance(doc, dict) else {}
            if not isinstance(by_line, dict):
                by_line = {}
            self._views_cache = {
                "schema": "rsi-launcher-views-v1",
                "updated_at": float(doc.get("updated_at") or 0.0) if isinstance(doc, dict) else 0.0,
                "by_line": {
                    "kaggle": self._normalize_line_view(by_line.get("kaggle")),
                    "darvin": self._normalize_line_view(by_line.get("darvin")),
                },
            }
        except (OSError, ValueError):
            self._views_cache = self._default_views_doc()

    def _save_views_locked(self) -> None:
        self._views_cache["updated_at"] = round(self._clock(), 3)
        if self.views_path is None:
            return
        _atomic_write_json(self.views_path, self._views_cache, mode=0o600)

    def get_views(self) -> Dict[str, Any]:
        with self._lock, _flock_path(self.views_path):
            self._load_views_locked()
            return json.loads(json.dumps(self._views_cache))

    def save_view(self, payload: Dict[str, Any]) -> Tuple[Optional[Dict[str, Any]], Optional[str], int]:
        if not isinstance(payload, dict):
            return None, "invalid_payload", 400
        line = str(payload.get("line") or "").strip().lower()
        if line not in ("kaggle", "darvin"):
            return None, "invalid_line", 400

        with self._lock, _flock_path(self.views_path):
            self._load_views_locked()
            lv = self._views_cache["by_line"][line]
            now = round(self._clock(), 3)

            # Mode A: save or update a named view (`name` + `keys`, explicitly allowing empty `keys: []`)
            if "name" in payload and payload.get("name") is not None:
                raw_name = payload.get("name")
                if not isinstance(raw_name, str):
                    return None, "invalid_view_name", 400
                name = raw_name.strip()[:32]
                if not name:
                    return None, "empty_view_name", 400
                raw_keys = payload.get("keys")
                if not isinstance(raw_keys, list) or not all(isinstance(k, str) for k in raw_keys):
                    return None, "invalid_view_keys", 400
                raw_activate = payload.get("activate", True)
                if not isinstance(raw_activate, bool):
                    return None, "invalid_boolean:activate", 400
                clean_keys: List[str] = []
                seen_k: set[str] = set()
                for k in raw_keys:
                    ks = k.strip()
                    if ks not in _PARAM_BY_KEY:
                        return None, f"unknown_param:{ks}", 400
                    if ks not in seen_k:
                        seen_k.add(ks)
                        clean_keys.append(ks)
                raw_req_id = payload.get("id")
                if raw_req_id is not None and not isinstance(raw_req_id, str):
                    return None, "invalid_view_id", 400
                req_id = (raw_req_id or "").strip()[:48]
                by_id = next((sv for sv in lv["saved_views"] if req_id and sv["id"] == req_id), None)
                by_name = next((sv for sv in lv["saved_views"] if sv["name"] == name), None)
                if by_id is not None and by_name is not None and by_id["id"] != by_name["id"]:
                    return None, "duplicate_view_id_or_name", 409
                existing = by_id or by_name
                if existing is not None:
                    existing["name"] = name
                    existing["keys"] = clean_keys
                    existing["updated_at"] = now
                    view_id = existing["id"]
                else:
                    view_id = req_id or f"view-{uuid.uuid4().hex[:10]}"
                    lv["saved_views"].append(
                        {"id": view_id, "name": name, "keys": clean_keys, "updated_at": now}
                    )
                if raw_activate is not False:
                    lv["preset"] = "saved"
                    lv["active_view_id"] = view_id
                    lv["visible_keys"] = list(clean_keys)
            else:
                # Mode B: update active view selection/preset/visible_keys
                if "preset" in payload:
                    preset = str(payload.get("preset") or "").strip().lower()
                    if preset not in {"essential", "standard", "all", "custom", "saved"}:
                        return None, "invalid_preset", 400
                    lv["preset"] = preset
                if "visible_keys" in payload:
                    vk = payload.get("visible_keys")
                    if vk is None:
                        lv["visible_keys"] = None
                    elif isinstance(vk, list) and all(isinstance(k, str) for k in vk):
                        clean_vk: List[str] = []
                        seen_vk: set[str] = set()
                        for k in vk:
                            ks = k.strip()
                            if ks not in _PARAM_BY_KEY:
                                return None, f"unknown_param:{ks}", 400
                            if ks not in seen_vk:
                                seen_vk.add(ks)
                                clean_vk.append(ks)
                        lv["visible_keys"] = clean_vk
                    else:
                        return None, "invalid_visible_keys", 400
                if "active_view_id" in payload:
                    avid = payload.get("active_view_id")
                    if avid is None or avid == "":
                        lv["active_view_id"] = None
                    else:
                        avid_s = str(avid).strip()
                        if not any(sv["id"] == avid_s for sv in lv["saved_views"]):
                            return None, "unknown_view_id", 404
                        lv["active_view_id"] = avid_s

            self._views_cache["by_line"][line] = self._normalize_line_view(lv)
            self._save_views_locked()
            snap = json.loads(json.dumps(self._views_cache))
        return {"ok": True, **snap}, None, 200

    def delete_view(self, payload: Dict[str, Any]) -> Tuple[Optional[Dict[str, Any]], Optional[str], int]:
        if not isinstance(payload, dict):
            return None, "invalid_payload", 400
        line = str(payload.get("line") or "").strip().lower()
        if line not in ("kaggle", "darvin"):
            return None, "invalid_line", 400
        vid = str(payload.get("id") or "").strip()
        name = str(payload.get("name") or "").strip()
        if not vid and not name:
            return None, "missing_view_identifier", 400

        with self._lock, _flock_path(self.views_path):
            self._load_views_locked()
            lv = self._views_cache["by_line"][line]
            before = len(lv["saved_views"])
            removed_ids: set[str] = set()
            kept: List[Dict[str, Any]] = []
            for sv in lv["saved_views"]:
                if (vid and sv["id"] == vid) or (name and sv["name"] == name):
                    removed_ids.add(sv["id"])
                else:
                    kept.append(sv)
            if len(kept) == before:
                return None, "view_not_found", 404
            lv["saved_views"] = kept
            if lv.get("active_view_id") in removed_ids:
                lv["active_view_id"] = None
                lv["preset"] = "essential"
                lv["visible_keys"] = None
            self._save_views_locked()
            snap = json.loads(json.dumps(self._views_cache))
        return {"ok": True, **snap}, None, 200

    def _sanitize_template_bag(self, bag: Any, *, allow_zero_gpus: bool = False) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
        if bag is None:
            return {}, None
        if not isinstance(bag, dict):
            return None, "invalid_template_values"
        is_cpu_borrow = allow_zero_gpus or str(bag.get("gpu_borrow_mode") or "").strip() == "cpu_dynamic_borrow"
        clean: Dict[str, Any] = {}
        for k, v in bag.items():
            if not isinstance(k, str) or k not in _PARAM_BY_KEY:
                return None, f"unknown_param:{k}"
            # Never persist main-account explicit ack inside reusable templates!
            if k == "allow_main_account_explicit_ack":
                clean[k] = False
                continue
            if k == "gpus" and is_cpu_borrow and v in (0, "0"):
                clean[k] = 0
                continue
            try:
                clean[k] = self._coerce_param(_PARAM_BY_KEY[k], v)
            except ValueError as exc:
                return None, str(exc)
        return clean, None

    def _load_templates_locked(self) -> None:
        if self.templates_path is None or not self.templates_path.is_file():
            self._templates_cache = []
            return
        try:
            doc = json.loads(self.templates_path.read_text(encoding="utf-8"))
            raw = doc.get("templates") if isinstance(doc, dict) else None
            if isinstance(raw, list):
                self._templates_cache = [t for t in raw if isinstance(t, dict) and t.get("name")]
            else:
                self._templates_cache = []
        except (OSError, ValueError):
            self._templates_cache = []

    def _save_templates_locked(self) -> None:
        if self.templates_path is None:
            return
        _atomic_write_json(
            self.templates_path,
            {
                "schema": "rsi-launcher-templates-v1",
                "updated_at": round(self._clock(), 3),
                "templates": self._templates_cache[:100],
            },
            mode=0o600,
        )

    def get_templates(self) -> Dict[str, Any]:
        with self._lock, _flock_path(self.templates_path):
            self._load_templates_locked()
            return {
                "schema": "rsi-launcher-templates-v1",
                "templates": json.loads(json.dumps(self._templates_cache)),
            }

    def save_template(self, payload: Dict[str, Any]) -> Tuple[Optional[Dict[str, Any]], Optional[str], int]:
        if not isinstance(payload, dict):
            return None, "invalid_payload", 400
        raw_name = payload.get("name")
        if not isinstance(raw_name, str):
            return None, "invalid_template_name", 400
        name = raw_name.strip()[:64]
        if not name:
            return None, "empty_template_name", 400
        raw_line = payload.get("line")
        if not isinstance(raw_line, str):
            return None, "invalid_line", 400
        line = raw_line.strip().lower()
        if line not in ("kaggle", "darvin"):
            return None, "invalid_line", 400
        raw_target_id = payload.get("target_id")
        if not isinstance(raw_target_id, str) or not raw_target_id.strip():
            return None, "missing_target_id", 400
        target_id = raw_target_id.strip()
        reg = self._build_internal_registry()
        target_obj = reg["targets"].get(target_id)
        if target_obj is None or target_obj.get("line") != line:
            return None, "unknown_target_id", 400
        target_supported = set(target_obj.get("supported_params") or ())
        raw_mode = payload.get("mode")
        if raw_mode is None or (isinstance(raw_mode, str) and raw_mode.strip() == ""):
            mode = "manual" if (isinstance(payload.get("values"), dict) and payload.get("values")) else "default"
        elif isinstance(raw_mode, str):
            mode = raw_mode.strip().lower()
        else:
            return None, "invalid_mode", 400
        if mode not in ("default", "manual"):
            return None, "invalid_mode", 400
        raw_desc = payload.get("description", "")
        if raw_desc is not None and not isinstance(raw_desc, str):
            return None, "invalid_description", 400
        description = (raw_desc or "").strip()[:240]

        raw_v = payload.get("values") if isinstance(payload.get("values"), dict) else {}
        raw_o = payload.get("overrides") if isinstance(payload.get("overrides"), dict) else {}
        if line == "darvin" and any("quota_limit" in bag and not astra63.valid_quota(bag["quota_limit"])
                                    for bag in (raw_v, raw_o)):
            return None, "invalid_integer:quota_limit", 400
        tpl_cpu_borrow = str(raw_o.get("gpu_borrow_mode") or raw_v.get("gpu_borrow_mode") or "").strip() == "cpu_dynamic_borrow"
        values, err_v = self._sanitize_template_bag(payload.get("values"), allow_zero_gpus=tpl_cpu_borrow)
        if err_v or values is None:
            return None, err_v or "invalid_template_values", 400
        overrides, err_o = self._sanitize_template_bag(payload.get("overrides"), allow_zero_gpus=tpl_cpu_borrow)
        if err_o or overrides is None:
            return None, err_o or "invalid_template_overrides", 400

        # Ensure allow_main_account_explicit_ack is NEVER saved as True in templates
        values.pop("allow_main_account_explicit_ack", None)
        overrides.pop("allow_main_account_explicit_ack", None)
        for bag in (values, overrides):
            for k in bag.keys():
                if k not in target_supported:
                    return None, f"unsupported_param:{k}", 400
        merged_cfg = {**values, **overrides}
        if merged_cfg.get("start_mode") == "greenfield" and (target_obj.get("capabilities") or {}).get("supports_greenfield") is False:
            return None, "greenfield_not_supported_for_wrapper_target", 400
        if (
            merged_cfg.get("l2_egress_enabled")
            and not bool(merged_cfg.get("l2_allow_public", False))
            and not str(merged_cfg.get("l2_allowed_domains") or "").strip()
        ):
            return None, "l2_egress_requires_allowed_domains", 400

        merged_accts = overrides.get("submission_accounts") if "submission_accounts" in overrides else values.get("submission_accounts") or []
        includes_main = any(str(a).strip().lower() == _KAGGLE_MAIN_ACCOUNT for a in (merged_accts or ()))

        now = round(self._clock(), 3)
        raw_req_id = payload.get("id")
        if raw_req_id is not None and not isinstance(raw_req_id, str):
            return None, "invalid_template_id", 400
        req_id = (raw_req_id or "").strip()[:48]
        with self._lock, _flock_path(self.templates_path):
            self._load_templates_locked()
            by_id = next((t for t in self._templates_cache if req_id and t.get("id") == req_id), None)
            by_name = next((t for t in self._templates_cache if t.get("name") == name), None)
            if by_id is not None and by_name is not None and by_id.get("id") != by_name.get("id"):
                return None, "duplicate_template_id_or_name", 409
            existing = by_id or by_name
            tpl_doc = {
                "id": existing["id"] if existing is not None else (req_id or f"tpl-{uuid.uuid4().hex[:10]}"),
                "name": name,
                "description": description,
                "line": line,
                "target_id": target_id,
                "mode": mode,
                "values": _redact_secrets(values),
                "overrides": _redact_secrets(overrides),
                "includes_main_account": includes_main,
                "created_at": existing.get("created_at", now) if existing is not None else now,
                "updated_at": now,
            }
            if existing is not None:
                idx = self._templates_cache.index(existing)
                self._templates_cache[idx] = tpl_doc
            else:
                self._templates_cache.insert(0, tpl_doc)
            self._save_templates_locked()
            snap = json.loads(json.dumps(self._templates_cache))
        return {"ok": True, "template": tpl_doc, "templates": snap}, None, 200

    def delete_template(self, payload: Dict[str, Any]) -> Tuple[Optional[Dict[str, Any]], Optional[str], int]:
        if not isinstance(payload, dict):
            return None, "invalid_payload", 400
        tid = str(payload.get("id") or "").strip()
        name = str(payload.get("name") or "").strip()
        if not tid and not name:
            return None, "missing_template_identifier", 400
        with self._lock, _flock_path(self.templates_path):
            self._load_templates_locked()
            before = len(self._templates_cache)
            self._templates_cache = [
                t for t in self._templates_cache
                if not ((tid and t.get("id") == tid) or (name and t.get("name") == name))
            ]
            if len(self._templates_cache) == before:
                return None, "template_not_found", 404
            self._save_templates_locked()
            snap = json.loads(json.dumps(self._templates_cache))
        return {"ok": True, "templates": snap}, None, 200

    def _alerts_read_state_path(self) -> Optional[Path]:
        if self.alerts_path is None:
            return None
        return self.alerts_path.with_suffix(".read.json")

    def _load_alerts_locked(self) -> List[Dict[str, Any]]:
        if self.alerts_path is None or not self.alerts_path.is_file():
            return []
        read_ids: set[str] = set()
        rpath = self._alerts_read_state_path()
        if rpath is not None and rpath.is_file():
            try:
                rdoc = json.loads(rpath.read_text(encoding="utf-8"))
                if isinstance(rdoc, dict):
                    if isinstance(rdoc.get("read_map"), dict):
                        read_ids.update(str(k) for k in rdoc["read_map"].keys() if isinstance(k, str))
                    if isinstance(rdoc.get("read_ids"), list):
                        read_ids.update(str(x) for x in rdoc["read_ids"] if isinstance(x, str))
            except (OSError, ValueError):
                read_ids = set()
        events: List[Dict[str, Any]] = []
        try:
            for line in self.alerts_path.read_text(encoding="utf-8", errors="replace").splitlines():
                s = line.strip()
                if not s:
                    continue
                try:
                    ev = json.loads(s)
                except ValueError:
                    continue
                if not isinstance(ev, dict):
                    continue
                eid = str(ev.get("event_id") or "")
                if eid:
                    ev["read"] = bool(ev.get("read")) or (eid in read_ids)
                events.append(ev)
        except OSError:
            return []
        events.sort(key=lambda x: float(x.get("created_at") or 0.0), reverse=True)
        return events[:100]

    def get_alerts(self) -> Dict[str, Any]:
        with self._lock, _flock_path(self.alerts_path):
            alerts = self._load_alerts_locked()
        unread = sum(1 for a in alerts if not a.get("read"))
        return {
            "generated_at": round(self._clock(), 3),
            "unread_count": unread,
            "alerts": alerts,
        }

    def mark_alerts_read(self, payload: Dict[str, Any]) -> Tuple[Optional[Dict[str, Any]], Optional[str], int]:
        if not isinstance(payload, dict):
            return None, "invalid_payload", 400
        mark_all = payload.get("all") is True
        raw_ids = payload.get("event_ids")
        if not mark_all and (not isinstance(raw_ids, list) or not all(isinstance(x, str) and x.strip() for x in raw_ids)):
            return None, "missing_event_ids", 400

        with self._lock, _flock_path(self.alerts_path):
            alerts = self._load_alerts_locked()
            rpath = self._alerts_read_state_path()
            read_map: Dict[str, float] = {}
            if rpath is not None and rpath.is_file():
                try:
                    rdoc = json.loads(rpath.read_text(encoding="utf-8"))
                    if isinstance(rdoc, dict):
                        if isinstance(rdoc.get("read_map"), dict):
                            for k, v in rdoc["read_map"].items():
                                if isinstance(k, str):
                                    read_map[k] = float(v) if isinstance(v, (int, float)) else 0.0
                        if isinstance(rdoc.get("read_ids"), list):
                            for idx_r, x in enumerate(rdoc["read_ids"]):
                                if isinstance(x, str) and x not in read_map:
                                    read_map[x] = float(idx_r)
                except (OSError, ValueError):
                    read_map = {}
            now_ts = round(self._clock(), 3)
            seq_offset = 0.0
            if mark_all:
                for a in alerts:
                    if a.get("event_id"):
                        seq_offset += 1e-4
                        read_map[str(a["event_id"])] = now_ts + seq_offset
            else:
                for eid in (raw_ids or ()):
                    seq_offset += 1e-4
                    read_map[eid.strip()] = now_ts + seq_offset
            # Retain ALL read IDs belonging to currently visible alerts + newest 500 by monotonic read timestamp
            visible_ids = {str(a["event_id"]) for a in alerts if a.get("event_id")}
            ordered_items = sorted(read_map.items(), key=lambda kv: kv[1], reverse=True)
            kept_map: Dict[str, float] = {}
            for k, ts in ordered_items:
                if k in visible_ids or len(kept_map) < 500:
                    kept_map[k] = ts
            ordered_ids = [k for k, _ in sorted(kept_map.items(), key=lambda kv: kv[1])]
            if rpath is not None:
                _atomic_write_json(
                    rpath,
                    {"updated_at": now_ts, "read_map": kept_map, "read_ids": ordered_ids},
                    mode=0o600,
                )
            for a in alerts:
                if a.get("event_id") and str(a["event_id"]) in kept_map:
                    a["read"] = True
        unread = sum(1 for a in alerts if not a.get("read"))
        return {"ok": True, "unread_count": unread, "alerts": alerts}, None, 200

