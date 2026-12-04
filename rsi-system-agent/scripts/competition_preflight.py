"""Bind competition run sources and validate the launcher configuration."""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shlex
import shutil
import stat
import subprocess
import sys
import time
from typing import Mapping

DEFAULT_HOST_SOURCE = Path("/mnt/disk1/zengzhitao/rsi-lab/rsi-research-host")


DEFAULT_PRIZE_CORPUS_DIR = Path("/mnt/disk2/zengzhitao/data/kaggle-prize-corpus-202611")


DEFAULT_GLOBAL_GPU_SCHED_STATE = Path("/mnt/disk3/zengzhitao/rsi-global-gpu-sched.json")

DEFAULT_LOCAL_ROOT = "/mnt/zt/local"
DEFAULT_DISK4_ROOT = "/mnt/zt/disk4"
DEFAULT_SECRETS_DIR = Path.home() / ".config/rsi-secrets"
KNOWN_SECRET_FILES: dict[str, Path] = {
    "rsi-lab-kaggle-provider.env": Path("/mnt/disk1/zengzhitao/rsi-lab/dsh-home/kaggle-provider.env"),
    "rsi-lab-provider.env": Path("/mnt/disk1/zengzhitao/rsi-lab/dsh-home/provider.env"),
    "rsi-lab-dot.env": Path("/mnt/disk1/zengzhitao/rsi-lab/dsh-home/.env"),
    "rsi-research-provider.env": Path("/mnt/disk1/zengzhitao/rsi-research/config/research-provider.env"),
}


KNOWN_GPU_HOSTS: dict[str, dict] = {
    "gpu16": {"host": "", "shared_workspace": False, "python_bin": ""},
    "gpu52": {"host": "zengzhitao@172.28.4.52", "shared_workspace": True, "python_bin": "/opt/rsi"},
    "gpu03": {"host": "zengzhitao@172.28.4.3", "shared_workspace": True, "python_bin": "/opt/rsi"},
    "gpu81": {"host": "zengzhitao@172.28.4.81", "shared_workspace": True, "python_bin": "/opt/rsi"},
}


DEFAULT_GPU_RUNTIME_TEMPLATE = Path("/mnt/disk3/zengzhitao/rsi-competition-20261126/wave4b-20261127/squares-r4b-rsi/gpu-runtime")

PERSISTENT_LEGACY_GPU52_PYTHON = "/mnt/disk3/zengzhitao/rsi-competition-20261126/shared-runtime/enveda-gpu52-python"
OBSOLETE_LEGACY_GPU52_MOUNTS = frozenset({
    "/mnt/disk0/zzt/rsi-lab/math-d-20261114/gpu-runtime/python",
    "/mnt/disk0/zzt/fasth3-omni-ab-20261021/env",
    "/mnt/disk3/zengzhitao/rsi-v3-sprint-20261123/enveda_r3/common/gpu-runtime/enveda-gpu52-python",
})


def _norm_abs(p: object) -> str:
    if isinstance(p, str) and p.startswith("/") and "\x00" not in p:
        return os.path.normpath("/" + p.lstrip("/"))
    raise RuntimeError(f"Invalid mount path: {p!r}")


def resolve_local_root(env: Mapping[str, str] | None = None) -> Path:
    src = os.environ if env is None else env
    raw = str(src.get("RSI_LOCAL_ROOT") or DEFAULT_LOCAL_ROOT).strip() or DEFAULT_LOCAL_ROOT
    return Path(_norm_abs(raw))


def build_local_runtime_mounts(local_root: str | Path | None = None) -> list:
    lr = _norm_abs(str(local_root or resolve_local_root()))
    rt = f"{lr}/runtimes"
    wrapper = f"{rt}/bin/ml-py311-python"
    return [
        rt,
        {"source": wrapper, "target": "/opt/rsi/python"},
        {"source": wrapper, "target": "/opt/rsi/python3"},
    ]


DEFAULT_LOCAL_RUNTIME_MOUNTS = build_local_runtime_mounts(DEFAULT_LOCAL_ROOT)

# Clean 14-day compatible legacy fallback mounts (obsolete math-d / fasth3 / deleted v3-sprint paths removed from default).
LEGACY_GPU52_BASE_MOUNTS = [
    "/mnt/disk0/zzt/rsi-lab/enveda-py311-local",
    "/mnt/disk0/zzt/rsi-lab/ntl-py311-deps",
    "/mnt/disk0/data/guohongjie/miniconda3",
    "/mnt/disk0/data/guohongjie/miniconda3/lib/python3.11/site-packages/nvidia/cu13/lib",
    {"source": PERSISTENT_LEGACY_GPU52_PYTHON, "target": "/opt/rsi/python"},
    {"source": PERSISTENT_LEGACY_GPU52_PYTHON, "target": "/opt/rsi/python3"},
    {"source": "/mnt/disk0/data/guohongjie/miniconda3/bin/ninja", "target": "/opt/rsi/ninja"},
]

DEFAULT_GPU52_BASE_MOUNTS = list(DEFAULT_LOCAL_RUNTIME_MOUNTS)

_GPU03_DEPS = (
    *(f"/mnt/disk2/zengzhitao/data/unified-rsi-ml-mvp-20261015/model-backend-ab-20261106/runtime/{s}" for s in ("python", "site-packages", "deps", "extra-deps")),
    "/mnt/disk3/zengzhitao/rsi-competition-20261126/gpu03-wave-20261128/shared-runtime/enveda-extra-site",
)
LEGACY_GPU03_BASE_MOUNTS = [
    *_GPU03_DEPS,
    "/mnt/disk3/zengzhitao/rsi-shared-hf-cache",
    *({"source": "/mnt/disk3/zengzhitao/rsi-competition-20261126/gpu03-wave-20261128/shared-runtime/enveda-gpu03-python", "target": t} for t in ("/opt/rsi/python", "/opt/rsi/python3")),
]
DEFAULT_GPU03_BASE_MOUNTS = list(DEFAULT_LOCAL_RUNTIME_MOUNTS)

_OCTAL_RE = re.compile(r"\\([0-7]{3})")
_NFS_FSTYPES = frozenset({"nfs", "nfs4"})


def unescape_mountinfo(raw: str) -> str:
    return _OCTAL_RE.sub(lambda m: chr(int(m.group(1), 8)), raw)


def parse_mountinfo(text: str) -> list[dict]:
    entries: list[dict] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        left, sep, right = line.partition(" - ")
        if not sep:
            continue
        lp = left.split(" ")
        rp = right.split(" ")
        if len(lp) < 6 or len(rp) < 2:
            continue
        entries.append({
            "mount_point": _norm_abs(unescape_mountinfo(lp[4])),
            "mount_options": tuple(o for o in lp[5].split(",") if o),
            "fs_type": unescape_mountinfo(rp[0]),
            "mount_source": unescape_mountinfo(rp[1]),
            "root": unescape_mountinfo(lp[3]),
        })
    return entries


def find_mount_entry(path: str | Path, entries: list[dict]) -> dict | None:
    norm = _norm_abs(str(path))
    best = None
    best_len = -1
    for e in entries:
        mp = e["mount_point"]
        if mp == "/" or norm == mp or norm.startswith(mp + "/"):
            ml = 0 if mp == "/" else len(mp)
            if ml >= best_len:
                best = e
                best_len = ml
    return best


def validate_mount_anchor(
    path: str | Path,
    *,
    expect_kind: str,
    mountinfo_path: str | Path = "/proc/self/mountinfo",
    entries: list[dict] | None = None,
    check_access: bool = True,
    expected_mountpoint: str | Path | None = None,
) -> dict:
    """Fail-closed /proc/self/mountinfo + accessibility validation for storage anchors."""
    norm = _norm_abs(str(path))
    parsed = entries if entries is not None else parse_mountinfo(Path(mountinfo_path).read_text(encoding="utf-8", errors="replace"))
    if not parsed:
        raise RuntimeError(f"Mountinfo empty or unreadable: {mountinfo_path}")
    entry = find_mount_entry(norm, parsed)
    if entry is None:
        raise RuntimeError(f"No mountinfo entry covering {norm}")
    if entry["fs_type"] == "autofs":
        raise RuntimeError(f"Anchor {norm} resolved to autofs placeholder at {entry['mount_point']} (fail-closed)")
    if entry["mount_point"] == "/":
        raise RuntimeError(f"Anchor {norm} is NOT mounted (resolved to '/' fstype={entry['fs_type']}; possible nofail empty dir)")
    if expect_kind == "remote_nfs":
        if entry["fs_type"] not in _NFS_FSTYPES:
            raise RuntimeError(f"Remote NFS anchor {norm} has fstype={entry['fs_type']!r} at {entry['mount_point']} (expected nfs/nfs4)")
    elif expect_kind == "remote_local":
        if entry["fs_type"] in _NFS_FSTYPES:
            raise RuntimeError(f"Remote local anchor {norm} resolved to NFS ({entry['fs_type']} at {entry['mount_point']})")
        if expected_mountpoint is not None and entry["mount_point"] != _norm_abs(str(expected_mountpoint)):
            raise RuntimeError(f"Remote local anchor {norm} resolved to {entry['mount_point']} instead of {expected_mountpoint}")
    elif expect_kind == "gpu16_bind":
        exp_mp = _norm_abs(str(expected_mountpoint or norm))
        if entry["fs_type"] != "ext4" or entry["mount_point"] != exp_mp:
            raise RuntimeError(f"GPU16 bind anchor {norm} invalid: fstype={entry['fs_type']!r}, mp={entry['mount_point']} (expected ext4 at {exp_mp})")
    elif expect_kind == "local_disk":
        if entry["fs_type"] in _NFS_FSTYPES:
            raise RuntimeError(f"Local disk anchor {norm} resolved to NFS ({entry['fs_type']})")
    else:
        raise ValueError(f"Unknown anchor kind: {expect_kind!r}")
    if check_access:
        try:
            st = os.stat(norm)
        except OSError as exc:
            raise RuntimeError(f"Anchor path inaccessible ({norm}): {exc}") from exc
        need = (os.R_OK | os.X_OK) if stat.S_ISDIR(st.st_mode) else os.R_OK
        if not os.access(norm, need):
            raise RuntimeError(f"Anchor path permission denied: {norm}")
    return entry


def resolve_secret_file(
    secret_name: str,
    *,
    env_var: str | None = None,
    legacy_path: str | Path | None = None,
    env: Mapping[str, str] | None = None,
) -> Path | None:
    """Resolve credential file path: explicit env_var > ${RSI_SECRETS_DIR:-~/.config/rsi-secrets}/<name> > legacy fallback."""
    src = os.environ if env is None else env
    if env_var:
        explicit = str(src.get(env_var) or "").strip()
        if explicit:
            p = Path(explicit).expanduser()
            if p.is_file():
                return p
    secrets_dir = Path(str(src.get("RSI_SECRETS_DIR") or str(DEFAULT_SECRETS_DIR)).strip() or str(DEFAULT_SECRETS_DIR)).expanduser()
    primary = secrets_dir / secret_name
    if primary.is_file():
        return primary
    legacy = Path(legacy_path) if legacy_path is not None else KNOWN_SECRET_FILES.get(secret_name)
    if legacy is not None and legacy.is_file():
        return legacy
    return None


def _parse_env_file_keys(path: Path, keys: tuple[str, ...]) -> dict[str, str]:
    found: dict[str, str] = {}
    if not path.is_file():
        return found
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        for k in keys:
            if k in found:
                continue
            m = re.match(rf"^\s*(?:export\s+)?{re.escape(k)}\s*=\s*(.+)$", line)
            if m:
                try:
                    parts = shlex.split(m.group(1), comments=True)
                    if parts:
                        found[k] = parts[0].strip()
                except ValueError:
                    found[k] = m.group(1).strip().strip("'\"")
    return found


def load_secret_env(
    secret_name: str,
    *,
    keys: tuple[str, ...],
    env_var: str | None = None,
    legacy_path: str | Path | None = None,
    env: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Load secret values with priority: explicit env > RSI_SECRETS_DIR/<name> > legacy path. Never prints values."""
    src = os.environ if env is None else env
    values: dict[str, str] = {}
    missing: list[str] = []
    for k in keys:
        cur = str(src.get(k) or "").strip()
        if cur:
            values[k] = cur
        else:
            missing.append(k)
    if missing:
        secret_file = resolve_secret_file(secret_name, env_var=env_var, legacy_path=legacy_path, env=src)
        if secret_file is not None:
            parsed = _parse_env_file_keys(secret_file, tuple(missing))
            for k in missing:
                if parsed.get(k):
                    values[k] = parsed[k]
    return values


def render_secret_loader_bash(
    secret_name: str = "rsi-lab-kaggle-provider.env",
    *,
    env_var: str = "RSI_KAGGLE_PROVIDER_ENV",
    legacy_path: str | Path | None = None,
) -> list[str]:
    """Render bash snippet loading secrets without overwriting explicit env vars or echoing values."""
    legacy = str(legacy_path or KNOWN_SECRET_FILES.get(secret_name) or "")
    return [
        "_rsi_load_env_defaults() {",
        '  local _f="$1" _line _k _v',
        '  [ -f "$_f" ] || return 0',
        '  while IFS= read -r _line || [ -n "$_line" ]; do',
        '    _line="${_line#export }"',
        '    case "$_line" in ""|\\#*) continue ;; *=*) ;; *) continue ;; esac',
        '    _k="${_line%%=*}"; _k="${_k#"${_k%%[![:space:]]*}"}"; _k="${_k%"${_k##*[![:space:]]}"}"',
        '    case "$_k" in *[!A-Za-z0-9_]*|[0-9]*|"") continue ;; esac',
        '    [ -n "${!_k:-}" ] && continue',
        '    _v="${_line#*=}"',
        '    _v="${_v#\\"}"; _v="${_v%\\"}"',
        "    _v=\"${_v#\\'}\"; _v=\"${_v%\\'}\"",
        '    export "${_k}=${_v}"',
        '  done < "$_f"',
        "}",
        '_RSI_SECRETS_DIR="${RSI_SECRETS_DIR:-$HOME/.config/rsi-secrets}"',
        f'for _rsi_cand in "${{{env_var}:-}}" "$_RSI_SECRETS_DIR/{secret_name}" {shlex.quote(legacy)}; do',
        '  if [ -n "$_rsi_cand" ] && [ -f "$_rsi_cand" ]; then _rsi_load_env_defaults "$_rsi_cand"; break; fi',
        "done",
    ]


_canon_host = lambda lbl, host="": {"172.28.4.3": "gpu03", "gpu03": "gpu03", "172.28.4.52": "gpu52", "gpu52": "gpu52", "172.28.4.81": "gpu81", "gpu81": "gpu81"}.get(str(host or "").strip().rsplit("@", 1)[-1].lower()) or str(lbl or "").strip().lower()
_is_gpu52_path = lambda p: (n := _norm_abs(p)) == "/mnt/disk0" or n.startswith("/mnt/disk0/") or "enveda-gpu52-python" in n.split("/")


def _resolve_host_endpoint(
    label: str,
    hcfg: dict | None,
    *,
    fallback_pool: dict | None = None,
    allow_env_gpu52: bool = True,
) -> str:
    """Resolve remote SSH endpoint prioritizing `ssh` > `host` > `ssh_target` > known defaults."""
    cfg = hcfg if isinstance(hcfg, dict) else {}
    for key in ("ssh", "host", "ssh_target"):
        val = str(cfg.get(key) or "").strip()
        if val:
            return val
    lbl = str(label or "").strip().lower()
    if lbl == "gpu16":
        return ""
    if isinstance(fallback_pool, dict):
        for key in ("ssh", "host", "ssh_target"):
            val = str(fallback_pool.get(key) or "").strip()
            if val:
                return val
    if lbl == "gpu52" and allow_env_gpu52:
        env_host = str(os.environ.get("RSI_GPU_REMOTE_HOST") or "").strip()
        if env_host:
            return env_host
    return str(KNOWN_GPU_HOSTS.get(lbl, {}).get("host") or "").strip()


def _is_host_specific_mount_entry(item: object) -> bool:
    src = str(item.get("source") or "") if isinstance(item, dict) else str(item or "")
    tgt = str(item.get("target") or src) if isinstance(item, dict) else src
    for p in (src, tgt):
        if not p or not p.startswith("/"):
            continue
        if _is_gpu52_path(p) or "enveda-gpu03-python" in _norm_abs(p).split("/"):
            return True
    return False


def _is_safe_shared_multi_host_base(
    base_str: str,
    *,
    runtime_preset: str = "auto",
) -> bool:
    """Allow shared multi-host base ONLY on shared /mnt/disk3/zengzhitao with unified non-host-specific runtime."""
    if runtime_preset == "legacy":
        return False
    norm = _norm_abs(base_str)
    if not (norm == "/mnt/disk3/zengzhitao" or norm.startswith("/mnt/disk3/zengzhitao/")):
        return False
    base_p = Path(norm)
    mounts_p = base_p / "mounts.json"
    if mounts_p.is_file():
        try:
            raw = json.loads(mounts_p.read_text(encoding="utf-8"))
        except Exception:
            return False
        if not isinstance(raw, list) or any(_is_host_specific_mount_entry(m) for m in raw):
            return False
    py_link = base_p / "python"
    if py_link.is_symlink() or py_link.exists():
        try:
            rp = os.path.realpath(str(py_link))
            if _is_gpu52_path(rp):
                return False
            if py_link.is_symlink():
                raw_link = os.readlink(py_link)
                if raw_link.startswith("/") and _is_gpu52_path(raw_link):
                    return False
        except OSError:
            return False
    return True


def _parse_probe(out: str, mk: str, expect: type, ctx: str):
    lines = [x.strip() for x in (out or "").splitlines() if x.strip()]; raw = next((ln[len(mk):] for ln in reversed(lines) if ln.startswith(mk)), lines[-1] if lines else "")
    try: val = json.loads(raw)
    except Exception as exc: raise RuntimeError(f"Invalid probe output on {ctx}: {raw!r}") from exc
    return val if isinstance(val, expect) and (expect is not dict or (isinstance(val.get("missing"), list) and isinstance(val.get("conflicts"), list))) else (_ for _ in ()).throw(RuntimeError(f"Malformed probe receipt on {ctx}: {val!r}"))


def _ensure_worktree_shim(run_root: Path, agent_source: Path) -> Path:
    shim_root = run_root / ".pythonpath-shim"
    shim_root.mkdir(parents=True, exist_ok=True)
    link = shim_root / "rsi_agent"
    target = (agent_source / "integrations" / "kaggle-auto").resolve()
    if link.is_symlink() or link.exists():
        if not (link.is_symlink() and link.resolve() == target):
            link.unlink()
            link.symlink_to(target, target_is_directory=True)
    else:
        link.symlink_to(target, target_is_directory=True)
    return shim_root


def build_dynamic_gpu_pool_policy(
    run_root: Path,
    gpu_host: str,
    exclude_indices: list[int] | None = None,
) -> Path:
    """Create a whole-host dynamic GPU_POOL_POLICY.json (indices=null; live nvidia-smi avoids busy peer cards)."""
    label = str(gpu_host or "").strip().lower()
    if not label:
        raise ValueError("gpu_host must be non-empty")
    preset = KNOWN_GPU_HOSTS.get(label, {"host": "", "shared_workspace": False, "python_bin": ""})
    hcfg: dict = {
        "enabled": True,
        "indices": None,
        "exclude_indices": sorted({int(i) for i in (exclude_indices or [])}),
    }
    if preset.get("host"):
        hcfg["ssh"] = preset["host"]
        hcfg["host"] = preset["host"]
        hcfg["base"] = str((run_root / "gpu-runtime").resolve())
    policy = {
        "schema_version": 1,
        "prefer_hosts": [label],
        "hosts": {label: hcfg},
    }
    dst = run_root / "GPU_POOL_POLICY.json"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(policy, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return dst


def sanitize_host_env_for_run(
    host_env_path: Path,
    run_root: Path,
    shim_root: Path | None = None,
    gpu_pool_policy: str = "",
    gpu_sched_state: Path | str | None = None,
) -> Path:
    """Write a run-isolated SERVICE_ENV.json using the shared global GPU_SCHED_STATE and dynamic whole-host policy."""
    raw = json.loads(Path(host_env_path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise RuntimeError(f"Host environment file must be a JSON object: {host_env_path}")
    env = dict(raw)
    run_gpu_base = str((run_root / "gpu-runtime").resolve())
    run_evidence = str((run_root / "gpu-evidence").resolve())
    sched_path = str(Path(gpu_sched_state or DEFAULT_GLOBAL_GPU_SCHED_STATE).resolve())
    if "RSI_REMOTE_BASE" in env:
        env["RSI_REMOTE_BASE"] = run_gpu_base
    if "RSI_REMOTE_LOCAL_BASE" in env:
        env["RSI_REMOTE_LOCAL_BASE"] = run_gpu_base
    if "RSI_GPU_EVIDENCE_ROOT" in env:
        env["RSI_GPU_EVIDENCE_ROOT"] = run_evidence
    # Always unify GPU_SCHED_STATE across runs so dynamic whole-host scheduling never double-books cold cards.
    if gpu_pool_policy or any(k in env for k in ("GPU_SCHED_STATE", "RSI_GPU_POOL_POLICY", "RSI_GPU_REMOTE_POOLS", "RSI_GPU_SCAN_HOSTS")):
        env["GPU_SCHED_STATE"] = sched_path

    pol_hosts: dict = {}
    if gpu_pool_policy:
        pol_p = Path(gpu_pool_policy).resolve()
        env["RSI_GPU_POOL_POLICY"] = str(pol_p)
        if pol_p.is_file():
            pol_doc = json.loads(pol_p.read_text(encoding="utf-8"))
            if isinstance(pol_doc, dict) and isinstance(pol_doc.get("hosts"), dict):
                pol_hosts = {
                    lbl: cfg for lbl, cfg in pol_doc["hosts"].items()
                    if isinstance(cfg, dict) and cfg.get("enabled", True)
                }
                if pol_hosts:
                    env["RSI_GPU_SCAN_HOSTS"] = ",".join(pol_hosts.keys())
                    if all(cfg.get("indices") is None for cfg in pol_hosts.values()):
                        # Whole-host dynamic scheduling: drop inherited static RSI_GPU_ALLOWED_INDICES ceiling.
                        env.pop("RSI_GPU_ALLOWED_INDICES", None)

    if "RSI_GPU_REMOTE_POOLS" in env or any(
        _resolve_host_endpoint(lbl, cfg, allow_env_gpu52=False) for lbl, cfg in pol_hosts.items()
    ):
        pools_raw = env.get("RSI_GPU_REMOTE_POOLS")
        pools = json.loads(pools_raw) if isinstance(pools_raw, str) else (dict(pools_raw) if isinstance(pools_raw, dict) else {})
        if not isinstance(pools, dict):
            pools = {}
        updated = {}
        if pol_hosts:
            for label, hcfg in pol_hosts.items():
                ep_hint = _resolve_host_endpoint(label, hcfg, fallback_pool=pools.get(label) or pools.get(label.lower()), allow_env_gpu52=False)
                preset = KNOWN_GPU_HOSTS.get(_canon_host(label, ep_hint), {})
                r_host = ep_hint or str(preset.get("host") or "").strip()
                if not r_host:
                    continue
                ncfg = dict(pools.get(label) or {})
                ncfg["host"] = r_host
                ncfg["base"] = str(hcfg.get("base") or run_gpu_base)
                ncfg["local_base"] = str(hcfg.get("base") or run_gpu_base)
                ncfg["shared_workspace"] = bool(ncfg.get("shared_workspace", preset.get("shared_workspace", True)))
                pbin = str(ncfg.get("python_bin") or preset.get("python_bin") or "/opt/rsi").strip()
                if pbin.rstrip("/") == "/opt/rsi/python":
                    pbin = "/opt/rsi"
                ncfg["python_bin"] = pbin
                if hcfg.get("indices") is None:
                    ncfg.pop("indices", None)
                else:
                    ncfg["indices"] = [int(i) for i in hcfg["indices"]]
                updated[label] = ncfg
        else:
            for label, hcfg in pools.items():
                if not isinstance(hcfg, dict):
                    updated[label] = hcfg
                    continue
                ncfg = dict(hcfg)
                if ncfg.get("shared_workspace"):
                    ncfg["base"] = run_gpu_base
                    ncfg["local_base"] = run_gpu_base
                pbin = str(ncfg.get("python_bin") or "").strip()
                if pbin.rstrip("/") == "/opt/rsi/python":
                    ncfg["python_bin"] = "/opt/rsi"
                updated[label] = ncfg
        if updated:
            env["RSI_GPU_REMOTE_POOLS"] = json.dumps(updated, ensure_ascii=False)
            if len(updated) == 1:
                only_lbl, only_cfg = next(iter(updated.items()))
                env["RSI_GPU_REMOTE_LABEL"] = only_lbl
                env["RSI_GPU_REMOTE_HOST"] = only_cfg["host"]
                env["RSI_REMOTE_BASE"] = only_cfg["base"]
                env["RSI_REMOTE_LOCAL_BASE"] = only_cfg["local_base"]
                env["RSI_GPU_SHARED_WORKSPACE"] = "1" if only_cfg.get("shared_workspace") else "0"
    if isinstance(env.get("PATH"), str) and "/usr/local/cuda/bin" not in env["PATH"].split(":"):
        env["PATH"] = env["PATH"] + ":/usr/local/cuda/bin"
    if shim_root is not None and isinstance(env.get("PYTHONPATH"), str):
        parts = [p for p in env["PYTHONPATH"].split(":") if p and not p.endswith("/.pythonpath-shim")]
        env["PYTHONPATH"] = ":".join([str(shim_root.resolve()), *parts])
    dst = run_root / "SERVICE_ENV.json"
    dst.write_text(json.dumps(env, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return dst


def _build_remote_probe_py() -> str:
    """Return Python 3.6-compatible remote probe script with /proc/self/mountinfo anchor + auto local-runtime checks."""
    return (
        "import json, os, re, stat, sys\n"
        "cfg = json.loads(sys.argv[1])\n"
        "g03 = sys.argv[2] == '1'\n"
        "norm = lambda p: os.path.normpath('/' + p.lstrip('/'))\n"
        "oct_re = re.compile(r'\\\\([0-7]{3})')\n"
        "unesc = lambda s: oct_re.sub(lambda m: chr(int(m.group(1), 8)), s)\n"
        "mi_path = os.environ.get('RSI_MOUNTINFO_PATH', '/proc/self/mountinfo')\n"
        "def load_mi():\n"
        "  out = []\n"
        "  try:\n"
        "    with open(mi_path, 'r') as fh: lines = fh.read().splitlines()\n"
        "  except OSError as e:\n"
        "    sys.exit('mountinfo_unreadable: ' + str(e))\n"
        "  for ln in lines:\n"
        "    left, sep, right = ln.strip().partition(' - ')\n"
        "    if not sep: continue\n"
        "    lp, rp = left.split(' '), right.split(' ')\n"
        "    if len(lp) < 6 or len(rp) < 2: continue\n"
        "    out.append((norm(unesc(lp[4])), unesc(rp[0]), tuple(lp[5].split(','))))\n"
        "  if not out: sys.exit('mountinfo_empty')\n"
        "  return out\n"
        "mi = load_mi()\n"
        "def find_mi(p):\n"
        "  np = norm(p); best = None; bl = -1\n"
        "  for mp, fs, opts in mi:\n"
        "    if mp == '/' or np == mp or np.startswith(mp + '/'):\n"
        "      ml = 0 if mp == '/' else len(mp)\n"
        "      if ml >= bl: best = (mp, fs, opts); bl = ml\n"
        "  return best\n"
        "lr = norm(cfg.get('local_root') or '/mnt/zt/local')\n"
        "d4 = norm(cfg.get('disk4_root') or '/mnt/zt/disk4')\n"
        "def check_anchor(p):\n"
        "  np = norm(p)\n"
        "  if not np.startswith('/mnt/'): return None\n"
        "  ent = find_mi(np)\n"
        "  if ent is None: return 'no_mountinfo:' + np\n"
        "  mp, fs, _ = ent\n"
        "  if fs == 'autofs': return 'autofs_placeholder:' + np + '@' + mp\n"
        "  if mp == '/': return 'unmounted_root_fallback:' + np + '(fstype=' + fs + ')'\n"
        "  if np == '/mnt/disk3/zengzhitao' or np.startswith('/mnt/disk3/zengzhitao/') or np == d4 or np.startswith(d4 + '/'):\n"
        "    if fs not in ('nfs', 'nfs4'): return 'expected_nfs:' + np + '(fstype=' + fs + ',mp=' + mp + ')'\n"
        "  elif np == lr or np.startswith(lr + '/'):\n"
        "    if fs in ('nfs', 'nfs4') or mp != lr: return 'expected_local_mount:' + np + '(fstype=' + fs + ',mp=' + mp + ',want=' + lr + ')'\n"
        "  return None\n"
        "base_dir = cfg.get('base') or ''\n"
        "if base_dir:\n"
        "  berr = check_anchor(base_dir)\n"
        "  if berr: sys.exit('mount_anchor_invalid: ' + berr)\n"
        "ms = cfg['mounts']\n"
        "sel = cfg.get('mode', 'explicit')\n"
        "if cfg.get('auto_fallback'):\n"
        "  rt_dir = lr + '/runtimes'\n"
        "  rt_wrap = rt_dir + '/bin/ml-py311-python'\n"
        "  if os.path.exists(rt_dir):\n"
        "    lerr = check_anchor(rt_dir)\n"
        "    if lerr: sys.exit('mount_anchor_invalid: ' + lerr)\n"
        "    if os.path.lexists(rt_wrap):\n"
        "      ms = cfg['mounts']; sel = 'local'\n"
        "    else:\n"
        "      ms = cfg['legacy_mounts']; sel = 'legacy'\n"
        "  else:\n"
        "    ms = cfg['legacy_mounts']; sel = 'legacy'\n"
        "missing, denied, conflicts, bad, anchor_bad, pym = [], [], [], [], [], {}\n"
        "for m in ms:\n"
        "  src, tgt = (m['source'], norm(m['target'])) if isinstance(m, dict) else (m, norm(m))\n"
        "  rp = norm(os.path.realpath(src))\n"
        "  if g03 and (rp == '/mnt/disk0' or rp.startswith('/mnt/disk0/') or 'enveda-gpu52-python' in rp.split('/')): bad.append(src + '->' + rp); continue\n"
        "  aerr = check_anchor(src)\n"
        "  if aerr:\n"
        "    if isinstance(m, dict) and m.get('optional') and not os.path.exists(src): missing.append(src); continue\n"
        "    anchor_bad.append(aerr); continue\n"
        "  try: st = os.stat(src)\n"
        "  except PermissionError: denied.append(src); continue\n"
        "  except (FileNotFoundError, NotADirectoryError): missing.append(src); continue\n"
        "  is_d = stat.S_ISDIR(st.st_mode)\n"
        "  if not os.access(src, (os.R_OK | os.X_OK) if is_d else os.R_OK): denied.append(src); continue\n"
        "  if tgt == '/opt/rsi' and not is_d: conflicts.append(src + ' -> ' + tgt + ' (expected directory)')\n"
        "  cands = [(src, tgt)] if tgt in ('/opt/rsi/python', '/opt/rsi/python3') else ([(os.path.join(src, n), '/opt/rsi/' + n) for n in ('python', 'python3') if os.path.lexists(os.path.join(src, n))] if tgt == '/opt/rsi' and is_d else [])\n"
        "  for c, ct in cands:\n"
        "    crp = norm(os.path.realpath(c))\n"
        "    if g03 and (crp == '/mnt/disk0' or crp.startswith('/mnt/disk0/') or 'enveda-gpu52-python' in crp.split('/')): bad.append(c + '->' + crp); continue\n"
        "    try: cs = os.stat(c)\n"
        "    except PermissionError: denied.append(c)\n"
        "    except (FileNotFoundError, NotADirectoryError): missing.append(c)\n"
        "    else:\n"
        "      if stat.S_ISDIR(cs.st_mode): conflicts.append(c + ' -> ' + ct + ' (source is directory, expected executable file)')\n"
        "      elif not os.access(c, os.R_OK | os.X_OK): denied.append(c + ' (not executable for ' + ct + ')')\n"
        "      else: pym[ct] = norm(c) if ct == tgt else pym.get(ct, norm(c))\n"
        "if bad: sys.exit('Cross-host GPU52 mount forbidden: ' + str(bad))\n"
        "if anchor_bad: sys.exit('mount_anchor_invalid: ' + str(anchor_bad))\n"
        "if denied: sys.exit('permission_denied: ' + str(denied))\n"
        "pys = list(dict.fromkeys(pym.values()))\n"
        "print('__RSI_PROBE__' + json.dumps({'missing': missing, 'conflicts': conflicts, 'py_target': pys[0] if pys else None, 'py_targets': pys, 'selected_runtime': sel, 'resolved_mounts': ms}))"
    )


def _ensure_gpu_runtime_and_probe(
    run_root: Path,
    gpu_pool_policy: str,
    readonly_paths: list[str],
    gpu_runtime_template: Path,
    offline_dry_run: bool = False,
    host_source: Path | None = None,
    probe_imports: list[str] | None = None,
    runtime_preset: str | None = None,
) -> dict:
    """Ensure remote gpu-runtime has gpu52_job.py, namespace.py, clean mounts.json, and verify over SSH."""
    if not gpu_pool_policy:
        return {"ok": True, "mode": "no_gpu_pool_policy"}
    eff_preset = str(runtime_preset or os.environ.get("RSI_RUNTIME_PRESET") or "auto").strip().lower()
    if eff_preset not in ("auto", "local", "legacy"):
        raise RuntimeError(f"Invalid runtime_preset {eff_preset!r}; expected auto, local, or legacy")
    local_root = resolve_local_root()
    pol = json.loads(Path(gpu_pool_policy).read_text(encoding="utf-8"))
    hosts = pol.get("hosts") or {}
    probed: dict[str, dict] = {}

    # Detect multi-host shared base: allow only on shared /mnt/disk3/zengzhitao with unified cross-host runtime.
    rem_bases_by_host: list[tuple[str, str]] = []
    for l, c in hosts.items():
        if not isinstance(c, dict) or not c.get("enabled", True):
            continue
        ep = _resolve_host_endpoint(l, c, allow_env_gpu52=True)
        if ep:
            b_res = str(Path(str(c.get("base") or "").strip() or str(run_root / "gpu-runtime")).resolve())
            rem_bases_by_host.append((l, b_res))
    base_counts: dict[str, int] = {}
    for _, b_res in rem_bases_by_host:
        base_counts[b_res] = base_counts.get(b_res, 0) + 1
    shared_bases = {b for b, cnt in base_counts.items() if cnt > 1}
    unsafe_shared = [b for b in shared_bases if not _is_safe_shared_multi_host_base(b, runtime_preset=eff_preset)]
    if unsafe_shared:
        raise RuntimeError(f"Multiple remote GPU hosts share base: {[b for _, b in rem_bases_by_host]}")

    for label, hcfg in hosts.items():
        if not isinstance(hcfg, dict) or not hcfg.get("enabled", True):
            continue
        lbl = str(label or "").strip().lower()
        remote_host = _resolve_host_endpoint(label, hcfg, allow_env_gpu52=True)
        if not remote_host and lbl == "gpu16":
            continue
        if not remote_host:
            raise RuntimeError(f"Unknown or incomplete GPU host {label!r}: missing host endpoint")
        canon = _canon_host(lbl, remote_host)
        is_gpu03 = canon == "gpu03"
        base = Path(str(hcfg.get("base") or "").strip() or str(run_root / "gpu-runtime"))
        is_shared_multi_host = str(base.resolve()) in shared_bases
        base.mkdir(parents=True, exist_ok=True)
        for sub in ("jobs", "data", "shared-cache", "workspaces"):
            (base / sub).mkdir(parents=True, exist_ok=True)
        # Stage gpu52_job.py and namespace.py from host_source/remote-runtime (fallback: template) if missing
        host_rt = (host_source / "remote-runtime") if host_source else (DEFAULT_HOST_SOURCE / "remote-runtime")
        for fname in ("gpu52_job.py", "namespace.py"):
            dst = base / fname
            if not dst.is_file():
                src = (host_rt / fname) if (host_rt / fname).is_file() else (gpu_runtime_template / fname)
                if not src.is_file():
                    raise RuntimeError(
                        f"Missing GPU runtime helper {fname} in {base}, {host_rt}, and template {gpu_runtime_template}"
                    )
                shutil.copy2(src, dst)
        py_link = base / "python"
        shared_py312 = Path("/mnt/disk3/zengzhitao/gemma4-shared-assets/host-python312")
        if not py_link.exists() and not py_link.is_symlink():
            tpl_py = gpu_runtime_template / "python"
            if canon == "gpu52" and not is_shared_multi_host and tpl_py.is_symlink():
                py_link.symlink_to(os.readlink(tpl_py))
            elif (shared_py312 / "bin" / "python3.12").is_file():
                py_link.symlink_to(shared_py312)
            elif canon == "gpu03" or is_shared_multi_host:
                raise RuntimeError(f"Missing shared boot Python on {label} ({remote_host}): {shared_py312}")
            elif tpl_py.is_symlink():
                py_link.symlink_to(os.readlink(tpl_py))
            elif tpl_py.exists():
                py_link.symlink_to(tpl_py)

        def _mount_src(item) -> str:
            if isinstance(item, dict):
                return str(item.get("source") or "")
            return str(item or "")

        mounts_p = base / "mounts.json"
        has_existing_mounts = mounts_p.is_file()
        legacy_defaults = list(LEGACY_GPU03_BASE_MOUNTS if canon in ("gpu03", "gpu81") else LEGACY_GPU52_BASE_MOUNTS)
        local_defaults = build_local_runtime_mounts(local_root)
        if has_existing_mounts:
            raw_mounts = json.loads(mounts_p.read_text(encoding="utf-8"))
            auto_fallback = False
            probe_mode = "explicit"
        elif eff_preset == "legacy":
            raw_mounts = legacy_defaults
            auto_fallback = False
            probe_mode = "legacy"
        elif eff_preset == "local" or is_shared_multi_host:
            raw_mounts = local_defaults
            auto_fallback = False
            probe_mode = "local"
        else:
            raw_mounts = local_defaults
            auto_fallback = True
            probe_mode = "auto"

        if not isinstance(raw_mounts, list) or not raw_mounts:
            raise RuntimeError(f"Invalid mounts.json on {label} ({remote_host}): expected non-empty list")

        def _merge_and_validate(base_list: list) -> tuple[list, list]:
            ro_norms = [_norm_abs(rp) for rp in readonly_paths]
            parsed_entries, tgt_src = [], {}
            for idx, m in enumerate([*base_list, *ro_norms]):
                if isinstance(m, str):
                    s, t, opt = _norm_abs(m), _norm_abs(m), False
                elif isinstance(m, dict):
                    s, t, opt = _norm_abs(m.get("source")), _norm_abs(m.get("target")), bool(m.get("optional"))
                else:
                    raise RuntimeError(f"Invalid mount entry on {label} ({remote_host}): {m!r}")
                if tgt_src.setdefault(t, s) != s:
                    raise RuntimeError(f"Conflicting mount target {t} on {label} ({remote_host}): {tgt_src[t]} vs {s}")
                if idx < len(base_list) or not any(pt == t for _, _, pt, _ in parsed_entries):
                    parsed_entries.append((m if isinstance(m, dict) else s, s, t, opt and s not in ro_norms))
            return parsed_entries, ro_norms

        parsed, _ = _merge_and_validate(raw_mounts)
        py_tgts = {"/opt/rsi", "/opt/rsi/python", "/opt/rsi/python3"}
        if is_gpu03 and (
            bad_g03 := [
                *(f"{s}->{t}" for _, s, t, _ in parsed if _is_gpu52_path(s) or _is_gpu52_path(os.path.realpath(s)) or _is_gpu52_path(t)),
                *(
                    [str(py_link)]
                    if (py_link.is_symlink() or py_link.exists())
                    and (
                        _is_gpu52_path(os.path.realpath(str(py_link)))
                        or (py_link.is_symlink() and os.readlink(py_link).startswith("/") and _is_gpu52_path(os.readlink(py_link)))
                    )
                    else []
                ),
            ]
        ):
            raise RuntimeError(f"Cross-host GPU52 mount forbidden on {label} ({remote_host}): {bad_g03}")
        if (
            uses_g03_py := any(
                "enveda-gpu03-python" in s.split("/") or "enveda-gpu03-python" in _norm_abs(os.path.realpath(s)).split("/")
                for _, s, _, _ in parsed
            )
        ) and (
            miss_deps := [d for d in _GPU03_DEPS if not any(d == t or d.startswith(t + "/") for _, _, t, _ in parsed)]
        ):
            raise RuntimeError(f"Missing enveda-gpu03-python dependency mounts on {label} ({remote_host}): {miss_deps}")

        mounts = [e[0] for e in parsed]
        legacy_merged = [e[0] for e in _merge_and_validate(legacy_defaults)[0]] if auto_fallback else []
        optional_remote_sources = {
            str(DEFAULT_PRIZE_CORPUS_DIR.resolve()),
            *{
                p
                for m, s, t, opt in parsed
                if opt
                and t not in py_tgts
                and not (uses_g03_py and any(d == t or d.startswith(t + "/") for d in _GPU03_DEPS))
                for p in (s, _mount_src(m))
            },
            *(
                ()
                if is_gpu03
                else {
                    p
                    for m in LEGACY_GPU52_BASE_MOUNTS
                    if not (isinstance(m, dict) and _norm_abs(m["target"]) in py_tgts)
                    for p in (_mount_src(m), _norm_abs(_mount_src(m)))
                }
            ),
        }
        if offline_dry_run:
            raise RuntimeError(f"Remote GPU preflight offline_dry_run_blocked on {label} ({remote_host})")

        probe_py = _build_remote_probe_py()
        probe_payload = {
            "mounts": mounts,
            "legacy_mounts": legacy_merged,
            "auto_fallback": auto_fallback,
            "mode": probe_mode,
            "local_root": str(local_root),
            "disk4_root": str(os.environ.get("RSI_DISK4_ROOT") or DEFAULT_DISK4_ROOT),
            "base": str(base),
        }
        cmd = [
            "ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", remote_host,
            f"ls -la {shlex.quote(str(base))} >/dev/null && test -x {shlex.quote(str(base / 'python/bin/python3.12'))} && /usr/bin/python3 -m py_compile {shlex.quote(str(base / 'gpu52_job.py'))} {shlex.quote(str(base / 'namespace.py'))} && /usr/bin/python3 -c {shlex.quote(probe_py)} {shlex.quote(json.dumps(probe_payload))} {'1' if is_gpu03 else '0'}",
        ]
        probe_t0 = time.monotonic()
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(
                f"Remote GPU runtime preflight timed out (>30s, possible SSH/NFS stall) on {label} ({remote_host})"
            ) from exc
        probe_latency_ms = round((time.monotonic() - probe_t0) * 1000.0, 1)
        if probe_latency_ms > 5000.0:
            print(
                f"WARNING: Remote GPU preflight slow on {label} ({remote_host}): {probe_latency_ms}ms (check NFS/disk health)",
                file=sys.stderr,
            )
        if proc.returncode != 0:
            raise RuntimeError(
                f"Remote GPU runtime preflight failed on {label} ({remote_host}): {proc.stderr.strip() or proc.stdout.strip()}"
            )
        probe_out = _parse_probe(proc.stdout, "__RSI_PROBE__", dict, f"{label} ({remote_host})")
        missing_remote = list(probe_out.get("missing") or [])
        mount_conflicts = list(probe_out.get("conflicts") or [])
        if mount_conflicts:
            raise RuntimeError(
                f"Remote GPU mount type conflict on {label} ({remote_host}): {mount_conflicts}"
            )
        skipped_optional = [p for p in missing_remote if p in optional_remote_sources]
        missing_required = [p for p in missing_remote if p not in optional_remote_sources]
        if missing_required:
            raise RuntimeError(
                f"Remote GPU mount preflight failed on {label} ({remote_host}): required mounts missing on remote host: {missing_required}"
            )
        if not (
            py_targets := list(
                dict.fromkeys(
                    p
                    for p in (
                        probe_out["py_targets"]
                        if isinstance(probe_out.get("py_targets"), list)
                        else ([probe_out["py_target"]] if probe_out.get("py_target") else [])
                    )
                    if isinstance(p, str) and p
                )
            )
        ):
            raise RuntimeError(
                f"Remote GPU mount preflight failed on {label} ({remote_host}): missing executable GPU Python target under /opt/rsi"
            )
        import_mods = list(
            dict.fromkeys(
                [
                    "torch",
                    *(
                        m.strip()
                        for raw in ([probe_imports] if isinstance(probe_imports, str) else (probe_imports or []))
                        for m in str(raw).split(",")
                        if m.strip()
                    ),
                ]
            )
        )
        for py_exe in py_targets:
            imp_py = (
                "import importlib, json, sys\n"
                "bad = []\n"
                "for m in sys.argv[1:]:\n"
                "  try: importlib.import_module(m)\n"
                "  except Exception as e: bad.append(f'{m}: {type(e).__name__}: {e}')\n"
                "print('__RSI_IMP__' + json.dumps(bad))"
            )
            imp_cmd = [
                "ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", remote_host,
                f"{shlex.quote(py_exe)} -c {shlex.quote(imp_py)} " + " ".join(shlex.quote(m) for m in import_mods),
            ]
            try:
                imp_proc = subprocess.run(imp_cmd, capture_output=True, text=True, timeout=45)
            except subprocess.TimeoutExpired as exc:
                raise RuntimeError(
                    f"Remote GPU import probe timed out (>45s) on {label} ({remote_host})"
                ) from exc
            if imp_proc.returncode != 0:
                raise RuntimeError(
                    f"Remote GPU import probe failed on {label} ({remote_host}): {imp_proc.stderr.strip() or imp_proc.stdout.strip()}"
                )
            missing_mods = _parse_probe(imp_proc.stdout, "__RSI_IMP__", list, f"{label} ({remote_host}, {py_exe})")
            if missing_mods:
                raise RuntimeError(
                    f"Remote GPU Python missing required imports on {label} ({remote_host}, {py_exe}): {missing_mods}"
                )
        effective_mounts = probe_out.get("resolved_mounts") if isinstance(probe_out.get("resolved_mounts"), list) else mounts
        mounts_p.write_text(
            json.dumps(
                [m for m in effective_mounts if _norm_abs(_mount_src(m)) not in {_norm_abs(p) for p in skipped_optional}],
                indent=2,
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )
        probed[label] = {
            "ok": True,
            "host": remote_host,
            "base": str(base),
            "ssh_probe": "pass",
            "probe_latency_ms": probe_latency_ms,
            **({"selected_runtime": probe_out["selected_runtime"]} if probe_out.get("selected_runtime") else {}),
            **({"probed_imports": import_mods} if import_mods else {}),
            **({"skipped_missing_optional_mounts": skipped_optional} if skipped_optional else {}),
        }
    return {"ok": True, "hosts": probed}


def _preflight_four_point(args, host_source: Path) -> dict:
    sys.path.insert(0, str(host_source / "src"))
    from rsi_ml.type_c_validator import validate_type_c_bundle
    from rsi_ml.mid_publisher import resolve_mid_quota

    checks: dict[str, dict] = {}
    # 1. Tier-2 static Type C bundle check on live SOTA baseline + source-code presence guard
    baseline_res = validate_type_c_bundle(args.baseline_dir, forbid_patterns=args.forbid_pattern)
    checks["baseline_type_c"] = baseline_res
    if baseline_res.get("delivery_valid") != 1:
        raise RuntimeError(f"Baseline failed Tier-2 Type C validation: {baseline_res.get('error')}")
    if not getattr(args, "allow_binary_startpoint", False) and Path(args.baseline_dir).is_dir():
        src_exts = {".py", ".ipynb", ".cpp", ".cc", ".c", ".cu", ".rs", ".r", ".sh"}
        has_source = any(
            p.is_file() and p.suffix.lower() in src_exts
            for p in Path(args.baseline_dir).rglob("*")
        )
        checks["baseline_source_present"] = {"ok": has_source}
        if not has_source:
            raise RuntimeError(
                f"Baseline startpoint {args.baseline_dir} contains no runnable source code "
                "(pass --allow-binary-startpoint only if intentionally mounting static predictions)"
            )

    # 2. GPU pool policy check (if provided)
    if args.gpu_pool_policy:
        pol_path = Path(args.gpu_pool_policy)
        if not pol_path.is_file():
            raise RuntimeError(f"GPU pool policy not found: {pol_path}")
        pol = json.loads(pol_path.read_text(encoding="utf-8"))
        if not isinstance(pol, dict) or not isinstance(pol.get("hosts"), dict):
            raise RuntimeError(f"Malformed GPU pool policy JSON: {pol_path}")
        checks["gpu_pool_policy"] = {"ok": True, "path": str(pol_path), "hosts": sorted(pol["hosts"].keys())}
    else:
        checks["gpu_pool_policy"] = {"ok": True, "mode": "static_or_env"}

    # 3. Forbidden symlink roots isolation check (verify 0700 if dir exists)
    bad_perms = []
    for raw in args.forbidden_symlink_root:
        p = Path(raw)
        if p.exists():
            mode = stat.S_IMODE(p.stat().st_mode)
            if mode & 0o077:
                bad_perms.append(f"{p} (mode={oct(mode)}, expected 0700)")
    if bad_perms:
        raise RuntimeError("Forbidden truth roots are not 0700-isolated: " + "; ".join(bad_perms))
    checks["forbidden_roots"] = {"ok": True, "count": len(args.forbidden_symlink_root)}

    # 4. Kaggle daily quota check (skipped only under --offline-dry-run)
    if args.offline_dry_run:
        checks["kaggle_quota"] = {"ok": True, "status": "skipped_offline_dry_run"}
    else:
        saved_env: dict[str, str | None] = {}
        if args.host_env_file:
            env_path = Path(args.host_env_file)
            if not env_path.is_file():
                raise RuntimeError(f"Host environment file not found: {env_path}")
            host_env = json.loads(env_path.read_text(encoding="utf-8"))
            if isinstance(host_env, dict):
                for k, v in host_env.items():
                    if isinstance(k, str) and isinstance(v, str):
                        saved_env[k] = os.environ.get(k)
                        os.environ[k] = v
        try:
            q_settings = {"enabled": True, "mode": "dynamic", "reserve_final": args.reserve_final}
            if getattr(args, "mid_cap", None) is not None:
                q_settings["mid_cap"] = int(args.mid_cap)
            quota = resolve_mid_quota(args.competition, settings=q_settings)
        finally:
            for k, prev in saved_env.items():
                if prev is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = prev
        checks["kaggle_quota"] = quota
        if quota.get("reason") == "no_eligible_pool_accounts":
            raise RuntimeError(
                f"Kaggle quota preflight failed: no pool account has accepted rules for {args.competition}. "
                f"Enroll at least one pool account first. Detail: {quota}"
            )
        if quota.get("status") != "ready" or (
            int(quota.get("remaining_today", 0) or 0) < 1 and int(quota.get("max_mid", 0) or 0) < 1
        ):
            raise RuntimeError(f"Kaggle quota preflight failed: {quota}")

    return checks


def _run_preflight_and_director_validate(cfg: dict, cfg_path: Path, host_source: Path, shim_root: Path, run_root: Path) -> dict:
    sys.path.insert(0, str(host_source / "src"))
    sys.path.insert(0, str(shim_root))
    from rsi_ml import preflight as host_preflight
    import rsi_agent.director as director_mod

    pf_path = Path(cfg["preflight_path"])
    pf_path.parent.mkdir(parents=True, exist_ok=True)
    probe_dir = run_root / "probe"
    if probe_dir.exists():
        import shutil
        shutil.rmtree(probe_dir)
    (probe_dir / "control").mkdir(parents=True, exist_ok=True)
    report = host_preflight.check(cfg_path, probe_dir, native=True)
    pf_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if report.get("blockers"):
        raise RuntimeError(f"Host preflight blocked: {report['blockers']}")
    director_mod.validate(cfg)
    return {"status": report.get("status"), "blockers": report.get("blockers", []), "director_validate": "pass"}
