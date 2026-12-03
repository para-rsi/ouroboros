"""Bind competition run sources and validate the launcher configuration."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shlex
import shutil
import stat
import subprocess
import sys
import time

DEFAULT_HOST_SOURCE = Path("/mnt/disk1/zengzhitao/rsi-lab/rsi-research-host")


DEFAULT_PRIZE_CORPUS_DIR = Path("/mnt/disk2/zengzhitao/data/kaggle-prize-corpus-202611")


DEFAULT_GLOBAL_GPU_SCHED_STATE = Path("/mnt/disk3/zengzhitao/rsi-global-gpu-sched.json")


KNOWN_GPU_HOSTS: dict[str, dict] = {
    "gpu16": {"host": "", "shared_workspace": False, "python_bin": ""},
    "gpu52": {"host": "zengzhitao@172.28.4.52", "shared_workspace": True, "python_bin": "/opt/rsi"},
    "gpu03": {"host": "zengzhitao@172.28.4.3", "shared_workspace": True, "python_bin": "/opt/rsi"},
    "gpu81": {"host": "zengzhitao@172.28.4.81", "shared_workspace": True, "python_bin": "/opt/rsi"},
}


DEFAULT_GPU_RUNTIME_TEMPLATE = Path("/mnt/disk3/zengzhitao/rsi-competition-20261126/wave4b-20261127/squares-r4b-rsi/gpu-runtime")


DEFAULT_GPU52_BASE_MOUNTS = [
    "/mnt/disk0/zzt/rsi-lab/enveda-py311-local",
    "/mnt/disk0/zzt/rsi-lab/ntl-py311-deps",
    "/mnt/disk0/zzt/rsi-lab/math-d-20261114/gpu-runtime/python",
    "/mnt/disk0/zzt/fasth3-omni-ab-20261021/env",
    "/mnt/disk0/data/guohongjie/miniconda3",
    "/mnt/disk0/data/guohongjie/miniconda3/lib/python3.11/site-packages/nvidia/cu13/lib",
    {
        "source": "/mnt/disk3/zengzhitao/rsi-v3-sprint-20261123/enveda_r3/common/gpu-runtime/enveda-gpu52-python",
        "target": "/opt/rsi/python",
    },
    {
        "source": "/mnt/disk3/zengzhitao/rsi-v3-sprint-20261123/enveda_r3/common/gpu-runtime/enveda-gpu52-python",
        "target": "/opt/rsi/python3",
    },
    {
        "source": "/mnt/disk0/data/guohongjie/miniconda3/bin/ninja",
        "target": "/opt/rsi/ninja",
    },
]

_GPU03_RT = "/mnt/disk2/zengzhitao/data/unified-rsi-ml-mvp-20261015/model-backend-ab-20261106/runtime"
_GPU03_SH = "/mnt/disk3/zengzhitao/rsi-competition-20261126/gpu03-wave-20261128/shared-runtime"
DEFAULT_GPU03_BASE_MOUNTS = [
    *(f"{_GPU03_RT}/{s}" for s in ("python", "site-packages", "deps", "extra-deps")),
    "/mnt/disk3/zengzhitao/rsi-shared-hf-cache", f"{_GPU03_SH}/enveda-extra-site",
    *({"source": f"{_GPU03_SH}/enveda-gpu03-python", "target": t} for t in ("/opt/rsi/python", "/opt/rsi/python3")),
]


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
        (cfg.get("host") or KNOWN_GPU_HOSTS.get(lbl, {}).get("host")) for lbl, cfg in pol_hosts.items()
    ):
        pools_raw = env.get("RSI_GPU_REMOTE_POOLS")
        pools = json.loads(pools_raw) if isinstance(pools_raw, str) else (dict(pools_raw) if isinstance(pools_raw, dict) else {})
        if not isinstance(pools, dict):
            pools = {}
        updated = {}
        if pol_hosts:
            for label, hcfg in pol_hosts.items():
                preset = KNOWN_GPU_HOSTS.get(label, {})
                r_host = str(hcfg.get("host") or pools.get(label, {}).get("host") or preset.get("host") or "").strip()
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


def _ensure_gpu_runtime_and_probe(
    run_root: Path,
    gpu_pool_policy: str,
    readonly_paths: list[str],
    gpu_runtime_template: Path,
    offline_dry_run: bool = False,
    host_source: Path | None = None,
    probe_imports: list[str] | None = None,
) -> dict:
    """Ensure remote gpu-runtime has gpu52_job.py, namespace.py, clean mounts.json, and verify over SSH."""
    if not gpu_pool_policy:
        return {"ok": True, "mode": "no_gpu_pool_policy"}
    pol = json.loads(Path(gpu_pool_policy).read_text(encoding="utf-8"))
    hosts = pol.get("hosts") or {}
    probed: dict[str, dict] = {}
    for label, hcfg in hosts.items():
        if not isinstance(hcfg, dict) or not hcfg.get("enabled", True):
            continue
        remote_host = str(hcfg.get("host") or (os.environ.get("RSI_GPU_REMOTE_HOST", "zengzhitao@172.28.4.52") if label == "gpu52" else KNOWN_GPU_HOSTS.get(label.lower(), {}).get("host", ""))).strip()
        base_str = str(hcfg.get("base") or (str(run_root / "gpu-runtime") if remote_host else "")).strip()
        if not remote_host or not base_str:
            continue
        base = Path(base_str)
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
            if label == "gpu52" and tpl_py.is_symlink():
                py_link.symlink_to(os.readlink(tpl_py))
            elif (shared_py312 / "bin" / "python3.12").is_file():
                py_link.symlink_to(shared_py312)
            elif tpl_py.is_symlink():
                py_link.symlink_to(os.readlink(tpl_py))
            elif tpl_py.exists():
                py_link.symlink_to(tpl_py)
        def _mount_src(item) -> str:
            if isinstance(item, dict):
                return str(item.get("source") or "")
            return str(item or "")

        is_gpu03 = label.lower() == "gpu03" or remote_host.endswith("@172.28.4.3") or remote_host == "172.28.4.3"
        base_mounts = DEFAULT_GPU03_BASE_MOUNTS if is_gpu03 else DEFAULT_GPU52_BASE_MOUNTS
        mounts_p = base / "mounts.json"
        optional_remote_sources = {
            str(DEFAULT_PRIZE_CORPUS_DIR.resolve()),
            *(() if is_gpu03 else (_mount_src(m) for m in base_mounts if _mount_src(m))),
        }
        if mounts_p.is_file():
            mounts = list(json.loads(mounts_p.read_text(encoding="utf-8")))
        else:
            mounts = list(base_mounts)
            for rp in readonly_paths:
                r_abs = str(Path(rp).resolve())
                if r_abs not in mounts:
                    mounts.append(r_abs)
        if is_gpu03:
            bad = [_mount_src(m) for m in mounts if _mount_src(m).rstrip("/") == "/mnt/disk0" or "/mnt/disk0/" in _mount_src(m) or "enveda-gpu52-python" in _mount_src(m)]
            if bad:
                raise RuntimeError(f"Cross-host GPU52 mount forbidden on {label} ({remote_host}): {bad}")
        if not mounts_p.is_file():
            mounts_p.write_text(json.dumps(mounts, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        if offline_dry_run:
            probed[label] = {"ok": False, "preflight_ok": False, "host": remote_host, "base": str(base), "ssh_probe": "offline_dry_run_blocked"}
        else:
            # Verify runtime helpers AND every source path listed in mounts.json on the remote GPU host.
            # Optional host-local corpus/GPU52-only dirs absent on a remote GPU node (e.g. GPU03 local /mnt/disk2)
            # are pruned from that host's mounts.json instead of letting every remote GPU job fail with mount exit 32.
            probe_py = (
                "import json, os, sys\n"
                "ms = json.load(open(sys.argv[1]))\n"
                "missing, denied, conflicts, py_target = [], [], [], None\n"
                "for m in ms:\n"
                "  src = m.get('source', '') if isinstance(m, dict) else str(m)\n"
                "  tgt = m.get('target', '') if isinstance(m, dict) else ''\n"
                "  if not src: continue\n"
                "  try: os.stat(src)\n"
                "  except PermissionError: denied.append(src); continue\n"
                "  except (FileNotFoundError, NotADirectoryError): missing.append(src); continue\n"
                "  if not os.access(src, os.R_OK): denied.append(src); continue\n"
                "  if tgt in ('/opt/rsi/python', '/opt/rsi/python3'):\n"
                "    if os.path.isdir(src):\n"
                "      conflicts.append(f'{src} -> {tgt} (source is directory, expected executable file)')\n"
                "    elif not os.access(src, os.X_OK): denied.append(f'{src} (not executable for {tgt})')\n"
                "    elif py_target is None: py_target = src\n"
                "print(json.dumps({'missing': missing, 'permission_denied': denied, 'conflicts': conflicts, 'py_target': py_target}))"
            )
            cmd = [
                "ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", remote_host,
                f"ls -la '{base}' >/dev/null && test -x '{base}/python/bin/python3.12' && /usr/bin/python3 -m py_compile '{base}/gpu52_job.py' '{base}/namespace.py' && /usr/bin/python3 -c {shlex.quote(probe_py)} '{base}/mounts.json'",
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
            probe_out = json.loads((proc.stdout or "{}").strip().splitlines()[-1])
            missing_remote = list(probe_out.get("missing") or [])
            denied_remote = list(probe_out.get("permission_denied") or [])
            if denied_remote:
                raise RuntimeError(f"Remote GPU mount preflight permission_denied on {label} ({remote_host}): {denied_remote}")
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
            if skipped_optional:
                skip_set = set(skipped_optional)
                filtered = [m for m in mounts if _mount_src(m) not in skip_set]
                mounts_p.write_text(json.dumps(filtered, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            import_mods = list(dict.fromkeys([*(["torch"] if probe_out.get("py_target") else []), *(m.strip() for raw in (probe_imports or []) for m in str(raw).split(",") if m.strip())]))
            if import_mods:
                py_exe = probe_out.get("py_target") or f"{base}/python/bin/python3.12"
                imp_py = (
                    "import importlib, json, sys\n"
                    "bad = []\n"
                    "for m in sys.argv[1:]:\n"
                    "  try: importlib.import_module(m)\n"
                    "  except Exception as e: bad.append(f'{m}: {type(e).__name__}: {e}')\n"
                    "print(json.dumps(bad))"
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
                raw_imp = (imp_proc.stdout or "").strip()
                missing_mods = json.loads(raw_imp.splitlines()[-1]) if raw_imp else ["<empty import probe output>"]
                if missing_mods:
                    raise RuntimeError(
                        f"Remote GPU Python missing required imports on {label} ({remote_host}, {py_exe}): {missing_mods}"
                    )
            probed[label] = {
                "ok": True,
                "preflight_ok": True,
                "host": remote_host,
                "base": str(base),
                "ssh_probe": "pass",
                "probe_latency_ms": probe_latency_ms,
                **({"probed_imports": import_mods} if import_mods else {}),
                **({"skipped_missing_optional_mounts": skipped_optional} if skipped_optional else {}),
            }
    all_ok = all(bool(v.get("ok")) for v in probed.values())
    return {"ok": all_ok, "preflight_ok": all_ok, "hosts": probed, **({} if all_ok else {"reason": "offline_dry_run_blocked"})}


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
