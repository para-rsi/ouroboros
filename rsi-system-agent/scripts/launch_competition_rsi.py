#!/usr/bin/env python3
"""Universal lightweight launcher for RSI Competition Profile (profile="competition").

Replaces bespoke 30 KB launch_*.py scripts with a single declarative launcher:
- Uses live open-source SOTA `baseline/` as T0 directly (no forced toy rewrite).
- Runs a 4-point minimal preflight (Tier-2 static Type C contract, GPU pool policy,
  forbidden truth root isolation, and Kaggle quota check) plus real `director.validate()`.
- Creates a `.pythonpath-shim/rsi_agent` worktree shim so `run_director.sh` imports
  the feature worktree's `rsi_agent` instead of being shadowed by editable `main`.
"""
from __future__ import annotations

import argparse
import ast
from importlib.util import module_from_spec, spec_from_file_location
import json
import math
import os
import sys
from pathlib import Path
import shlex
import subprocess
import tempfile
import time


def _load_sibling_module(name):
    source = Path(__file__).resolve().with_name(f"{name}.py")
    spec = spec_from_file_location(f"{__name__}.{name}", source)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load launcher helper {source}")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


if __package__:
    from . import competition_preflight, competition_public_sources
else:
    competition_preflight = _load_sibling_module("competition_preflight")
    competition_public_sources = _load_sibling_module("competition_public_sources")

PUBLIC_KERNELS_BRIEF_MAX_BYTES = competition_public_sources.PUBLIC_KERNELS_BRIEF_MAX_BYTES
PRIOR_ART_BRIEF_MAX_BYTES = competition_public_sources.PRIOR_ART_BRIEF_MAX_BYTES
stage_p_with_prior_art_skill = competition_public_sources.stage_p_with_prior_art_skill
prepare_prior_art_brief = competition_public_sources.prepare_prior_art_brief
extract_reported_public_scores = competition_public_sources.extract_reported_public_scores
render_public_kernels_brief = competition_public_sources.render_public_kernels_brief
prepare_public_kernels_brief = competition_public_sources.prepare_public_kernels_brief

DEFAULT_HOST_SOURCE = competition_preflight.DEFAULT_HOST_SOURCE
DEFAULT_PRIZE_CORPUS_DIR = competition_preflight.DEFAULT_PRIZE_CORPUS_DIR
DEFAULT_GLOBAL_GPU_SCHED_STATE = competition_preflight.DEFAULT_GLOBAL_GPU_SCHED_STATE
KNOWN_GPU_HOSTS = competition_preflight.KNOWN_GPU_HOSTS
DEFAULT_GPU_RUNTIME_TEMPLATE = competition_preflight.DEFAULT_GPU_RUNTIME_TEMPLATE
LEGACY_GPU52_PYTHON = "/mnt/disk3/zengzhitao/rsi-v3-sprint-20261123/enveda_r3/common/gpu-runtime/enveda-gpu52-python"
PERSISTENT_GPU52_PYTHON = Path("/mnt/disk3/zengzhitao/rsi-competition-20261126/shared-runtime/enveda-gpu52-python")
_ENVEDA_ONLY_GPU52_MOUNT = "/mnt/disk0/zzt/rsi-lab/enveda-py311-local"


def _resolve_gpu52_base_mounts(
    base_mounts,
    *,
    competition: str = "",
    persistent_wrapper: Path = PERSISTENT_GPU52_PYTHON,
    keep_obsolete: bool = False,
):
    """Resolve GPU52 mounts: drop obsolete legacy paths by default, replace deleted legacy wrapper, and omit Enveda-only mount for non-Enveda tasks."""
    pw = Path(persistent_wrapper)
    use_persistent = pw.is_file() and not Path(LEGACY_GPU52_PYTHON).is_file()
    comp_l = str(competition or "").strip().lower()
    is_enveda = (not comp_l) or ("enveda" in comp_l) or ("casmi" in comp_l)
    obsolete = set() if keep_obsolete else set(competition_preflight.OBSOLETE_LEGACY_GPU52_MOUNTS) - {LEGACY_GPU52_PYTHON}
    out = []
    for item in base_mounts:
        src = str(item.get("source") or "") if isinstance(item, dict) else str(item or "")
        if src in obsolete:
            continue
        if isinstance(item, str) and item == _ENVEDA_ONLY_GPU52_MOUNT and not is_enveda:
            continue
        if isinstance(item, dict) and str(item.get("source") or "") == _ENVEDA_ONLY_GPU52_MOUNT and not is_enveda:
            continue
        if isinstance(item, dict) and str(item.get("source") or "") == LEGACY_GPU52_PYTHON and use_persistent:
            out.append({**item, "source": str(pw)})
        else:
            out.append(dict(item) if isinstance(item, dict) else item)
    return out


def _probe_remote_anchor_readonly_paths(
    gpu_pool_policy: str,
    anchor_paths: list[str],
    *,
    offline_dry_run: bool = False,
) -> dict:
    """Verify anchor_readonly_path readability and /proc/self/mountinfo anchors on GPU hosts WITHOUT writing them to shared mounts.json."""
    clean_anchors = [str(Path(p).resolve()) for p in (anchor_paths or []) if str(p or "").strip()]
    if not clean_anchors or not gpu_pool_policy:
        return {"ok": True, "checked": 0, "hosts": {}}
    pol_path = Path(gpu_pool_policy)
    if not pol_path.is_file():
        return {"ok": True, "checked": 0, "hosts": {}}
    pol = json.loads(pol_path.read_text(encoding="utf-8"))
    hosts = pol.get("hosts") if isinstance(pol.get("hosts"), dict) else {}
    checked_hosts: dict[str, dict] = {}
    local_root = str(competition_preflight.resolve_local_root())
    disk4_root = str(os.environ.get("RSI_DISK4_ROOT") or competition_preflight.DEFAULT_DISK4_ROOT)
    probe_py = competition_preflight._build_remote_anchor_probe_py()
    for label, hcfg in hosts.items():
        if not isinstance(hcfg, dict) or not hcfg.get("enabled", True):
            continue
        lbl = str(label or "").strip().lower()
        remote_host = competition_preflight._resolve_host_endpoint(label, hcfg, allow_env_gpu52=True)
        if not remote_host:
            if lbl == "gpu16":
                competition_preflight.validate_gpu16_local_anchors(
                    clean_anchors,
                    local_root=local_root,
                    disk4_root=disk4_root,
                    require_zt_binds=True,
                    require_disk3=True,
                )
                checked_hosts[label] = {"ok": True, "host": "local", "checked": len(clean_anchors)}
            continue
        if offline_dry_run:
            checked_hosts[label] = {"ok": True, "skipped": "offline_dry_run", "checked": len(clean_anchors)}
            continue
        host_canon = competition_preflight._canon_host(label, remote_host)
        is_g03 = host_canon == "gpu03"
        cmd = [
            "ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", remote_host,
            f"/usr/bin/python3 -c {shlex.quote(probe_py)} {shlex.quote(json.dumps(clean_anchors))} {'1' if is_g03 else '0'} {shlex.quote(local_root)} {shlex.quote(disk4_root)} {shlex.quote(host_canon)}",
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        if proc.returncode != 0:
            raise RuntimeError(
                f"Remote GPU anchor preflight failed on {label} ({remote_host}): {proc.stderr.strip() or proc.stdout.strip()}"
            )
        checked_hosts[label] = {"ok": True, "host": remote_host, "checked": len(clean_anchors)}
    return {"ok": True, "checked": len(clean_anchors), "hosts": checked_hosts}


_RAW_GPU52_BASE_MOUNTS = list(competition_preflight.DEFAULT_GPU52_BASE_MOUNTS)
_RAW_LEGACY_GPU52_BASE_MOUNTS = list(competition_preflight.LEGACY_GPU52_BASE_MOUNTS)
DEFAULT_GPU52_BASE_MOUNTS = _resolve_gpu52_base_mounts(_RAW_GPU52_BASE_MOUNTS)
competition_preflight.DEFAULT_GPU52_BASE_MOUNTS = list(DEFAULT_GPU52_BASE_MOUNTS)
competition_preflight.LEGACY_GPU52_BASE_MOUNTS = _resolve_gpu52_base_mounts(_RAW_LEGACY_GPU52_BASE_MOUNTS)
_ensure_worktree_shim = competition_preflight._ensure_worktree_shim
build_dynamic_gpu_pool_policy = competition_preflight.build_dynamic_gpu_pool_policy
sanitize_host_env_for_run = competition_preflight.sanitize_host_env_for_run
_ensure_gpu_runtime_and_probe = competition_preflight._ensure_gpu_runtime_and_probe
_preflight_four_point = competition_preflight._preflight_four_point
_run_preflight_and_director_validate = competition_preflight._run_preflight_and_director_validate

DEFAULT_AGENT_SOURCE = Path(__file__).resolve().parents[1]
DEFAULT_HOST_PYTHON = Path("/mnt/disk1/zengzhitao/rsi-lab/rsi-research-host/.venv/bin/python")
_agent_venv_python = DEFAULT_AGENT_SOURCE / ".venv/bin/python"
DEFAULT_AGENT_PYTHON = _agent_venv_python if _agent_venv_python.is_file() else Path(sys.executable)
DEFAULT_CODEX_BIN = Path("/home/zengzhitao/.local/bin/codex")
DEFAULT_CODEX_AUTH = Path("/home/zengzhitao/.codex/auth.json")
DEFAULT_AUTH_REF = Path("/mnt/disk3/zengzhitao/rsi-v3-sprint-20261123/AUTHORIZATION.json")
DEFAULT_M_PATH = Path("/mnt/disk1/zengzhitao/rsi-lab/memory/competition")
DEFAULT_PRIOR_ART_SKILL = Path("/mnt/disk1/zengzhitao/rsi-lab/skills/comp-prior-art-evolution")
DEFAULT_MAX_OUTPUT_TOKENS = 32768


def validate_scorer_result_contract(
    result: object,
    *,
    metric: str,
    expected: dict | None = None,
    expect_valid: bool = True,
) -> float | None:
    """Validate scorer JSON against Host `candidate_evaluation.validate_result` contract."""
    if not isinstance(result, dict):
        raise ValueError(f"Scorer output must be a JSON object, got {type(result).__name__}")
    if expect_valid:
        if result.get("valid") is not True:
            if result.get("ok") is True:
                raise ValueError(
                    f'Scorer returned ok=true without valid=true; Host requires explicit "valid": true and a finite {metric}'
                )
            raise ValueError(f"Scorer must return valid=true and a finite {metric}")
        val = result.get(metric)
        if type(val) not in (int, float) or not math.isfinite(val):
            raise ValueError(f"Scorer must return valid=true and a finite {metric}")
        for key, exp_val in (expected or {}).items():
            if result.get(key) != exp_val:
                raise ValueError(f"Scoring protocol differs at {key}")
        return float(val)
    if result.get("valid") is not False:
        if result.get("ok") is False:
            raise ValueError('Failed scorer returned ok=false without valid=false; emit explicit "valid": false')
        raise ValueError("Failed scorer must return explicit valid=false")
    return None


def _resolve_python_scorer_script(cmd: list[str]) -> Path | None:
    """Return the Python entrypoint script path when `cmd` invokes a local `.py` scorer directly."""
    if not cmd:
        return None
    head = cmd[0]
    if head.endswith(".py") and "{candidate}" not in head and "{output}" not in head:
        return Path(head)
    exe_name = Path(head).name.lower()
    if not (exe_name.startswith("python") or exe_name.startswith("pypy")):
        return None
    idx = 1
    while idx < len(cmd):
        tok = cmd[idx]
        if tok == "--":
            idx += 1
            if idx < len(cmd):
                cand = cmd[idx]
                if cand.endswith(".py") and "{candidate}" not in cand and "{output}" not in cand:
                    return Path(cand)
            return None
        if tok in ("-c", "-m"):
            return None
        if tok in ("-W", "-X"):
            idx += 2
            continue
        if tok.startswith("-"):
            idx += 1
            continue
        if tok.endswith(".py") and "{candidate}" not in tok and "{output}" not in tok:
            return Path(tok)
        return None
    return None


def _static_check_scorer_script(script_path: Path) -> None:
    """Block custom Python scorers that build & serialize a JSON dict without any `valid` field."""
    src = script_path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(script_path))
    writes_json = False
    constructs_dict = False
    has_valid_field = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and node.value == "valid":
            has_valid_field = True
        elif isinstance(node, ast.keyword) and node.arg == "valid":
            has_valid_field = True
        elif isinstance(node, ast.Dict):
            constructs_dict = True
        elif isinstance(node, ast.Call):
            fn = node.func
            if isinstance(fn, ast.Name) and fn.id == "dict":
                constructs_dict = True
            if (isinstance(fn, ast.Attribute) and fn.attr in ("dumps", "dump")) or (
                isinstance(fn, ast.Name) and fn.id in ("dumps", "dump")
            ):
                writes_json = True
    if writes_json and constructs_dict and not has_valid_field:
        raise RuntimeError(
            f'Scorer script {script_path} serializes JSON without any "valid" field; '
            'Host candidate_evaluation requires explicit "valid": true/false ("ok": true is rejected).'
        )


def _preflight_score_command_contract(cfg: dict, *, probe_candidate: Path | None = None) -> dict:
    """Verify custom `evaluation.command` placeholders, static `valid` contract, and optional CPU probe."""
    ev = cfg.get("evaluation") or {}
    cmd = [str(part) for part in (ev.get("command") or [])]
    metric = str(ev.get("metric") or "").strip()
    expected = ev.get("expected") if isinstance(ev.get("expected"), dict) else None
    if not cmd or not metric:
        raise RuntimeError("Custom evaluation.command requires non-empty command and metric")
    if not any("{candidate}" in part for part in cmd) or not any("{output}" in part for part in cmd):
        raise RuntimeError("Custom evaluation.command must include both {candidate} and {output} placeholders")

    checked_scripts: list[str] = []
    scorer_script = _resolve_python_scorer_script(cmd)
    if scorer_script is not None:
        if not scorer_script.is_file():
            raise RuntimeError(f"Custom score_command script not found: {scorer_script}")
        _static_check_scorer_script(scorer_script)
        checked_scripts.append(str(scorer_script))

    probe_info: dict[str, object] = {"status": "skipped"}
    if probe_candidate is not None:
        cand = Path(probe_candidate).resolve()
        if not cand.exists():
            raise RuntimeError(f"Score probe candidate not found: {cand}")
        with tempfile.TemporaryDirectory(prefix="rsi_score_probe_") as td:
            out_json = Path(td) / "probe_result.json"
            run_cmd = [
                part.replace("{candidate}", str(cand)).replace("{output}", str(out_json))
                for part in cmd
            ]
            env = dict(os.environ)
            env["CUDA_VISIBLE_DEVICES"] = ""
            env["PYTHONDONTWRITEBYTECODE"] = "1"
            timeout_s = min(300, max(10, int(ev.get("timeout_seconds") or 300)))
            proc = subprocess.run(run_cmd, env=env, capture_output=True, text=True, timeout=timeout_s)
            if proc.returncode != 0 or not out_json.is_file():
                detail = (proc.stderr or proc.stdout or f"exit={proc.returncode}").strip()[-800:]
                raise RuntimeError(f"Score command contract probe failed on {cand}: {detail}")
            parsed = json.loads(out_json.read_text(encoding="utf-8"))
            score_val = validate_scorer_result_contract(parsed, metric=metric, expected=expected, expect_valid=True)
            probe_info = {"status": "pass", "candidate": str(cand), "metric": metric, "value": score_val}

    return {
        "ok": True,
        "metric": metric,
        "checked_scripts": checked_scripts,
        "live_probe": probe_info,
    }


def detect_config_warnings(cfg: dict) -> list[str]:
    """Surface risky launcher defaults (e.g. collapsed standard/frontier tiers or low token cap)."""
    warnings: list[str] = []
    tiers = cfg.get("executor_tiers") or {}
    std = tiers.get("standard") or {}
    frt = tiers.get("frontier") or {}
    std_name = std.get("name")
    frt_name = frt.get("name")
    if std_name and frt_name and std_name == frt_name:
        warnings.append(
            f"standard and frontier executor tiers resolve to the same model ({std_name}); "
            "pass --frontier-worker-model for distinct frontier routing."
        )
    max_out = (cfg.get("budget") or {}).get("max_output_tokens")
    if isinstance(max_out, int) and max_out <= 8192:
        warnings.append(
            f"budget.max_output_tokens={max_out} is low for reasoning models and risks output_length truncation."
        )
    if cfg.get("director_session_reuse") is False:
        warnings.append(
            "director_session_reuse=false disables 1M-window prefix cache reuse; omit --no-director-session-reuse unless debugging session issues."
        )
    mid_cfg = cfg.get("mid_submissions") or {}
    t0_lb = mid_cfg.get("t0_public_score")
    pub_lb = mid_cfg.get("public_sota_score")
    sel_mode = (cfg.get("selection") or {}).get("mode") or (cfg.get("task") or {}).get("metrics", {}).get("direction") or "max"
    if isinstance(t0_lb, (int, float)) and isinstance(pub_lb, (int, float)) and competition_public_sources._score_better(float(pub_lb), float(t0_lb), str(sel_mode)):
        pub_ref = mid_cfg.get("public_sota_ref") or "public kernel"
        warnings.append(
            f"PUBLIC_SOTA_AHEAD: {pub_ref} self-reported LB={float(pub_lb):.6g} beats t0_public_score={float(t0_lb):.6g} (mode={sel_mode}); reproduce public SOTA before incremental hill-climbing."
        )
    return warnings


def _abspath_preserve_venv(path: Path | str) -> str:
    """Return an absolute path without dereferencing `.venv/bin/python` symlinks."""
    return os.path.abspath(str(path))


def render_systemd_unit(
    *,
    description: str,
    run_root: Path,
    runner_script: Path,
    post_u_script: Path | None = None,
    timeout_stop_sec: int = 1800,
) -> str:
    """Render a systemd user service unit with sufficient TimeoutStopSec for ExecStopPost U hooks."""
    lines = [
        "[Unit]",
        f"Description={description}",
        "After=network-online.target",
        "",
        "[Service]",
        "Type=simple",
        f"WorkingDirectory={run_root}",
        f"ExecStart={runner_script}",
        "Restart=no",
        f"TimeoutStopSec={int(timeout_stop_sec)}",
        f"StandardOutput=append:{run_root / 'director.stdout.log'}",
        f"StandardError=append:{run_root / 'director.stderr.log'}",
    ]
    if post_u_script is not None:
        lines.append(f"ExecStopPost=-{post_u_script}")
    lines.extend(["", "[Install]", "WantedBy=default.target", ""])
    return "\n".join(lines)


def build_config(args, host_source: Path, agent_source: Path, run_root: Path) -> dict:
    use_blank_m = bool(getattr(args, "blank_m", False))
    if args.m_path:
        m_path = Path(args.m_path)
        m_version = m_path.name
    elif not use_blank_m and (DEFAULT_M_PATH / "INDEX.md").is_file():
        m_path = DEFAULT_M_PATH
        m_version = "competition"
    else:
        m_path = run_root / "clean-m"
        m_version = "empty"
    if not m_path.exists():
        m_path.mkdir(parents=True, exist_ok=True)
        (m_path / "INDEX.md").write_text(
            "# Clean Competition Memory (M)\n\nRound 1 clean slate. Only LB-calibrated findings (<15 KB total).\n",
            encoding="utf-8",
        )
    if args.p_path:
        p_path = Path(args.p_path)
        p_version = p_path.name
    else:
        p3_cand = agent_source / "skills" / "rsi-agent-competition-u3"
        if (p3_cand / "SKILL.md").is_file():
            p_path = p3_cand
            p_version = p3_cand.name
        else:
            p_path = agent_source / "skills" / "rsi-agent-competition"
            p_version = "competition"
    use_prior_art_skill = not bool(getattr(args, "no_prior_art_skill", False))
    prior_art_skill_dir: Path | None = None
    if use_prior_art_skill:
        cand_skill = Path(args.prior_art_skill) if getattr(args, "prior_art_skill", "") else DEFAULT_PRIOR_ART_SKILL
        if (cand_skill / "SKILL.md").is_file():
            prior_art_skill_dir = cand_skill.resolve()
        elif getattr(args, "prior_art_skill", ""):
            raise RuntimeError(f"Missing --prior-art-skill SKILL.md under: {cand_skill}")
    p_path, prior_art_mounted = stage_p_with_prior_art_skill(p_path, run_root, prior_art_skill_dir)
    corpus_dir = DEFAULT_PRIZE_CORPUS_DIR if DEFAULT_PRIZE_CORPUS_DIR.is_dir() else None
    prior_art_brief_dir = prepare_prior_art_brief(args, run_root, prior_art_skill_dir, corpus_dir)
    public_kernels_dir, public_kernels_meta = prepare_public_kernels_brief(args, run_root, mode=str(getattr(args, "mode", "max") or "max"))
    anchor_ep = getattr(args, "anchor_epoch", None)
    now = float(anchor_ep) if isinstance(anchor_ep, (int, float)) and float(anchor_ep) > 0 else time.time()
    deadline = now + float(args.hours) * 3600.0
    gpu_seconds = int(float(args.hours) * 3600 * max(1, int(args.max_executors))) if int(args.gpu_mib) > 0 else 0

    max_output_tokens = int(args.max_output_tokens) if args.max_output_tokens is not None else DEFAULT_MAX_OUTPUT_TOKENS
    if max_output_tokens <= 0:
        raise ValueError(f"--max-output-tokens must be positive, got {max_output_tokens}")

    deliv_cmd = [
        str(args.host_python), "-B", str(host_source / "rsi-host"), "validate-type-c",
        "--candidate", "{candidate}", "--output", "{output}",
    ]
    for pat in args.forbid_pattern:
        deliv_cmd.extend(["--forbid-pattern", pat])
    if getattr(args, "require_sota_sources", False):
        deliv_cmd.extend(["--require-sources-from", str(Path(args.baseline_dir).resolve())])

    eval_cmd = list(args.score_command) if args.score_command else deliv_cmd
    eval_metric = args.metric if args.score_command else "delivery_valid"
    eval_mode = args.mode if args.score_command else "max"

    mid_cfg: dict = {
        "enabled": True,
        "mode": "dynamic",
        "competition": args.competition,
        "is_kernels_only": True,
        "reserve_final": args.reserve_final,
        "submission_filename": args.submission_filename,
        "auto_calibrate_t0": args.t0_public_score is None,
        "allow_readonly_symlinks": True,
        "forbidden_symlink_roots": list(args.forbidden_symlink_root),
    }
    mid_cap = getattr(args, "mid_cap", None)
    if mid_cap is not None:
        if int(mid_cap) < 0:
            raise ValueError(f"--mid-cap must be non-negative, got {mid_cap}")
        mid_cfg["mid_cap"] = int(mid_cap)
    if args.t0_public_score is not None:
        mid_cfg["t0_public_score"] = float(args.t0_public_score)
    pub_sota_score = getattr(args, "public_sota_score", None)
    pub_sota_ref = str(getattr(args, "public_sota_ref", "") or "").strip()
    if pub_sota_score is None and isinstance(public_kernels_meta.get("best_public_score"), (int, float)):
        pub_sota_score = float(public_kernels_meta["best_public_score"])
        if not pub_sota_ref and public_kernels_meta.get("best_public_ref"):
            pub_sota_ref = str(public_kernels_meta["best_public_ref"])
    if pub_sota_score is not None:
        mid_cfg["public_sota_score"] = float(pub_sota_score)
    if pub_sota_ref:
        mid_cfg["public_sota_ref"] = pub_sota_ref
    if args.mid_prefix:
        mid_cfg["prefix"] = str(args.mid_prefix).strip()

    def _build_worker_tier_cfg(
        model_name: str,
        auth_mode: str,
        reasoning_effort: str,
        tier_max_output_tokens: int | None,
        fallback_model_name: str = "",
    ) -> dict:
        eff_fb = str(fallback_model_name or args.fallback_model or "").strip()
        if eff_fb.lower() in ("none", "off", "false"):
            eff_fb = ""
        tcfg: dict = {
            "name": model_name,
            "auth_mode": auth_mode,
            "reasoning_effort": reasoning_effort,
            "protocol": "responses",
        }
        if auth_mode != "chatgpt":
            tcfg["base_url"] = "http://127.0.0.1:8789"
            tcfg["fallback_base_url"] = "https://cloud.phanthy.com/phanrouter"
        elif eff_fb:
            tcfg["base_url"] = "http://127.0.0.1:8789"
            tcfg["fallback_base_url"] = "https://cloud.phanthy.com/phanrouter"
            tcfg["fallback_model"] = {
                "name": eff_fb,
                "auth_mode": "gateway",
                "reasoning_effort": reasoning_effort,
            }
            tcfg["cooldown_seconds"] = 1800
        if tier_max_output_tokens is not None:
            t_cap = int(tier_max_output_tokens)
            if t_cap <= 0 or t_cap > max_output_tokens:
                raise ValueError(f"Tier max_output_tokens ({t_cap}) must be in (0, {max_output_tokens}]")
            tcfg["max_output_tokens"] = t_cap
        return tcfg

    std_model = args.standard_worker_model or args.worker_model
    std_auth = args.standard_worker_auth or "gateway"
    std_effort = args.standard_reasoning_effort or "max"
    standard_tier_cfg = _build_worker_tier_cfg(
        std_model, std_auth, std_effort, args.standard_max_output_tokens
    )

    frt_model = args.frontier_worker_model or std_model
    frt_auth = args.frontier_worker_auth or std_auth
    frt_effort = args.frontier_reasoning_effort or std_effort
    frontier_tier_cfg = _build_worker_tier_cfg(
        frt_model, frt_auth, frt_effort, args.frontier_max_output_tokens,
        fallback_model_name=args.frontier_fallback_model,
    )
    worker_model_cfg = dict(standard_tier_cfg)
    director_auth = str(getattr(args, "director_auth", "chatgpt") or "chatgpt")
    director_effort = str(getattr(args, "director_reasoning_effort", "high") or "high")
    director_fb = str(args.fallback_model or "").strip()
    if director_fb.lower() in ("none", "off", "false"):
        director_fb = ""
    director_model_cfg: dict = {
        "name": args.model_name,
        "auth_mode": director_auth,
        "reasoning_effort": director_effort,
        "protocol": "responses",
    }
    if director_auth != "chatgpt":
        director_model_cfg["base_url"] = "https://cloud.phanthy.com/phanrouter"
    elif director_fb:
        director_model_cfg["base_url"] = "http://127.0.0.1:8789"
        director_model_cfg["fallback_base_url"] = "https://cloud.phanthy.com/phanrouter"
        director_model_cfg["fallback_model"] = {
            "name": director_fb,
            "auth_mode": "gateway",
            "reasoning_effort": director_effort,
        }
        director_model_cfg["cooldown_seconds"] = 1800

    mcp_binding: dict = {
        "competition": args.competition,
        "direction": "higher" if eval_mode == "max" else "lower",
        "gpu_mib": int(args.gpu_mib),
        "gpu_seconds_budget": gpu_seconds,
    }
    caps = ["resources", "web_search", "web_fetch", "paper_search", "deep_research", "kaggle_read", "public_sources", "public_asset"]
    if int(args.gpu_mib) > 0:
        mcp_binding["gpu_avoid_shared"] = True
        if getattr(args, "gpu_pool_policy", "") and Path(args.gpu_pool_policy).is_file():
            pol_doc = json.loads(Path(args.gpu_pool_policy).read_text(encoding="utf-8"))
            en_hosts = [
                lbl for lbl, hcfg in (pol_doc.get("hosts") or {}).items()
                if isinstance(hcfg, dict) and hcfg.get("enabled", True)
            ]
            if en_hosts:
                mcp_binding["gpu_hosts"] = en_hosts
                if len(en_hosts) == 1:
                    mcp_binding["gpu_host"] = en_hosts[0]
        caps.extend(["gpu_run", "gpu_control"])

    preflight_path = run_root / "run-meta" / "PREFLIGHT.json"
    anchor_sources = {str(Path(p).resolve()) for p in (getattr(args, "anchor_readonly_path", None) or [])}
    readonly_entries: list[str | dict] = []
    seen_ro_sources: set[str] = set()
    for p in (getattr(args, "anchor_readonly_path", None) or []):
        abs_p = str(Path(p).resolve())
        if abs_p not in seen_ro_sources:
            readonly_entries.append({"source": abs_p, "target": abs_p, "anchor": True})
            seen_ro_sources.add(abs_p)
    extra_plain_ro = [
        *(str(Path(p).resolve()) for p in args.readonly_path),
        *([str(prior_art_brief_dir.resolve())] if prior_art_brief_dir else []),
        *([str(public_kernels_dir.resolve())] if public_kernels_dir else []),
        *([str(corpus_dir.resolve())] if (prior_art_mounted and corpus_dir) else []),
    ]
    for abs_p in extra_plain_ro:
        if abs_p not in seen_ro_sources and abs_p not in anchor_sources:
            readonly_entries.append(abs_p)
            seen_ro_sources.add(abs_p)
    min_gap_ratio = getattr(args, "min_gap_closure_ratio", None)
    if min_gap_ratio is None and getattr(args, "target_sota", None) is not None:
        min_gap_ratio = 0.01

    comp_tree_raw = str(getattr(args, "competition_tree", "") or "").strip()
    if comp_tree_raw and Path(comp_tree_raw).expanduser().is_symlink():
        raise ValueError(f"Refusing symlink --competition-tree: {comp_tree_raw}")
    res_diag_raw = str(getattr(args, "residual_diagnosis", "") or "").strip()
    if comp_tree_raw and res_diag_raw and Path(comp_tree_raw).resolve() != Path(res_diag_raw).resolve():
        raise ValueError(
            f"Pass either --competition-tree ({comp_tree_raw}) or --residual-diagnosis ({res_diag_raw}), not two different files"
        )
    effective_diag_raw = comp_tree_raw or res_diag_raw
    raw_u_mode = str(getattr(args, "post_round_u_mode", "auto") or "auto").strip().lower()
    eff_u_mode = ("full" if comp_tree_raw else "off") if raw_u_mode == "auto" else raw_u_mode
    zoo_export_raw = str(getattr(args, "zoo_export_path", "") or "").strip()
    next_inputs_raw = str(getattr(args, "next_round_inputs", "") or "").strip()
    history_paths_resolved: list[str] = []
    inheritance_cfg = {
        "tree_mode": eff_u_mode,
        "tree_path": str(Path(comp_tree_raw).resolve()) if comp_tree_raw else None,
        "zoo_export_path": str(Path(zoo_export_raw).resolve()) if zoo_export_raw else None,
        "history_paths": list(history_paths_resolved),
        "next_round_inputs": str(Path(next_inputs_raw).resolve()) if next_inputs_raw else None,
    }

    cfg: dict = {
        "schema_version": 1,
        "profile": "competition",
        "condition": "D",
        "backend": "native",
        "authorization_ref": str(Path(args.authorization_ref).resolve()),
        "preflight_path": str(preflight_path),
        "director_session_reuse": bool(getattr(args, "director_session_reuse", True)),
        "allow_readonly_symlinks": True,
        "forbidden_symlink_roots": list(args.forbidden_symlink_root),
        "max_executors": int(args.max_executors),
        "research_stop_policy": "fixed-deadline",
        "closeout": {"seconds": 300},
        "delivery_reserve_seconds": 300,
        "model": worker_model_cfg,
        "director_model": director_model_cfg,
        "executor_tiers": {"standard": standard_tier_cfg, "frontier": frontier_tier_cfg},
        "inputs": {
            "p_version": p_version,
            "p_path": str(p_path.resolve()),
            "m_version": m_version,
            "m_path": str(m_path.resolve()),
            "goal_md": str(Path(args.goal_md).resolve()),
            "history_paths": [],
            **({"discussions_brief": str(Path(args.discussions_brief).resolve())} if getattr(args, "discussions_brief", "") else {}),
            **({"residual_diagnosis": str(Path(effective_diag_raw).resolve())} if effective_diag_raw else {}),
            **({"deanchor_startpoint": str(Path(args.deanchor_startpoint).resolve())} if getattr(args, "deanchor_startpoint", "") else {}),
        },
        "task": {
            "question": f"Beat live open-source SOTA on real Kaggle Public LB for {args.competition}.",
            "hypothesis": "Preserve SOTA floor while autonomously balancing conservative gains and high-upside breakthroughs.",
            "startpoint": str(Path(args.baseline_dir).resolve()),
            "metrics": {
                "primary": eval_metric,
                "direction": eval_mode,
                **({"threshold_reference": float(args.t0_dev_score)} if getattr(args, "t0_dev_score", None) is not None else {}),
            },
            **(
                {"startpoint_lineage": json.loads(Path(args.startpoint_lineage_json).read_text(encoding="utf-8"))}
                if getattr(args, "startpoint_lineage_json", "") and Path(args.startpoint_lineage_json).is_file()
                else {}
            ),
            "rules": list(args.rule or ["Follow official competition rules and offline Type C contract."]),
        },
        "budget": {
            "deadline_epoch": deadline,
            "model_requests": None,
            "request_bytes": None,
            "max_output_tokens": max_output_tokens,
            "gpu_seconds": gpu_seconds,
        },
        "evaluation": {
            "metric": eval_metric,
            "mode": eval_mode,
            "command": eval_cmd,
            "timeout_seconds": 180,
        },
        "selection": {
            "metric": eval_metric,
            "mode": eval_mode,
            **({"marginal_gain_key": str(args.marginal_gain_key).strip()} if getattr(args, "marginal_gain_key", "") else {}),
            **({"target_sota": float(args.target_sota)} if getattr(args, "target_sota", None) is not None else {}),
            **({"min_gap_closure_ratio": float(min_gap_ratio)} if min_gap_ratio is not None else {}),
        },
        "delivery_validation": {
            "metric": "delivery_valid",
            "mode": "max",
            "command": deliv_cmd,
            "timeout_seconds": 60,
        },
        "mid_submissions": mid_cfg,
        "native": {
            "executor": "codex",
            "codex": str(Path(args.codex_bin).resolve()),
            "codex_auth_file": str(Path(args.codex_auth).resolve()),
            "host_source": str(host_source.resolve()),
            "host_python": _abspath_preserve_venv(args.host_python),
            "python": _abspath_preserve_venv(args.host_python),
            "readonly_paths": readonly_entries,
        },
        "mcp": {
            "required": True,
            "tool_capabilities": caps,
            "binding": mcp_binding,
            "research_service_python": _abspath_preserve_venv(args.agent_python),
            "research_service_pythonpath": str((run_root / ".pythonpath-shim").resolve()),
            "resource_service_python": _abspath_preserve_venv(args.agent_python),
        },
        "u_enabled": False,
        "inheritance": inheritance_cfg,
        **({"zoo_export_path": str(Path(zoo_export_raw).resolve())} if zoo_export_raw else {}),
        **({"next_round_inputs": str(Path(next_inputs_raw).resolve())} if next_inputs_raw else {}),
    }
    if args.host_env_file:
        cfg["mcp"]["host_environment_file"] = str(Path(args.host_env_file).resolve())
    if args.resource_registry:
        cfg["mcp"]["resource_registry"] = str(Path(args.resource_registry).resolve())
    return cfg


def _initialize_competition_tree(args, run_root: Path, tree_path: Path) -> str | None:
    if Path(tree_path).is_symlink():
        raise ValueError(f"Refusing symlink --competition-tree: {tree_path}")
    ka_dir = args.agent_source.resolve() / "integrations" / "kaggle-auto"
    init_env = dict(os.environ)
    init_env["PYTHONPATH"] = f"{ka_dir}:{init_env.get('PYTHONPATH', '')}".rstrip(":")
    sys.path.insert(0, str(ka_dir))
    try:
        from plugins.u_runner import discover_competition_runs
        earlier = discover_competition_runs(args.competition, exclude_runs=[run_root])
    finally:
        sys.path.pop(0)
    if not earlier:
        return f"--auto-init-tree found 0 earlier runs for {args.competition}; continuing without initial tree"
    init_cmd = [
        str(args.agent_python), "-B", str(ka_dir / "u_sys.py"), "run-u",
        "--runs", *[str(r) for r in earlier[-2:]],
        "--tree-path", str(tree_path),
        "--competition", args.competition,
        "--out-dir", str(run_root / "init-tree-u"),
        "--mode", "tree-only",
        "--executor", args.post_round_u_executor,
        "--host-source", str(args.host_source.resolve()),
        "--host-python", _abspath_preserve_venv(args.host_python),
        "--venv-python", _abspath_preserve_venv(args.agent_python),
    ]
    eff_u_auth = str(getattr(args, "post_round_u_auth_mode", "") or "").strip()
    if not eff_u_auth and args.post_round_u_executor == "codex" and getattr(args, "director_auth", "chatgpt") == "chatgpt":
        eff_u_auth = "chatgpt"
    if eff_u_auth:
        init_cmd.extend(["--auth-mode", eff_u_auth])
    if args.post_round_u_model:
        init_cmd.extend(["--model", str(args.post_round_u_model)])
    subprocess.run(init_cmd, env=init_env, check=True)
    return None


def _run_adversarial_split_preflight(args, run_root: Path) -> tuple[dict, list[str]]:
    """Run optional pre-launch adversarial train/test shift check and enforce warn/block gates."""
    train_data = getattr(args, "train_data", None)
    test_data = getattr(args, "test_data", None)
    if not train_data and not test_data:
        return {"ok": True, "status": "skipped_not_configured"}, []
    if not train_data or not test_data:
        raise SystemExit("Both --train-data and --test-data must be provided together for adversarial split check")

    warn_thr = float(getattr(args, "adversarial_warn", 0.75))
    block_thr = float(getattr(args, "adversarial_block", 0.90))
    ack_reason = str(getattr(args, "ack_adversarial_shift", "") or "").strip()
    target_cols = list(getattr(args, "adversarial_target_col", None) or [])
    out_path = run_root / "ADVERSARIAL_CHECK.json"

    has_inproc_deps = False
    try:
        import pandas  # noqa: F401
        try:
            import lightgbm  # noqa: F401
        except ImportError:
            import sklearn.ensemble  # noqa: F401
        has_inproc_deps = True
    except ImportError:
        has_inproc_deps = False

    if has_inproc_deps:
        adv_mod = _load_sibling_module("adversarial_split_check")
        res = adv_mod.run_adversarial_split_check(
            train_data,
            test_data,
            target_cols=target_cols,
            warn_threshold=warn_thr,
            block_threshold=block_thr,
            ack_reason=ack_reason,
            output_path=out_path,
        )
        sub_rc = 2 if res.get("status") == "blocked" else (1 if res.get("status") == "error" else 0)
    else:
        script_path = Path(__file__).resolve().with_name("adversarial_split_check.py")
        py_bin = Path(getattr(args, "host_python", DEFAULT_HOST_PYTHON))
        runner_py = str(py_bin) if py_bin.is_file() else sys.executable
        if out_path.exists():
            out_path.unlink()
        cmd = [
            runner_py,
            "-B",
            str(script_path),
            "--train", str(train_data),
            "--test", str(test_data),
            "--warn-threshold", str(warn_thr),
            "--block-threshold", str(block_thr),
            "--output", str(out_path),
        ]
        for tc in target_cols:
            cmd.extend(["--target-col", str(tc)])
        if ack_reason:
            cmd.extend(["--ack-adversarial-shift", ack_reason])
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=90)
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(f"Adversarial split check subprocess timed out after 90s: {exc}") from exc
        sub_rc = proc.returncode
        if not out_path.is_file():
            raise RuntimeError(
                f"Adversarial split check failed to produce {out_path} (rc={sub_rc}): "
                f"{(proc.stderr or proc.stdout).strip()[:400]}"
            )
        try:
            res = json.loads(out_path.read_text(encoding="utf-8"))
        except ValueError as exc:
            raise RuntimeError(f"Adversarial split check wrote malformed JSON at {out_path} (rc={sub_rc})") from exc
        if not isinstance(res, dict):
            raise RuntimeError(f"Adversarial split check wrote non-object JSON at {out_path} (rc={sub_rc})")

    res["output_path"] = str(out_path)
    status = str(res.get("status") or "")
    valid_non_error_statuses = {
        "ok",
        "warning",
        "blocked",
        "acknowledged",
        "skipped_unsupported_modality",
        "skipped_no_shared_features",
        "skipped_insufficient_rows",
        "timeout",
    }
    if (
        status == "error"
        or status not in valid_non_error_statuses
        or sub_rc not in (0, 2)
        or (sub_rc == 2 and status != "blocked")
    ):
        raise RuntimeError(
            f"Adversarial split check failed (status={status!r}, rc={sub_rc}, "
            f"reason={res.get('reason')!r}, report={out_path})"
        )
    top_cols = ", ".join(res.get("top_columns") or []) or "(none)"
    auc = res.get("auc")
    warnings_out: list[str] = []
    if status == "blocked":
        raise RuntimeError(
            f"Adversarial train/test shift check BLOCKED launch: ROC-AUC={auc} >= {block_thr} "
            f"(top columns: {top_cols}; report: {out_path}). "
            "Verify your validation split and pass --ack-adversarial-shift '<reason>' to proceed."
        )
    if status == "acknowledged":
        warnings_out.append(
            f"Adversarial train/test shift ROC-AUC={auc} >= {block_thr} (top columns: {top_cols}) "
            f"acknowledged via --ack-adversarial-shift: {ack_reason}"
        )
    elif status == "warning":
        warnings_out.append(
            f"Adversarial train/test shift warning: ROC-AUC={auc} >= {warn_thr} "
            f"(top columns: {top_cols}; report: {out_path})"
        )
    elif status == "timeout":
        warnings_out.append(f"Adversarial train/test shift check timed out (report: {out_path})")
    return res, warnings_out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    u_modes = ("auto", "off", "tree-only", "full")
    ap.add_argument("--spec", type=Path, default=None, help="Optional JSON file supplying CLI arguments")
    ap.add_argument("--competition", default="")
    ap.add_argument("--run-dir", type=Path, default=None)
    ap.add_argument("--baseline-dir", type=Path, default=None)
    ap.add_argument("--allow-binary-startpoint", action="store_true", help="Allow binary/prediction-only baseline startpoint without runnable source code")
    ap.add_argument("--probe-imports", action="append", default=[], help="Comma-separated Python module names to verify on remote GPU host during preflight (e.g. gin,matplotlib)")
    ap.add_argument("--goal-md", type=Path, default=None)
    ap.add_argument("--discussions-brief", default="", help="Optional DISCUSSIONS_BRIEF.md path to inline at Turn 0")
    ap.add_argument("--residual-diagnosis", default="", help="Optional RESIDUAL_DIAGNOSIS.md path to inline at Turn 0")
    ap.add_argument("--competition-tree", default="", help="Competition-specific trajectory tree (<SLUG>_TREE.md) mounted as RESIDUAL_DIAGNOSIS.md and auto-updated on closeout")
    ap.add_argument("--auto-init-tree", action="store_true", help="When --competition-tree does not exist yet, auto-compile it from discovered earlier runs before launch")
    ap.add_argument("--post-round-u-mode", choices=u_modes, default="auto", help="Post-round native U hook mode ('auto' => 'full' when --competition-tree is set, else 'off')")
    ap.add_argument("--post-round-u-out", default="", help="Output directory for post-round native U hook (default: <run-dir>/post-round-u)")
    ap.add_argument("--post-round-u-siblings", nargs="*", default=[], help="Sibling arm run directories in the same round for idempotent multi-arm closeout trigger")
    ap.add_argument("--post-round-u-executor", choices=("codex", "claude"), default="codex", help="Native executor for post-round U runner")
    ap.add_argument("--post-round-u-model", default="", help="Optional model override for post-round U runner")
    ap.add_argument("--post-round-u-auth-mode", choices=("", "chatgpt", "gateway"), default="", help="Optional auth mode for post-round U runner (defaults to chatgpt when director-auth=chatgpt and executor=codex)")
    ap.add_argument("--post-round-u-proposal-id", default="", help="Optional stable proposal ID for post-round U runner")
    ap.add_argument("--zoo-export-path", default="", help="Optional model zoo export directory for closeout candidate export")
    ap.add_argument("--next-round-inputs", default="", help="Optional explicit next-round inputs path (reported factually in INHERITANCE)")
    ap.add_argument("--systemd-unit-path", default="", help="Optional path to render a systemd user unit (with TimeoutStopSec=1800 and ExecStopPost)")
    ap.add_argument("--t0-dev-score", type=float, default=None, help="Optional verified local dev score for T0 (stored as task.metrics.threshold_reference)")
    ap.add_argument("--startpoint-lineage-json", default="", help="Optional JSON file describing historical_anchor vs runnable_code_parent")
    ap.add_argument("--deanchor-startpoint", default="", help="Optional cold-start startpoint directory for deanchor=true tasks")
    ap.add_argument("--marginal-gain-key", default="", help="Optional evaluation result key measuring positive marginal gain over anchor/ensemble floor")
    ap.add_argument("--target-sota", type=float, default=None, help="Optional reference SOTA score (e.g. LB #1) for principle-collapse gap closure tracking")
    ap.add_argument("--min-gap-closure-ratio", type=float, default=None, help="Optional minimum remaining-gap closure ratio to reset anchor_no_gain_streak (default 0.01)")
    ap.add_argument("--no-director-session-reuse", dest="director_session_reuse", action="store_false", default=True, help="Disable native Director session reuse")
    ap.add_argument("--metric", default="dev_score")
    ap.add_argument("--mode", choices=("max", "min"), default="max")
    ap.add_argument("--submission-filename", default="submission.csv")
    ap.add_argument("--forbid-pattern", action="append", default=[])
    ap.add_argument("--train-data", type=Path, default=None, help="Optional train table/dir for pre-launch adversarial train/test shift check")
    ap.add_argument("--test-data", type=Path, default=None, help="Optional test table/dir for pre-launch adversarial train/test shift check")
    ap.add_argument("--adversarial-target-col", action="append", default=[], help="Optional target column(s) to exclude from adversarial split check")
    ap.add_argument("--adversarial-warn", type=float, default=0.75, help="Adversarial train/test ROC-AUC warning threshold (default 0.75)")
    ap.add_argument("--adversarial-block", type=float, default=0.90, help="Adversarial train/test ROC-AUC block threshold (default 0.90)")
    ap.add_argument("--ack-adversarial-shift", default="", help="Human confirmation reason to bypass >=block adversarial shift gate")
    ap.add_argument("--require-sota-sources", action="store_true", help="Enforce Type C delivery retains startpoint upstream sources and GPU flag")
    ap.add_argument("--readonly-path", action="append", default=[])
    ap.add_argument(
        "--anchor-readonly-path",
        action="append",
        default=[],
        help="Read-only path tagged anchor=true (automatically hidden on deanchor=true cold-start islands)",
    )
    ap.add_argument("--forbidden-symlink-root", action="append", default=[])
    ap.add_argument("--rule", action="append", default=[])
    ap.add_argument("--score-command", nargs="+")
    ap.add_argument(
        "--score-probe-candidate",
        type=Path,
        default=None,
        help="Optional candidate path to smoke-test custom --score-command against Host valid=true contract on CPU",
    )
    ap.add_argument("--gpu-host", default="", help="Single-host dynamic GPU pool target (e.g. gpu52, gpu03, gpu16, gpu81; auto-generates indices=null policy)")
    ap.add_argument("--exclude-gpu-index", type=int, action="append", default=[], help="Optional GPU index to exclude when using --gpu-host")
    ap.add_argument("--gpu-sched-state", type=Path, default=DEFAULT_GLOBAL_GPU_SCHED_STATE, help=f"Shared global GPU scheduler lease file (default {DEFAULT_GLOBAL_GPU_SCHED_STATE})")
    ap.add_argument("--gpu-pool-policy", default="")
    ap.add_argument("--runtime-preset", choices=("auto", "local", "legacy"), default=None, help="Remote GPU runtime preset: auto (prefer /mnt/zt/local/runtimes with 14d legacy fallback), local, or legacy")
    ap.add_argument("--gpu-runtime-template", type=Path, default=DEFAULT_GPU_RUNTIME_TEMPLATE, help="Template directory supplying gpu52_job.py and namespace.py for remote GPU pools")
    ap.add_argument("--gpu-mib", type=int, default=75000)
    ap.add_argument("--host-env-file", default="")
    ap.add_argument("--resource-registry", default="")
    ap.add_argument("--p-path", default="")
    ap.add_argument("--m-path", default="")
    ap.add_argument("--blank-m", action="store_true", help="Start with an empty memory instead of default memory/competition")
    ap.add_argument("--prior-art-skill", default="", help=f"Path to comp-prior-art-evolution skill dir (default {DEFAULT_PRIOR_ART_SKILL})")
    ap.add_argument("--no-prior-art-skill", action="store_true", help="Disable auto-mounting comp-prior-art-evolution into staged-p/skills/")
    ap.add_argument("--prior-art-brief", default="", help="Optional pre-generated prior-art Markdown brief to inline as PRIOR_FINDINGS_prior_art.md")
    ap.add_argument("--prior-art-query", default="", help="Optional query override for auto pre-launch prior_art_search.py")
    ap.add_argument("--prior-art-keywords", nargs="+", default=[], help="Optional keywords for auto pre-launch prior_art_search.py")
    ap.add_argument("--prior-art-metric", default="", help="Optional metric hint for auto pre-launch prior_art_search.py")
    ap.add_argument("--no-auto-prior-art", action="store_true", help="Skip auto-generating PRIOR_FINDINGS_prior_art.md at launch")
    ap.add_argument("--public-kernels-brief", default="", help="Optional pre-generated live public kernels Markdown brief to inline as PRIOR_FINDINGS_public_kernels.md")
    ap.add_argument("--no-public-kernels-scout", action="store_true", help="Skip live Kaggle public kernel scan across score/votes/dateRun at launch")
    ap.add_argument("--t0-public-score", type=float, default=None)
    ap.add_argument("--public-sota-score", type=float, default=None, help="Optional verified public open-source SOTA LB score (kept separate from our --t0-public-score)")
    ap.add_argument("--public-sota-ref", default="", help="Optional Kaggle slug / reference for --public-sota-score")
    ap.add_argument("--hours", type=float, default=6.0)
    ap.add_argument("--anchor-epoch", type=float, default=None, help="Optional shared UTC epoch anchor so multi-arm waves share identical deadline_epoch")
    ap.add_argument("--max-executors", type=int, default=2)
    ap.add_argument("--reserve-final", type=int, default=1)
    ap.add_argument("--mid-cap", type=int, default=None, help="Optional per-run MID cap (omit to follow live quota/pool policy)")
    ap.add_argument("--mid-prefix", default="", help="Optional unique MID submission prefix (e.g. zzt-climx-r1) to isolate submissions/slugs")
    ap.add_argument("--model-name", default="gpt-6.2-astra", help="Director model (Codex chatgpt subscription or gateway)")
    ap.add_argument("--director-auth", choices=("chatgpt", "gateway"), default="chatgpt", help="Director auth mode (use gateway for full-DS runs)")
    ap.add_argument("--director-reasoning-effort", default="high", help="Director reasoning effort (default high)")
    ap.add_argument("--worker-model", default="deepseek-v4.1-flash-1017", help="Default Worker/Executor model (API gateway)")
    ap.add_argument("--standard-worker-model", default="", help="Executor standard-tier model (defaults to --worker-model)")
    ap.add_argument("--standard-worker-auth", choices=("", "gateway", "chatgpt"), default="", help="Auth mode for standard tier (default gateway)")
    ap.add_argument("--standard-reasoning-effort", default="", help="Reasoning effort for standard tier (default max)")
    ap.add_argument("--standard-max-output-tokens", type=int, default=None, help="Optional per-tier output cap for standard tier")
    ap.add_argument("--frontier-worker-model", default="", help="Executor frontier-tier model (distinct stronger model when set)")
    ap.add_argument("--frontier-worker-auth", choices=("", "gateway", "chatgpt"), default="", help="Auth mode for frontier tier (defaults to standard auth)")
    ap.add_argument("--frontier-reasoning-effort", default="", help="Reasoning effort for frontier tier (defaults to standard effort)")
    ap.add_argument("--frontier-max-output-tokens", type=int, default=None, help="Optional per-tier output cap for frontier tier")
    ap.add_argument("--frontier-fallback-model", default="", help="Gateway fallback model when frontier tier uses chatgpt auth")
    ap.add_argument("--max-output-tokens", type=int, default=None, help=f"Run-level per-turn max_output_tokens ceiling (default {DEFAULT_MAX_OUTPUT_TOKENS})")
    ap.add_argument("--fallback-model", default="gpt-6.2-astra", help="Director gateway fallback model when subscription cools down")
    ap.add_argument("--authorization-ref", type=Path, default=DEFAULT_AUTH_REF)
    ap.add_argument("--codex-bin", type=Path, default=DEFAULT_CODEX_BIN)
    ap.add_argument("--codex-auth", type=Path, default=DEFAULT_CODEX_AUTH)
    ap.add_argument("--host-source", type=Path, default=DEFAULT_HOST_SOURCE)
    ap.add_argument("--agent-source", type=Path, default=DEFAULT_AGENT_SOURCE)
    ap.add_argument("--host-python", type=Path, default=DEFAULT_HOST_PYTHON)
    ap.add_argument("--agent-python", type=Path, default=DEFAULT_AGENT_PYTHON)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--offline-dry-run", action="store_true")
    values = vars(ap.parse_args([]))
    # Existing attributes prevent argparse from inserting defaults into this namespace.
    cli = ap.parse_args(argv, namespace=argparse.Namespace(**dict.fromkeys(values)))
    explicit = {key: value for key, value in vars(cli).items() if value is not None}
    if cli.spec:
        spec_data = json.loads(cli.spec.read_text(encoding="utf-8"))
        for key, value in spec_data.items():
            attr = key.replace("-", "_")
            if attr not in values or attr in explicit:
                continue
            if isinstance(values[attr], Path) or attr in ("run_dir", "baseline_dir", "goal_md", "score_probe_candidate", "train_data", "test_data"):
                value = Path(value) if value else None
            values[attr] = value
    args = argparse.Namespace(**(values | explicit))
    dry_run = args.dry_run or args.offline_dry_run
    raw_u_mode = args.post_round_u_mode or "auto"
    if raw_u_mode not in u_modes:
        ap.error(f"invalid post-round U mode {raw_u_mode!r}")

    for req_field in ("competition", "run_dir", "baseline_dir", "goal_md"):
        if not getattr(args, req_field):
            raise SystemExit(f"Missing required argument --{req_field.replace('_', '-')}")

    if not args.goal_md.is_file():
        raise SystemExit(f"Missing GOAL.md: {args.goal_md}")
    goal_bytes = args.goal_md.stat().st_size
    if goal_bytes > 2048:
        print(f"WARNING: GOAL.md is {goal_bytes} bytes (>2048 B soft cap)", file=sys.stderr)

    comp_tree_str = str(getattr(args, "competition_tree", "") or "").strip()
    if comp_tree_str and Path(comp_tree_str).expanduser().is_symlink():
        raise SystemExit(f"Refusing symlink --competition-tree: {comp_tree_str}")
    run_root = args.run_dir.resolve()
    run_root.mkdir(parents=True, exist_ok=True)
    comp_tree_p = Path(comp_tree_str).expanduser().resolve() if comp_tree_str else None
    if comp_tree_p is not None and not comp_tree_p.is_file() and not args.auto_init_tree:
        raise SystemExit(f"Missing --competition-tree file: {comp_tree_p} (pass --auto-init-tree to compile from earlier runs)")
    if args.gpu_host and not args.gpu_pool_policy:
        args.gpu_pool_policy = str(build_dynamic_gpu_pool_policy(run_root, args.gpu_host, args.exclude_gpu_index))
    checks = _preflight_four_point(args, args.host_source)
    adv_warnings: list[str] = []
    if getattr(args, "train_data", None) or getattr(args, "test_data", None):
        adv_res, adv_warnings = _run_adversarial_split_preflight(args, run_root)
        checks["adversarial_split_check"] = adv_res
    g16_local_paths: list[str | Path] = [run_root, *args.readonly_path, *args.anchor_readonly_path]
    if any(str(p).startswith("/mnt/") for p in g16_local_paths) or Path("/mnt/zt").exists() or Path("/mnt/disk3").exists():
        checks["gpu16_local_anchors"] = competition_preflight.validate_gpu16_local_anchors(
            g16_local_paths,
            require_zt_binds=Path("/mnt/zt").exists(),
            require_disk3=Path("/mnt/disk3").exists(),
        )
    competition_preflight.DEFAULT_GPU52_BASE_MOUNTS = _resolve_gpu52_base_mounts(
        _RAW_GPU52_BASE_MOUNTS, competition=args.competition
    )
    competition_preflight.LEGACY_GPU52_BASE_MOUNTS = _resolve_gpu52_base_mounts(
        _RAW_LEGACY_GPU52_BASE_MOUNTS, competition=args.competition
    )
    probe_kwargs = {
        "offline_dry_run": bool(args.offline_dry_run),
        "host_source": args.host_source,
        "probe_imports": list(getattr(args, "probe_imports", []) or []),
    }
    if getattr(args, "runtime_preset", None):
        probe_kwargs["runtime_preset"] = args.runtime_preset
    checks["gpu_runtime_probe"] = _ensure_gpu_runtime_and_probe(
        run_root,
        args.gpu_pool_policy,
        list(dict.fromkeys(args.readonly_path)),
        args.gpu_runtime_template,
        **probe_kwargs,
    )
    if args.anchor_readonly_path:
        checks["gpu_anchor_probe"] = _probe_remote_anchor_readonly_paths(
            args.gpu_pool_policy,
            list(dict.fromkeys(args.anchor_readonly_path)),
            offline_dry_run=bool(args.offline_dry_run),
        )
    shim_root = _ensure_worktree_shim(run_root, args.agent_source)
    generated_host_env: dict[str, str] = {}
    if args.host_env_file or (int(args.gpu_mib) > 0 and args.gpu_pool_policy):
        isolated_env = sanitize_host_env_for_run(
            Path(args.host_env_file) if args.host_env_file else None,
            run_root,
            shim_root=shim_root,
            gpu_pool_policy=args.gpu_pool_policy,
            gpu_sched_state=args.gpu_sched_state,
        )
        args.host_env_file = str(isolated_env)
        generated_host_env = json.loads(isolated_env.read_text(encoding="utf-8"))
    cfg = build_config(args, args.host_source, args.agent_source, run_root)
    if args.score_command:
        checks["score_command_contract"] = _preflight_score_command_contract(
            cfg, probe_candidate=getattr(args, "score_probe_candidate", None)
        )
    live_q = checks.get("kaggle_quota") if isinstance(checks.get("kaggle_quota"), dict) else {}
    if live_q.get("is_kernels_only") is False:
        cfg["mid_submissions"]["is_kernels_only"] = False
    config_warnings = [*adv_warnings, *detect_config_warnings(cfg)]
    if (
        args.mid_cap is not None
        and float(args.hours) >= 6.0
        and int(live_q.get("available_for_mid", 0) or 0) >= 15
        and int(args.mid_cap) < int(float(args.hours))
    ):
        config_warnings.append(
            f"mid_cap={args.mid_cap} is tight for a {args.hours}h sprint with available_for_mid={live_q.get('available_for_mid')} (risk of early post-MID idle)."
        )
    for w in config_warnings:
        print(f"WARNING: {w}", file=sys.stderr)
    if not comp_tree_str and not getattr(args, "residual_diagnosis", "") and not args.offline_dry_run:
        try:
            ka_dir = args.agent_source.resolve() / "integrations" / "kaggle-auto"
            if str(ka_dir) not in sys.path:
                sys.path.insert(0, str(ka_dir))
            from plugins.u_runner import discover_competition_runs as _disc_runs

            prior_runs = _disc_runs(args.competition, exclude_runs=[run_root])
            if prior_runs:
                warn_msg = (
                    f"Found {len(prior_runs)} earlier run(s) for '{args.competition}' but no --competition-tree was mounted. "
                    "Pass --competition-tree <path> --auto-init-tree to carry forward full historical lineage."
                )
                config_warnings.append(warn_msg)
                print(f"WARNING: {warn_msg}", file=sys.stderr)
        except Exception:
            pass
    cfg_path = run_root / "LAUNCH_CONFIG.json"
    cfg_path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    checks["host_preflight_and_director_validate"] = _run_preflight_and_director_validate(
        cfg, cfg_path, args.host_source, shim_root, run_root
    )
    if comp_tree_p is not None and not comp_tree_p.is_file():
        if dry_run:
            warning = f"Would compile competition tree at {comp_tree_p} after preflight for a live launch."
        else:
            warning = _initialize_competition_tree(args, run_root, comp_tree_p)
            if warning is None:
                # Bind a fresh research deadline after the preparatory U turn.
                cfg["budget"]["deadline_epoch"] = time.time() + float(args.hours) * 3600.0
                cfg_path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
                checks["host_preflight_and_director_validate"] = _run_preflight_and_director_validate(
                    cfg, cfg_path, args.host_source, shim_root, run_root
                )
        if warning:
            config_warnings.append(warning)
            print(f"WARNING: {warning}", file=sys.stderr)
    if comp_tree_p is not None and comp_tree_p.is_file() and comp_tree_p.stat().st_size > 8192:
        print(f"WARNING: competition tree {comp_tree_p} is {comp_tree_p.stat().st_size} B (>8192 B cap)", file=sys.stderr)

    gateway_urls = [
        str(m.get("base_url") or "")
        for m in (cfg.get("model"), cfg.get("director_model"), *(cfg.get("executor_tiers") or {}).values())
        if isinstance(m, dict) and m.get("base_url")
    ]
    prefers_local_primary = any(
        any(h in u for h in ("127.0.0.1", "localhost", "[::1]")) for u in gateway_urls
    ) or not gateway_urls
    env_lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        *competition_preflight.render_secret_loader_bash("rsi-lab-kaggle-provider.env", env_var="RSI_KAGGLE_PROVIDER_ENV"),
        'if [ -z "${KAGGLE_AUTO_LOCAL_API_KEY:-}" ] && [ -f "$HOME/.config/phanthy-local-api/api-key" ]; then',
        '  export KAGGLE_AUTO_LOCAL_API_KEY="$(cat "$HOME/.config/phanthy-local-api/api-key")"',
        'fi',
        'if [ -z "${KAGGLE_AUTO_REMOTE_API_KEY:-}" ] && [ -n "${KAGGLE_PHANROUTER_API_KEY:-}" ]; then',
        '  export KAGGLE_AUTO_REMOTE_API_KEY="${KAGGLE_PHANROUTER_API_KEY}"',
        'fi',
        'if [ -z "${KAGGLE_AUTO_API_KEY:-}" ]; then',
        *(
            [
                '  if [ -n "${KAGGLE_AUTO_LOCAL_API_KEY:-}" ]; then',
                '    export KAGGLE_AUTO_API_KEY="${KAGGLE_AUTO_LOCAL_API_KEY}"',
                '  elif [ -n "${KAGGLE_AUTO_REMOTE_API_KEY:-}" ]; then',
                '    export KAGGLE_AUTO_API_KEY="${KAGGLE_AUTO_REMOTE_API_KEY}"',
                '  fi',
            ]
            if prefers_local_primary
            else [
                '  if [ -n "${KAGGLE_AUTO_REMOTE_API_KEY:-}" ]; then',
                '    export KAGGLE_AUTO_API_KEY="${KAGGLE_AUTO_REMOTE_API_KEY}"',
                '  elif [ -n "${KAGGLE_AUTO_LOCAL_API_KEY:-}" ]; then',
                '    export KAGGLE_AUTO_API_KEY="${KAGGLE_AUTO_LOCAL_API_KEY}"',
                '  fi',
            ]
        ),
        'fi',
        'if [ -z "${KAGGLE_AUTO_FALLBACK_API_KEY:-}" ]; then',
        '  if [ -n "${KAGGLE_AUTO_REMOTE_API_KEY:-}" ]; then',
        '    export KAGGLE_AUTO_FALLBACK_API_KEY="${KAGGLE_AUTO_REMOTE_API_KEY}"',
        '  elif [ -n "${KAGGLE_AUTO_API_KEY:-}" ]; then',
        '    export KAGGLE_AUTO_FALLBACK_API_KEY="${KAGGLE_AUTO_API_KEY}"',
        '  fi',
        'fi',
        'export NO_PROXY="${NO_PROXY:-localhost,127.0.0.1,172.28.4.16,172.28.4.52,172.28.4.3,172.28.4.81,cloud.phanthy.com,.phanthy.com}"',
        'export no_proxy="$NO_PROXY"',
        'export RSI_SEARCH_PROVIDER_FILE="${RSI_SEARCH_PROVIDER_FILE:-$HOME/.config/rsi/search-provider.env}"',
        f'export PYTHONPATH="{shim_root}:{args.agent_source / "integrations/kaggle-auto"}:{args.host_source / "src"}"',
        'export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"',
    ]
    if args.gpu_pool_policy:
        env_lines.append(f'export RSI_GPU_POOL_POLICY="{Path(args.gpu_pool_policy).resolve()}"')
        env_lines.append(f'export GPU_SCHED_STATE="{Path(args.gpu_sched_state).resolve()}"')
    for sched_key in (
        "RSI_GPU_SCAN_HOSTS",
        "RSI_GPU_REMOTE_POOLS",
        "RSI_GPU_REMOTE_LABEL",
        "RSI_GPU_REMOTE_HOST",
        "RSI_REMOTE_BASE",
        "RSI_REMOTE_LOCAL_BASE",
        "RSI_GPU_SHARED_WORKSPACE",
        "RSI_GPU_EVIDENCE_ROOT",
    ):
        val = generated_host_env.get(sched_key)
        if isinstance(val, str) and val:
            env_lines.append(f"export {sched_key}={shlex.quote(val)}")
    env_lines.append(
        f'exec "{args.agent_python}" -B -m rsi_agent.director '
        f'--config "{cfg_path}" --run-dir "{run_root / "run"}"'
    )
    runner = run_root / "run_director.sh"
    runner.write_text("\n".join(env_lines) + "\n", encoding="utf-8")
    os.chmod(runner, 0o755)

    # Optional self-hosted post-round native U closeout hook (`run_post_round_u.sh` -> systemd `ExecStopPost=-...`)
    eff_u_mode = ("full" if comp_tree_str else "off") if raw_u_mode == "auto" else raw_u_mode
    post_u_meta: dict | None = None
    if eff_u_mode != "off":
        u_out_dir = Path(args.post_round_u_out).resolve() if getattr(args, "post_round_u_out", "") else (run_root / "post-round-u")
        all_round_runs = [str(run_root)]
        for sib in (getattr(args, "post_round_u_siblings", None) or []):
            sib_abs = str(Path(sib).resolve())
            if sib_abs not in all_round_runs:
                all_round_runs.append(sib_abs)
        u_exec = str(getattr(args, "post_round_u_executor", "codex") or "codex")
        u_auth = str(getattr(args, "post_round_u_auth_mode", "") or "").strip()
        if not u_auth and u_exec == "codex" and getattr(args, "director_auth", "chatgpt") == "chatgpt":
            u_auth = "chatgpt"
        agent_py_abs = _abspath_preserve_venv(args.agent_python)
        host_py_abs = _abspath_preserve_venv(args.host_python)
        u_cli = [
            shlex.quote(agent_py_abs), "-B",
            shlex.quote(str(args.agent_source.resolve() / "integrations/kaggle-auto/u_sys.py")),
            "post-round-hook",
            "--round-runs", *[shlex.quote(r) for r in all_round_runs],
            "--out-dir", shlex.quote(str(u_out_dir)),
            "--mode", shlex.quote(eff_u_mode),
            "--competition", shlex.quote(args.competition),
            "--executor", shlex.quote(u_exec),
            "--host-source", shlex.quote(str(args.host_source.resolve())),
            "--host-python", shlex.quote(host_py_abs),
            "--venv-python", shlex.quote(agent_py_abs),
        ]
        if u_auth:
            u_cli.extend(["--auth-mode", shlex.quote(u_auth)])
        if getattr(args, "post_round_u_proposal_id", ""):
            u_cli.extend(["--proposal-id", shlex.quote(str(args.post_round_u_proposal_id))])
        if comp_tree_str:
            u_cli.extend(["--tree-path", shlex.quote(str(Path(comp_tree_str).resolve()))])
        if getattr(args, "post_round_u_model", ""):
            u_cli.extend(["--model", shlex.quote(str(args.post_round_u_model))])
        if args.gpu_sched_state:
            u_cli.extend(["--sched-files", shlex.quote(str(Path(args.gpu_sched_state).resolve()))])
        post_u_lines = [
            "#!/usr/bin/env bash",
            "set -euo pipefail",
            *competition_preflight.render_secret_loader_bash("rsi-lab-kaggle-provider.env", env_var="RSI_KAGGLE_PROVIDER_ENV"),
            'export HTTP_PROXY="${HTTP_PROXY:-http://127.0.0.1:17891}"',
            'export HTTPS_PROXY="${HTTPS_PROXY:-http://127.0.0.1:17891}"',
            'export NO_PROXY="${NO_PROXY:-localhost,127.0.0.1,172.28.4.16,172.28.4.52,172.28.4.3,172.28.4.81,cloud.phanthy.com,.phanthy.com}"',
            'export no_proxy="$NO_PROXY"',
            f'export PYTHONPATH="{shim_root}:{args.agent_source.resolve() / "integrations/kaggle-auto"}:{args.host_source.resolve() / "src"}"',
            "exec " + " ".join(u_cli),
        ]
        post_u_sh = run_root / "run_post_round_u.sh"
        post_u_sh.write_text("\n".join(post_u_lines) + "\n", encoding="utf-8")
        os.chmod(post_u_sh, 0o755)
        post_u_meta = {
            "mode": eff_u_mode,
            "auth_mode": u_auth or None,
            "venv_python": agent_py_abs,
            "tree_path": str(Path(comp_tree_str).resolve()) if comp_tree_str else None,
            "round_runs": all_round_runs,
            "out_dir": str(u_out_dir),
            "hook_script": str(post_u_sh),
            "systemd_timeout_stop_sec": 1800,
            "systemd_exec_stop_post": f"ExecStopPost=-{post_u_sh}",
        }

    systemd_unit_raw = str(getattr(args, "systemd_unit_path", "") or "").strip()
    if systemd_unit_raw:
        unit_p = Path(systemd_unit_raw).expanduser()
        unit_p.parent.mkdir(parents=True, exist_ok=True)
        unit_p.write_text(
            render_systemd_unit(
                description=f"RSI Competition Run ({args.competition} / {run_root.name})",
                run_root=run_root,
                runner_script=runner,
                post_u_script=Path(post_u_meta["hook_script"]) if post_u_meta else None,
                timeout_stop_sec=1800,
            ),
            encoding="utf-8",
        )
        if post_u_meta is not None:
            post_u_meta["systemd_unit_path"] = str(unit_p)

    ro_list = cfg.get("native", {}).get("readonly_paths") or []
    ro_sources = {
        (item.get("source") if isinstance(item, dict) else item)
        for item in ro_list
    }
    anchor_ro_count = sum(1 for item in ro_list if isinstance(item, dict) and item.get("anchor"))
    summary = {
        "status": "dry_run_ready" if dry_run else "staged",
        "competition": args.competition,
        "config_path": str(cfg_path),
        "runner_path": str(runner),
        "post_round_u": post_u_meta,
        "worktree_shim": str(shim_root / "rsi_agent"),
        "goal_bytes": goal_bytes,
        "paradigm_break": {
            "p_version": cfg["inputs"]["p_version"],
            "director_session_reuse": cfg["director_session_reuse"],
            "target_sota": cfg["selection"].get("target_sota"),
            "min_gap_closure_ratio": cfg["selection"].get("min_gap_closure_ratio"),
            "marginal_gain_key": cfg["selection"].get("marginal_gain_key"),
            "discussions_brief": cfg["inputs"].get("discussions_brief"),
            "residual_diagnosis": cfg["inputs"].get("residual_diagnosis"),
            "deanchor_startpoint": cfg["inputs"].get("deanchor_startpoint") or "auto_cold_start",
            "anchor_readonly_paths": anchor_ro_count,
        },
        "prior_art": {
            "skill_mounted": (Path(cfg["inputs"]["p_path"]) / "skills" / "comp-prior-art-evolution" / "SKILL.md").is_file(),
            "brief_path": str(run_root / "prior-art" / "PRIOR_FINDINGS_prior_art.md") if (run_root / "prior-art" / "PRIOR_FINDINGS_prior_art.md").is_file() else None,
            "public_kernels_brief_path": str(run_root / "prior-art" / "PRIOR_FINDINGS_public_kernels.md") if (run_root / "prior-art" / "PRIOR_FINDINGS_public_kernels.md").is_file() else None,
            "public_sota_score": (cfg.get("mid_submissions") or {}).get("public_sota_score"),
            "public_sota_ref": (cfg.get("mid_submissions") or {}).get("public_sota_ref"),
            "corpus_readonly": str(DEFAULT_PRIZE_CORPUS_DIR.resolve()) in ro_sources,
        },
        "max_output_tokens": cfg["budget"]["max_output_tokens"],
        "executor_tiers": {
            k: {
                "name": v.get("name"),
                "auth_mode": v.get("auth_mode"),
                "reasoning_effort": v.get("reasoning_effort"),
                "max_output_tokens": v.get("max_output_tokens", cfg["budget"]["max_output_tokens"]),
            }
            for k, v in (cfg.get("executor_tiers") or {}).items()
        },
        "warnings": config_warnings,
        "preflight": checks,
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
