"""Safe I/O, fingerprints, host preflight, post-run hooks, and atomic CRUD persistence."""

from __future__ import annotations

import contextlib, copy, fcntl, hashlib, json, os, re, shutil, stat, subprocess, tempfile, urllib.request, uuid
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

try:
    import yaml  # type: ignore
except ImportError:
    yaml = None  # type: ignore

from board.config import _normalize_skills_dir, atomic_write_json_secure as _atomic_write_json, parse_iso_epoch as _parse_iso_utc, read_regular_json_dict as _read_json_safe
from board.launcher.schema import _DR_PROVIDER_ALIASES, _DR_PROVIDERS, _KAGGLE_MAIN_ACCOUNT, _PARAM_BY_KEY, _build_darvin_judge_extra_argv, _redact_secrets, astra63

_IMAGE_ID_RE = re.compile(r"^sha256:[A-Za-z0-9]{4,}$")
_GW_KEY_VARS = frozenset({"RSI_MODEL_API_KEY", "KAGGLE_PHANROUTER_API_KEY", "PHANROUTER_API_KEY", "OPENAI_API_KEY"})
_SEARCH_KEY_VARS, _VIEW_PRESETS = frozenset({"TAVILY_API_KEY", "SERPER_API_KEY"}), frozenset({"essential", "standard", "all", "custom", "saved"})


_is_valid_image_id = lambda raw: isinstance(raw, str) and bool(_IMAGE_ID_RE.match(raw.strip()))
_systemd_quote = lambda value: '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'
_file_fingerprint = lambda path: _input_fingerprint(path, allow_dir=False)
_natural_sort_key = lambda text: tuple((0, int(p)) if p.isdigit() else (1, p.lower()) for p in re.split(r"(\d+)", str(text or "")))
_slugify_unit = lambda raw: re.sub(r"[^A-Za-z0-9_.-]+", "-", str(raw or "").strip()).strip("-")[:80] or "run"
_host_pf_error = lambda err: {"ok": False, "errors": [err], "warnings": [], "checks": []}
def _host_profile_payload(profile: Dict[str, Any], *, supports_pool_routing: bool = True) -> Dict[str, Any]:
    pay = {k: v for k, v in profile.items() if not str(k).startswith("_")}
    if not supports_pool_routing:
        pay.pop("pool_routing", None)
        if isinstance(mr := pay.get("model_routing"), dict) and mr.get("subagent_upstream") == "pool_routing":
            pay["model_routing"] = {**mr, "subagent_upstream": "gateway"}
    if pay.get("line") == "darvin":
        pay.pop("network", None)
        if not (pay.get("batch_llm") or {}).get("enabled"):
            pay.pop("batch_llm", None)
    return pay


@contextlib.contextmanager
def _flock_path(path: Optional[Path]) -> Iterator[None]:
    if path is None:
        yield
        return
    lf = path.parent / f".{path.name}.lock"
    lf.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(lf), os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        with contextlib.suppress(OSError):
            fcntl.flock(fd, fcntl.LOCK_UN)
            os.close(fd)


def _read_yaml_safe(path: Path) -> Optional[Dict[str, Any]]:
    if yaml is not None and path and path.is_file() and not path.is_symlink():
        with contextlib.suppress(Exception):
            return doc if isinstance(doc := yaml.safe_load(path.read_text(encoding="utf-8", errors="replace")), dict) else None
    return None


def _safe_resolve_under(raw_path: Any, allowed_roots: Sequence[Path], *, expect: str = "any", allow_missing_leaf: bool = False, allow_dot_segments: bool = False) -> Optional[Path]:
    _ = allow_dot_segments
    if raw_path:
        with contextlib.suppress(OSError):
            if not (p := Path(str(raw_path)).expanduser()).is_symlink():
                res = p.resolve()
                if any(res == r.resolve() or res.is_relative_to(r.resolve()) for r in allowed_roots if r) and (allow_missing_leaf or not ((expect == "file" and not res.is_file()) or (expect == "dir" and not res.is_dir()))):
                    return res
    return None


def _resolve_snapshot_script_under_run(snapshot_path: Any, *, run_dir: Path, allowed_roots: Sequence[Path] = ()) -> Optional[Tuple[Path, Path]]:
    if (sdir := _safe_resolve_under(snapshot_path, [run_dir], expect="dir")) is None or (allowed_roots and not any(sdir.is_relative_to(r.resolve()) for r in allowed_roots)):
        return None
    sc = _safe_resolve_under(sdir / "scripts/ouroboros_run.py", [run_dir, *allowed_roots], expect="file") or _safe_resolve_under(sdir / "scripts/gen2_run.py", [run_dir, *allowed_roots], expect="file")
    return (sdir, sc) if sc is not None else None


def _hash_file_bytes(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(65536):
            h.update(chunk)
    return h.hexdigest()


def _input_fingerprint(path: Path, *, allow_dir: bool = True) -> Optional[Dict[str, Any]]:
    with contextlib.suppress(OSError):
        st = path.lstat()
        if stat.S_ISREG(st.st_mode):
            return {"path": str(path), "kind": "file", "sha256": _hash_file_bytes(path), "size": st.st_size, "mtime_ns": st.st_mtime_ns}
        if allow_dir and stat.S_ISDIR(st.st_mode):
            h = hashlib.sha256()
            for cur, dirs, files in os.walk(path):
                dirs[:] = sorted(d for d in dirs if not d.startswith(".") and d != "__pycache__")
                for fn in sorted(files):
                    if not (fp := Path(cur) / fn).is_symlink() and fp.is_file():
                        h.update(fp.relative_to(path).as_posix().encode("utf-8") + _hash_file_bytes(fp).encode("ascii"))
            return {"path": str(path), "kind": "dir", "sha256": h.hexdigest(), "mtime_ns": st.st_mtime_ns}
    return None


def _verify_input_fingerprints(fps: Sequence[Dict[str, Any]]) -> Optional[str]:
    for fp in fps or ():
        p = Path(str(fp.get("path") or ""))
        cur = _input_fingerprint(p, allow_dir=fp.get("kind") == "dir")
        if cur is None or any(cur.get(k) != fp[k] for k in ("kind", "sha256", "mtime_ns") if k in fp):
            return f"input_fingerprint_changed:{p.name}"
    return None


def _default_dr_health_fetcher(url: str, timeout: float = 2.0) -> Dict[str, Any]:
    try:
        with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(urllib.request.Request(url, headers={"Accept": "application/json"}), timeout=timeout) as r:
            doc = json.loads(r.read(65536).decode("utf-8", errors="replace"))
            return {"ok": r.status == 200 and bool(isinstance(doc, dict) and doc.get("ok", True)), **(doc if isinstance(doc, dict) else {})}
    except Exception as exc:
        return {"ok": False, "error": str(exc)[:180]}


def _default_subprocess_runner(cmd: Sequence[str], *, cwd: Optional[str] = None, env: Optional[Dict[str, str]] = None, timeout: float = 15.0) -> subprocess.CompletedProcess:
    return subprocess.run(list(cmd), cwd=cwd, env=env, capture_output=True, text=True, timeout=timeout, check=False)


def _probe_python_binary(py_path: Path, runner: Callable[..., subprocess.CompletedProcess]) -> Dict[str, Any]:
    base = {"ok": False, "exists": py_path.is_file(), "path": str(py_path), "version": None, "in_venv": False, "has_file_digest": False}
    if not base["exists"]:
        return {**base, "error": "not_executable"}
    try:
        p = runner([str(py_path), "-c", "import sys,hashlib; print(f'{sys.version.split()[0]}|{int(sys.prefix!=sys.base_prefix)}|{int(hasattr(hashlib,\"file_digest\"))}')"], timeout=5.0)
        pts = (p.stdout or "").strip().split("|")
        return {**base, "ok": p.returncode == 0, "version": pts[0] if pts and pts[0] else None, "in_venv": (pts[1] == "1") if len(pts) > 1 else (".venv" in str(py_path)), "has_file_digest": (pts[2] == "1") if len(pts) > 2 else True, "error": None if p.returncode == 0 else (p.stderr or "").strip()[:160]}
    except Exception as exc:
        return {**base, "error": str(exc)[:160]}


def _telemetry_freshness(updated_at: Any, now_ts: float) -> Tuple[Optional[int], str, Optional[str]]:
    if not isinstance(updated_at, (int, float)) or isinstance(updated_at, bool):
        return None, "unknown", None
    age = max(0, int(round(now_ts - float(updated_at))))
    return age, ("fresh" if age <= 180 else ("stale" if age <= 900 else "expired")), (f"遥测陈旧 ({age}s)" if age > 180 else None)


def _parse_semver(raw: str) -> Optional[Tuple[int, ...]]:
    pts = str(raw or "").strip().lstrip("vV").split(".")
    nums = [int(h) for p in pts if (h := p.split("-", 1)[0].split("+", 1)[0]).isdigit()]
    return tuple(nums) if nums and len(nums) == len(pts) else None


def _read_text_safe(path: Optional[Path]) -> str:
    if path is not None and path.is_file() and not path.is_symlink():
        with contextlib.suppress(OSError):
            return path.read_text(encoding="utf-8", errors="ignore")
    return ""


_DARVIN_LEGACY_DR_PROVIDERS = ("chatgpt_dr", "chatgpt_pro", "gemini_dr")


def _extract_dr_caps(doc: Any, *, default_providers: Sequence[str], default_follow_up: bool) -> Tuple[List[str], bool]:
    if not isinstance(doc, dict):
        return list(default_providers), bool(default_follow_up)
    dr = doc.get("deep_research") if isinstance(doc.get("deep_research"), dict) else {}
    cc = doc.get("capabilities") if isinstance(doc.get("capabilities"), dict) else {}
    raw_provs = dr.get("supported_providers") if isinstance(dr.get("supported_providers"), list) else (cc.get("supported_dr_providers") if isinstance(cc.get("supported_dr_providers"), list) else None)
    if raw_provs is not None:
        provs: List[str] = []
        for item in raw_provs:
            norm = _DR_PROVIDER_ALIASES.get(str(item or "").strip().lower(), str(item or "").strip().lower())
            if norm in _DR_PROVIDERS and norm not in provs:
                provs.append(norm)
        if not provs:
            provs = list(default_providers)
    else:
        provs = list(default_providers)
    if "allow_follow_up" in dr:
        fu = bool(dr["allow_follow_up"])
    elif "supports_dr_follow_up" in cc:
        fu = bool(cc["supports_dr_follow_up"])
    elif "dr_allow_follow_up" in cc:
        fu = bool(cc["dr_allow_follow_up"])
    else:
        fu = bool(default_follow_up)
    return provs, fu


def resolve_runner_capabilities(script_path: Optional[Path], *, workdir: Optional[Path] = None, line: str = "kaggle", lock_file: Optional[Path] = None, is_frozen_snapshot: bool = False) -> Dict[str, Any]:
    roots = list(dict.fromkeys(([Path(workdir)] if workdir else []) + ([Path(script_path).parent.parent, Path(script_path).parent] if script_path else [])))
    def_dr = _DARVIN_LEGACY_DR_PROVIDERS if line == "darvin" else _DR_PROVIDERS
    def_fu = line != "darvin"
    if not is_frozen_snapshot:
        for root in roots:
            if isinstance(doc := _read_json_safe(root / "packaging" / "board_contract.v1.json"), dict) and doc.get("schema") == "rsi-board-contract/v1" and isinstance(cc := doc.get("capabilities"), dict):
                mv2, pv2 = int(cc.get("purity_memory_v2") or 0) >= 1, int(cc.get("quota_routing_v2") or 0) >= 1
                dr_provs, dr_fu = _extract_dr_caps(doc, default_providers=def_dr, default_follow_up=def_fu)
                return {"source": "board_contract_json", "version": str(doc.get("producer_version") or "") or None, "contract_version": str(doc.get("contract_version") or ""), "supports_host_profile": True, "supports_memory_v2": mv2, "supports_context_reset": mv2, "supports_pool_routing": pv2, "supports_dynamic_gpu_borrow": line == "kaggle", "supports_dynamic_gpu_borrow_concurrency": line == "kaggle", "supported_dr_providers": dr_provs, "supports_dr_follow_up": dr_fu}
        if line == "darvin" and lock_file is not None and isinstance(ld := _read_json_safe(Path(lock_file)), dict) and (ver := _parse_semver(str(ld.get("version") or ""))) and ver >= (0, 1, 5):
            lc = ld.get("capabilities") if isinstance(ld.get("capabilities"), dict) else None
            mv2, pv2 = (bool(int(lc.get("purity_memory_v2", 1)) >= 1) if lc is not None else True), (bool(int(lc.get("quota_routing_v2", 1)) >= 1) if lc is not None else True)
            dr_provs, dr_fu = _extract_dr_caps(ld, default_providers=_DARVIN_LEGACY_DR_PROVIDERS, default_follow_up=False)
            return {"source": "darvin_lock_json", "version": str(ld.get("version") or "") or None, "contract_version": str(ld.get("contract_version") or ""), "supports_host_profile": True, "supports_memory_v2": mv2, "supports_context_reset": mv2, "supports_pool_routing": pv2, "supports_dynamic_gpu_borrow": False, "supports_dynamic_gpu_borrow_concurrency": False, "supported_dr_providers": dr_provs, "supports_dr_follow_up": dr_fu}
    txt = _read_text_safe(Path(script_path) if script_path is not None else None)
    _ft = lambda rels: next((t for r in roots for rel in rels if (t := _read_text_safe(r / rel))), "")
    ctx_t, lm_t, pf_t, dr_t = _ft(("integrations/ouroboros_core/context.py", "integrations/gen2_thin/context.py")), _ft(("integrations/ouroboros_ops/launch_memory.py", "integrations/gen2_thin/launch_memory.py")), _ft(("integrations/ouroboros_core/profile.py", "integrations/gen2_thin/profile.py")), _ft(("integrations/ouroboros_core/deep_research.py", "integrations/gen2_thin/deep_research.py"))
    mv2 = bool(("normalize_memory" in ctx_t and "memory_bindings" in lm_t) or (pf_t and ('"memory_bindings"' in pf_t or '"context"' in pf_t) and '"save_assets"' in pf_t) or any(k in txt for k in ("memory_context", "--tree-path", "memory_bindings", "normalize_context", "# SUPPORTS_MEMORY_V2")))
    ver = next((m.group(1) for ln in _read_text_safe(lock_file).splitlines() if ("rsi-system-agent" in ln or "darvin" in ln) and (m := re.search(r"(\d+\.\d+\.\d+)", ln))), None)
    if line == "darvin":
        ld = _read_json_safe(Path(lock_file)) if lock_file is not None else None
        dr_provs, dr_fu = _extract_dr_caps(ld, default_providers=_DARVIN_LEGACY_DR_PROVIDERS, default_follow_up=False)
    elif dr_t:
        dr_provs, dr_fu = ([p for p in _DR_PROVIDERS if f'"{p}"' in dr_t or f"'{p}'" in dr_t] or list(_DR_PROVIDERS)), True
    else:
        dr_provs, dr_fu = list(_DR_PROVIDERS), True
    return {"source": "legacy_snapshot_compat" if is_frozen_snapshot else "legacy_uncontracted_compat", "version": ver, "contract_version": None, "supports_host_profile": bool((not txt) or ("--profile" in txt) or (pf_t and "parse_profile" in pf_t) or not ("add_argument" in txt or "argparse" in txt)), "supports_memory_v2": mv2, "supports_context_reset": bool(mv2 or "context_command" in ctx_t or any(k in txt for k in ("--context-reset", "context_reset", "CONTEXT_RESET"))), "supports_pool_routing": bool("pool_routing" in pf_t or "pool_routing" in txt or "judge-route-mode" in txt), "supports_dynamic_gpu_borrow": bool(line == "kaggle" and ("gpu_borrow_mode" in pf_t or any(k in txt for k in ("gpu_borrow", "allow_idle_borrow", "--gpu-borrow-mode")))), "supports_dynamic_gpu_borrow_concurrency": bool(line == "kaggle" and ("gpu_borrow_max_concurrent_jobs" in pf_t or "gpu_borrow_mode" in pf_t or any(k in txt for k in ("cpu_dynamic_borrow", "gpu_borrow_max_concurrent_jobs")))), "supported_dr_providers": dr_provs, "supports_dr_follow_up": dr_fu}


def _clean_param_keys(keys: Sequence[Any], *, strict: bool = False) -> Tuple[Optional[List[str]], Optional[str]]:
    out: List[str] = []
    for k in keys:
        if not isinstance(k, str):
            return (None, "invalid_view_keys") if strict else (out, None)
        if (ks := k.strip()) not in _PARAM_BY_KEY:
            if strict:
                return None, f"unknown_param:{ks}"
            continue
        if ks not in out:
            out.append(ks)
    return out, None


class LauncherHostMixin:
    def _build_runner_extra_argv(self, *, target: Dict[str, Any], startpoint: Dict[str, Any], resume_target: Optional[Dict[str, Any]], resolved: Dict[str, Any], supports_pool_routing: Optional[bool] = None) -> List[str]:
        extra = ["--pack", str(target["pack"])] if target["line"] == "darvin" and target.get("pack") else []
        rk, bid = str(target.get("runner_kind") or ""), str(resolved.get("dev_brief_id") or "")
        if target["line"] == "kaggle" and bid.startswith("handoff:") and not (resolved.get("memory_sources") or str(resolved.get("memory_delivery_mode") or "manual") != "manual"):
            h = next(b["handoff"] for b in target["briefs"] if b["id"] == bid)
            extra.extend(["--solver-handoff", bid.removeprefix("handoff:"), "--skill", h["skill"]])
        if not resolved.get("default_skills", True):
            extra.append("--no-default-skills")
        elif target["line"] == "kaggle":
            dsd = str(resolved.get("default_skills_dir") or "").strip()
            is_resume = (resume_target is not None) or str(resolved.get("start_mode") or "").strip().lower() == "resume"
            if not dsd and not is_resume and (env_p := _normalize_skills_dir(os.environ.get("RSI_SKILLS_DIR"))):
                dsd = str(env_p)
            if dsd:
                extra.extend(["--default-skills-dir", dsd])
        off_id, pairs = ((target.get("image_receipts") or {}).get("office") or {}).get("image_id"), []
        if rk == "darvin_ppt322_gen2":
            pairs.extend([("--baseline-manifest", startpoint.get("baseline_manifest")), ("--expected-image-id", off_id)])
            if resolved.get("start_mode") == "resume" and resume_target:
                pairs.extend([("--resume-from-run-id", resume_target["run_id"]), ("--resume-from-run-dir", resume_target["run_dir"]), ("--resume-from-private-dir", resume_target["private_dir"]), ("--resume-session-id", resume_target.get("session_id"))])
        elif rk == "darvin_word_delivery_gen2":
            pairs.extend([("--expected-image-id", off_id), ("--expected-candidate-sha256", startpoint.get("expected_sha256")), ("--startpoint-receipt-path", startpoint.get("receipt_path"))])
        if rk in {"darvin_ppt322_gen2", "darvin_word_delivery_gen2"} and "judge_preset" in resolved:
            extra.extend(_build_darvin_judge_extra_argv(resolved.get("judge_preset"), secrets_dir=self.secrets_dir, phanthy_api_key_file=getattr(self, "phanthy_api_key_file", None)))
        if target["line"] == "darvin" and (bool(supports_pool_routing) if supports_pool_routing is not None else bool((target.get("capabilities") or {}).get("supports_pool_routing", True))):
            pairs.extend([("--judge-route-mode", str(resolved.get("judge_route_mode") or "").strip()), ("--subagent-route-mode", str(resolved.get("subagent_route_mode") or "").strip() if resolved.get("subagent_enabled") else ""), ("--personal-reserve-credits", str(int(resolved["personal_reserve_credits"])) if resolved.get("personal_reserve_credits") is not None else "")])
        return extra + [x for flg, val in pairs if val for x in (flg, str(val))]

    def _run_host_preflight(self, *, target: Dict[str, Any], script_path: Path, launch_profile: Dict[str, Any], default_skills: bool = True, extra_argv: Sequence[str] = (), merged_bundle: Optional[Dict[str, Any]] = None, wire_profile: Optional[Dict[str, Any]] = None, supports_pool_routing: Optional[bool] = None) -> Dict[str, Any]:
        from board.launcher.memory import materialize_merged_bundle_via_t
        py_p, line = Path(target["python_path"]), target["line"]
        if not py_p.is_file() or not script_path.is_file():
            return _host_pf_error(f"host_preflight_unavailable: missing {py_p if not py_p.is_file() else script_path}")
        os.chmod(tdir := Path(tempfile.mkdtemp(prefix="rsi-board-pf-")), 0o700)
        try:
            eff_pool = bool(supports_pool_routing) if supports_pool_routing is not None else bool(resolve_runner_capabilities(script_path, workdir=Path(target["workdir"]) if target.get("workdir") else None, line=line, lock_file=Path(target["lock_file"]) if target.get("lock_file") else None)["supports_pool_routing"])
            pay = dict(wire_profile) if wire_profile is not None else _host_profile_payload(launch_profile, supports_pool_routing=eff_pool)
            if isinstance(merged_bundle, dict):
                mat, err = materialize_merged_bundle_via_t(merged_bundle, tdir / "merged_memory", trajectory_ops_dir=getattr(self, "trajectory_ops_dir", None))
                if err or not mat or not mat.get("tree_path"):
                    return _host_pf_error(f"host_preflight_materialize_merged_tree_failed: {err or 'unknown'}")
                pay = {**pay, "memory_tree_path": str(mat["tree_path"]), "startpoint": {**dict(pay.get("startpoint") or {}), "tree_enabled": True, "tree_path": str(mat["tree_path"])}}
            _atomic_write_json(tprof := tdir / "profile.json", pay, mode=0o600)
            cmd = [str(py_p), "-B", str(script_path), "--profile", str(tprof), "--preflight-only"] + ([str(a) for a in extra_argv] if extra_argv else (["--no-default-skills"] if not default_skills else []))
            env = {**os.environ, **({"PYTHONPATH": f"{self.kaggle_repo_dir}:{self.kaggle_repo_dir / 'integrations'}"} if line == "kaggle" else ({"PYTHONPATH": str(target["workdir"])} if line == "darvin" else {}))}
            proc = self._runner(cmd, cwd=str(target["workdir"]), env=env, timeout=20.0)
        except (subprocess.TimeoutExpired, OSError) as exc:
            return _host_pf_error(f"host_preflight_exec_error: {str(exc)[:200]}")
        finally:
            shutil.rmtree(tdir, ignore_errors=True)
        out, es, parsed = (proc.stdout or "").strip(), (proc.stderr or "").strip(), None
        for cand in (out, out[out.find("{"):] if "{" in out else ""):
            with contextlib.suppress(ValueError):
                if cand and isinstance(d := json.loads(cand), dict):
                    parsed = d
                    break
        if parsed is None:
            return _host_pf_error(f"host_preflight_invalid_json (rc={proc.returncode}): {(es or out or f'rc={proc.returncode}')[:240]}")
        red = _redact_secrets(parsed)
        errs = [str(e) for e in red["errors"]] if isinstance(red.get("errors"), list) else ([str(red["errors"])] if red.get("errors") else [])
        warns = [str(w) for w in red["warnings"]] if isinstance(red.get("warnings"), list) else []
        ok = (red.get("ok") is True) and (proc.returncode == 0) and not errs
        if not ok and (proc.returncode != 0 or not errs):
            errs.append(f"host_preflight_nonzero_exit (rc={proc.returncode}): {(es or out or f'rc={proc.returncode}')[:240]}" if proc.returncode != 0 else "host_preflight_failed: host preflight did not return ok=true")
        return {**red, "ok": ok, "errors": errs, "warnings": warns}


class LauncherHooksMixin:
    _systemd_quote = staticmethod(_systemd_quote)

    def _build_post_run_cfg(self, *, run_id: str, run_dir: Path, meta_dir: Path, attempt_id: str, unit_name: str, line: str, target_id: str, target_name: str, post_run: Dict[str, Any], tree_path: Optional[str], tree_writeback_reserved: bool = False, python_path: str, target_slug: str = "", prior_u_local_dirs: Optional[list[str]] = None, prior_sources: Optional[list[Dict[str, Any]]] = None, explicit_prior_mode: Optional[bool] = None, explicit_memory_mode: Optional[bool] = None, frozen_memory_manifest_path: Optional[str] = None) -> Dict[str, Any]:
        slug, au, ep = (target_slug or target_id.split(":", 1)[-1]), bool(post_run.get("auto_u_local", False)), bool(explicit_prior_mode if explicit_prior_mode is not None else explicit_memory_mode)
        return {"run_id": run_id, "run_dir": str(run_dir), "meta_dir": str(meta_dir), "attempt_id": attempt_id, "unit_name": unit_name, "lane": "live", "line": line, "task": "darvin" if line == "darvin" else ("rsi_research" if line == "research" else "kaggle"), "target_id": target_id, "target_slug": slug, "target_name": target_name, "competition_tokens": self._competition_tokens(slug), "output_root": str(self.darvin_output_root if line == "darvin" else self.kaggle_output_root), "state_root": str(self.gen2_state_dir), "alerts_path": str(self.alerts_path or ""), "trajectory_ops_dir": str(self.trajectory_ops_dir), "python_path": python_path, "tree_path": tree_path, "frozen_tree_path": tree_path, "frozen_memory_manifest_path": frozen_memory_manifest_path, "prior_u_local_dirs": list(prior_u_local_dirs or ()), "prior_sources": list(prior_sources) if prior_sources is not None else None, "explicit_prior_mode": ep, "explicit_memory_mode": ep, "tree_writeback_reserved": bool(tree_writeback_reserved), "auto_u_local": au, "save_assets": bool(post_run.get("save_assets", True)) and au, "tech_memory_mode": "agent", "update_tree_if_uncontested": bool(post_run.get("update_tree_if_uncontested", False)) and bool(tree_writeback_reserved) and au, "notify_on_complete": bool(post_run.get("notify_on_complete", True)), "gen_lock_path": str(run_dir.parent / f"{run_dir.name}.meta" / ".u-local.gen.lock"), "candidate_dir": str(meta_dir / "u-local-candidate"), "launch_context_path": str(meta_dir / "u_local_launch.json"), "exit_fact_path": str(meta_dir / "u_local_exit.json")}

    def _build_post_run_hook_script(self, *, launch_cfg_digest: Optional[str] = None, **kwargs: Any) -> str:
        from board.launcher.memory import build_u_local_launch_context, render_post_run_hook_script
        cfg = self._build_post_run_cfg(**kwargs)
        cfg["launch_cfg_digest"] = launch_cfg_digest if launch_cfg_digest is not None else build_u_local_launch_context(cfg)["launch_cfg_digest"]
        return render_post_run_hook_script(cfg)


class LauncherStoreMixin:
    def _load_jobs_locked(self) -> None:
        doc = _read_json_safe(self.jobs_path) if self.jobs_path else None
        raw = doc.get("jobs") if isinstance(doc, dict) else (doc if isinstance(doc, list) else [])
        self._jobs = [j for j in raw if isinstance(j, dict)] if isinstance(raw, list) else []

    def _save_jobs_locked(self) -> None:
        if self.jobs_path:
            _atomic_write_json(self.jobs_path, {"schema": "rsi-launcher-jobs-v2", "updated_at": round(self._clock(), 3), "jobs": self._jobs[:200]}, mode=0o600)

    def _load_plans_locked(self) -> None:
        if isinstance(raw := (_read_json_safe(self.plans_path) or {}).get("plans") if self.plans_path else None, dict):
            self._plans = {k: v for k, v in raw.items() if isinstance(k, str) and isinstance(v, dict) and float(v.get("expires_at") or 0.0) >= self._clock() - 300.0}
            if len(self._plans) < len(raw):
                with contextlib.suppress(OSError):
                    self._save_plans_locked()

    def _save_plans_locked(self) -> None:
        now = self._clock()
        self._plans = dict(sorted(((k, v) for k, v in self._plans.items() if float(v.get("expires_at") or 0.0) >= now - 300.0), key=lambda kv: float(kv[1].get("created_at") or 0.0), reverse=True)[:100])
        if self.plans_path:
            _atomic_write_json(self.plans_path, {"schema": "rsi-launcher-plans-v1", "updated_at": round(now, 3), "plans": self._plans}, mode=0o600)

    def get_plans(self) -> Dict[str, Any]:
        with self._lock:
            now = self._clock()
            return {"plans": [{"plan_id": pid, "expires_at": p["expires_at"], "can_start": p["can_start"]} for pid, p in self._plans.items() if not p.get("consumed") and float(p.get("expires_at") or 0.0) > now]}

    @classmethod
    def _norm_line_view(cls, raw: Any) -> Dict[str, Any]:
        if not isinstance(raw, dict):
            return {"preset": "essential", "visible_keys": None, "active_view_id": None, "saved_views": []}
        pr, vk, saved, seen = str(raw.get("preset") or "essential").strip().lower(), (_clean_param_keys(raw["visible_keys"])[0] if isinstance(raw.get("visible_keys"), list) else None), [], set()
        for sv in (raw.get("saved_views") or ()):
            if isinstance(sv, dict) and (vid := str(sv.get("id") or "").strip()) and (nm := str(sv.get("name") or "").strip()[:32]) and isinstance(sv.get("keys"), list) and vid not in seen:
                seen.add(vid)
                saved.append({"id": vid[:48], "name": nm, "keys": _clean_param_keys(sv["keys"])[0] or [], "updated_at": float(sv.get("updated_at") or 0.0)})
        return {"preset": pr if pr in _VIEW_PRESETS else "essential", "visible_keys": vk, "active_view_id": raw["active_view_id"] if isinstance(raw.get("active_view_id"), str) and raw["active_view_id"] in seen else None, "saved_views": saved[:40]}

    @staticmethod
    def _default_views_doc() -> Dict[str, Any]:
        return {"schema": "rsi-launcher-views-v1", "updated_at": 0.0, "by_line": {ln: {"preset": "essential", "visible_keys": None, "active_view_id": None, "saved_views": []} for ln in ("kaggle", "darvin")}}

    def _load_views_locked(self) -> None:
        doc = _read_json_safe(self.views_path) if self.views_path else None
        bl = doc.get("by_line") if isinstance(doc, dict) and isinstance(doc.get("by_line"), dict) else {}
        self._views_cache = {"schema": "rsi-launcher-views-v1", "updated_at": float(doc.get("updated_at") or 0.0) if isinstance(doc, dict) else 0.0, "by_line": {ln: self._norm_line_view(bl.get(ln)) for ln in ("kaggle", "darvin")}}

    def get_views(self) -> Dict[str, Any]:
        with self._lock, _flock_path(self.views_path):
            self._load_views_locked()
            return copy.deepcopy(self._views_cache)

    def save_view(self, payload: Dict[str, Any]) -> Tuple[Optional[Dict[str, Any]], Optional[str], int]:
        if not isinstance(payload, dict) or (line := str(payload.get("line") or "").strip().lower()) not in ("kaggle", "darvin"):
            return None, ("invalid_payload" if not isinstance(payload, dict) else "invalid_line"), 400
        with self._lock, _flock_path(self.views_path):
            self._load_views_locked()
            lv, now = self._views_cache["by_line"][line], round(self._clock(), 3)
            if payload.get("name") is not None:
                if err := next((e for c, e in ((not isinstance(payload["name"], str), "invalid_view_name"), (isinstance(payload["name"], str) and not payload["name"].strip(), "empty_view_name"), (not isinstance(payload.get("keys"), list) or not all(isinstance(k, str) for k in payload.get("keys", [])), "invalid_view_keys"), (not isinstance(payload.get("activate", True), bool), "invalid_boolean:activate"), (payload.get("id") is not None and not isinstance(payload["id"], str), "invalid_view_id")) if c), None):
                    return None, err, 400
                ck, err = _clean_param_keys(payload["keys"], strict=True)
                if err or ck is None:
                    return None, err or "invalid_view_keys", 400
                name, rid = payload["name"].strip()[:32], (payload.get("id") or "").strip()[:48]
                bi, bn = next((s for s in lv["saved_views"] if rid and s["id"] == rid), None), next((s for s in lv["saved_views"] if s["name"] == name), None)
                if bi and bn and bi["id"] != bn["id"]:
                    return None, "duplicate_view_id_or_name", 409
                ex = bi or bn
                vid = ex["id"] if ex else (rid or f"view-{uuid.uuid4().hex[:10]}")
                (ex.update({"name": name, "keys": ck, "updated_at": now}) if ex else lv["saved_views"].append({"id": vid, "name": name, "keys": ck, "updated_at": now}))
                if payload.get("activate", True):
                    lv.update({"preset": "saved", "active_view_id": vid, "visible_keys": list(ck)})
            else:
                if "preset" in payload:
                    if (pr := str(payload.get("preset") or "").strip().lower()) not in _VIEW_PRESETS:
                        return None, "invalid_preset", 400
                    lv["preset"] = pr
                if "visible_keys" in payload:
                    if (vk := payload["visible_keys"]) is None:
                        lv["visible_keys"] = None
                    elif isinstance(vk, list) and all(isinstance(k, str) for k in vk):
                        ck, err = _clean_param_keys(vk, strict=True)
                        if err:
                            return None, err, 400
                        lv["visible_keys"] = ck
                    else:
                        return None, "invalid_visible_keys", 400
                if "active_view_id" in payload:
                    if (av := payload["active_view_id"]) in (None, ""):
                        lv["active_view_id"] = None
                    elif any(s["id"] == str(av).strip() for s in lv["saved_views"]):
                        lv["active_view_id"] = str(av).strip()
                    else:
                        return None, "unknown_view_id", 404
            self._views_cache["by_line"][line], self._views_cache["updated_at"] = self._norm_line_view(lv), now
            if self.views_path:
                _atomic_write_json(self.views_path, self._views_cache, mode=0o600)
            return {"ok": True, **copy.deepcopy(self._views_cache)}, None, 200

    def delete_view(self, payload: Dict[str, Any]) -> Tuple[Optional[Dict[str, Any]], Optional[str], int]:
        if not isinstance(payload, dict) or (line := str(payload.get("line") or "").strip().lower()) not in ("kaggle", "darvin"):
            return None, ("invalid_payload" if not isinstance(payload, dict) else "invalid_line"), 400
        vid, name = str(payload.get("id") or "").strip(), str(payload.get("name") or "").strip()
        if not vid and not name:
            return None, "missing_view_identifier", 400
        with self._lock, _flock_path(self.views_path):
            self._load_views_locked()
            lv = self._views_cache["by_line"][line]
            if not (rem := {s["id"] for s in lv["saved_views"] if (vid and s["id"] == vid) or (name and s["name"] == name)}):
                return None, "view_not_found", 404
            lv["saved_views"] = [s for s in lv["saved_views"] if s["id"] not in rem]
            if lv.get("active_view_id") in rem:
                lv.update({"active_view_id": None, "preset": "essential", "visible_keys": None})
            self._views_cache["updated_at"] = round(self._clock(), 3)
            if self.views_path:
                _atomic_write_json(self.views_path, self._views_cache, mode=0o600)
            return {"ok": True, **copy.deepcopy(self._views_cache)}, None, 200

    def _sanitize_template_bag(self, bag: Any, *, allow_zero_gpus: bool = False) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
        if bag is None:
            return {}, None
        if not isinstance(bag, dict):
            return None, "invalid_template_values"
        cpu_b, clean = allow_zero_gpus or str(bag.get("gpu_borrow_mode") or "").strip() == "cpu_dynamic_borrow", {}
        for k, v in bag.items():
            if not isinstance(k, str) or k not in _PARAM_BY_KEY:
                return None, f"unknown_param:{k}"
            try:
                clean[k] = False if k == "allow_main_account_explicit_ack" else (0 if (k == "gpus" and cpu_b and v in (0, "0")) else self._coerce_param(_PARAM_BY_KEY[k], v))
            except ValueError as exc:
                return None, str(exc)
        return clean, None

    def _load_templates_locked(self) -> None:
        raw = (_read_json_safe(self.templates_path) or {}).get("templates") if self.templates_path else None
        self._templates_cache = [t for t in raw if isinstance(t, dict) and t.get("name")] if isinstance(raw, list) else []

    def get_templates(self) -> Dict[str, Any]:
        with self._lock, _flock_path(self.templates_path):
            self._load_templates_locked()
            return {"schema": "rsi-launcher-templates-v1", "templates": copy.deepcopy(self._templates_cache)}

    def save_template(self, payload: Dict[str, Any]) -> Tuple[Optional[Dict[str, Any]], Optional[str], int]:
        if not isinstance(payload, dict):
            return None, "invalid_payload", 400
        line, tid = (payload["line"].strip().lower() if isinstance(payload.get("line"), str) else ""), (payload["target_id"].strip() if isinstance(payload.get("target_id"), str) else "")
        if err := next((e for c, e in ((not isinstance(payload.get("name"), str), "invalid_template_name"), (isinstance(payload.get("name"), str) and not payload["name"].strip(), "empty_template_name"), (line not in ("kaggle", "darvin"), "invalid_line"), (not tid, "missing_target_id"), (payload.get("description") is not None and not isinstance(payload["description"], str), "invalid_description"), (payload.get("id") is not None and not isinstance(payload["id"], str), "invalid_template_id")) if c), None):
            return None, err, 400
        if (tobj := self._build_internal_registry()["targets"].get(tid)) is None or tobj.get("line") != line:
            return None, "unknown_target_id", 400
        rm = payload.get("mode")
        mode = ("manual" if (isinstance(payload.get("values"), dict) and payload.get("values")) else "default") if (rm is None or (isinstance(rm, str) and not rm.strip())) else (rm.strip().lower() if isinstance(rm, str) and rm.strip().lower() in ("default", "manual") else "")
        rv, ro = (payload.get("values") if isinstance(payload.get("values"), dict) else {}), (payload.get("overrides") if isinstance(payload.get("overrides"), dict) else {})
        if not mode or (line == "darvin" and any("quota_limit" in b and not astra63.valid_quota(b["quota_limit"]) for b in (rv, ro))):
            return None, ("invalid_mode" if not mode else "invalid_integer:quota_limit"), 400
        cpu_b = str(ro.get("gpu_borrow_mode") or rv.get("gpu_borrow_mode") or "").strip() == "cpu_dynamic_borrow"
        (vals, ev), (ovrs, eo) = self._sanitize_template_bag(payload.get("values"), allow_zero_gpus=cpu_b), self._sanitize_template_bag(payload.get("overrides"), allow_zero_gpus=cpu_b)
        if ev or vals is None or eo or ovrs is None:
            return None, ev or eo or "invalid_template_values", 400
        vals.pop("allow_main_account_explicit_ack", None)
        ovrs.pop("allow_main_account_explicit_ack", None)
        m = {**vals, **ovrs}
        bad = next((k for k in m if k not in set(tobj.get("supported_params") or ())), None)
        if err := next((e for c, e in ((bool(bad), f"unsupported_param:{bad}"), (m.get("start_mode") == "greenfield" and (tobj.get("capabilities") or {}).get("supports_greenfield") is False, "greenfield_not_supported_for_wrapper_target"), (bool(m.get("l2_egress_enabled")) and not bool(m.get("l2_allow_public", False)) and not str(m.get("l2_allowed_domains") or "").strip(), "l2_egress_requires_allowed_domains")) if c), None):
            return None, err, 400
        name, rid, now = payload["name"].strip()[:64], (payload.get("id") or "").strip()[:48], round(self._clock(), 3)
        accts = ovrs.get("submission_accounts") if "submission_accounts" in ovrs else vals.get("submission_accounts") or []
        with self._lock, _flock_path(self.templates_path):
            self._load_templates_locked()
            bi, bn = next((t for t in self._templates_cache if rid and t.get("id") == rid), None), next((t for t in self._templates_cache if t.get("name") == name), None)
            if bi and bn and bi.get("id") != bn.get("id"):
                return None, "duplicate_template_id_or_name", 409
            ex = bi or bn
            doc = {"id": ex["id"] if ex else (rid or f"tpl-{uuid.uuid4().hex[:10]}"), "name": name, "description": (payload.get("description") or "").strip()[:240], "line": line, "target_id": tid, "mode": mode, "values": _redact_secrets(vals), "overrides": _redact_secrets(ovrs), "includes_main_account": any(str(a).strip().lower() == _KAGGLE_MAIN_ACCOUNT for a in (accts or ())), "created_at": ex.get("created_at", now) if ex else now, "updated_at": now}
            (self._templates_cache.__setitem__(self._templates_cache.index(ex), doc) if ex is not None else self._templates_cache.insert(0, doc))
            if self.templates_path:
                _atomic_write_json(self.templates_path, {"schema": "rsi-launcher-templates-v1", "updated_at": now, "templates": self._templates_cache[:100]}, mode=0o600)
            return {"ok": True, "template": doc, "templates": copy.deepcopy(self._templates_cache)}, None, 200

    def delete_template(self, payload: Dict[str, Any]) -> Tuple[Optional[Dict[str, Any]], Optional[str], int]:
        if not isinstance(payload, dict) or not ((tid := str(payload.get("id") or "").strip()) or str(payload.get("name") or "").strip()):
            return None, ("invalid_payload" if not isinstance(payload, dict) else "missing_template_identifier"), 400
        name = str(payload.get("name") or "").strip()
        with self._lock, _flock_path(self.templates_path):
            self._load_templates_locked()
            kept = [t for t in self._templates_cache if not ((tid and t.get("id") == tid) or (name and t.get("name") == name))]
            if len(kept) == len(self._templates_cache):
                return None, "template_not_found", 404
            self._templates_cache = kept
            if self.templates_path:
                _atomic_write_json(self.templates_path, {"schema": "rsi-launcher-templates-v1", "updated_at": round(self._clock(), 3), "templates": kept[:100]}, mode=0o600)
            return {"ok": True, "templates": copy.deepcopy(kept)}, None, 200

    def _read_alert_map(self) -> Dict[str, float]:
        rdoc = _read_json_safe(self.alerts_path.with_suffix(".read.json")) if self.alerts_path else None
        rmap: Dict[str, float] = {k: (float(v) if isinstance(v, (int, float)) else 0.0) for k, v in (rdoc.get("read_map") or {}).items() if isinstance(k, str)} if isinstance(rdoc, dict) and isinstance(rdoc.get("read_map"), dict) else {}
        for idx, x in enumerate((rdoc or {}).get("read_ids") or ()) if isinstance((rdoc or {}).get("read_ids"), list) else ():
            if isinstance(x, str):
                rmap.setdefault(x, float(idx))
        return rmap

    def _load_alerts_locked(self) -> List[Dict[str, Any]]:
        if not self.alerts_path or not self.alerts_path.is_file():
            return []
        rids, events = set(self._read_alert_map()), []
        with contextlib.suppress(OSError):
            for ln in self.alerts_path.read_text(encoding="utf-8", errors="replace").splitlines():
                with contextlib.suppress(ValueError):
                    if ln.strip() and isinstance(ev := json.loads(ln), dict):
                        if ev.get("event_id"):
                            ev["read"] = bool(ev.get("read")) or (str(ev["event_id"]) in rids)
                        events.append(ev)
        return sorted(events, key=lambda x: float(x.get("created_at") or 0.0), reverse=True)[:100]

    def get_alerts(self) -> Dict[str, Any]:
        with self._lock, _flock_path(self.alerts_path):
            alerts = self._load_alerts_locked()
        return {"generated_at": round(self._clock(), 3), "unread_count": sum(1 for a in alerts if not a.get("read")), "alerts": alerts}

    def mark_alerts_read(self, payload: Dict[str, Any]) -> Tuple[Optional[Dict[str, Any]], Optional[str], int]:
        if not isinstance(payload, dict):
            return None, "invalid_payload", 400
        mark_all, raw_ids = payload.get("all") is True, payload.get("event_ids")
        if not mark_all and (not isinstance(raw_ids, list) or not all(isinstance(x, str) and x.strip() for x in raw_ids)):
            return None, "missing_event_ids", 400
        with self._lock, _flock_path(self.alerts_path):
            alerts, rmap, now = self._load_alerts_locked(), self._read_alert_map(), round(self._clock(), 3)
            for idx, eid in enumerate([str(a["event_id"]) for a in alerts if a.get("event_id")] if mark_all else [x.strip() for x in (raw_ids or ())], 1):
                rmap[eid] = now + idx * 1e-4
            vis = {str(a["event_id"]) for a in alerts if a.get("event_id")}
            kept = dict(list(((k, ts) for k, ts in sorted(rmap.items(), key=lambda kv: kv[1], reverse=True) if k in vis or len(rmap) <= 500))[:500])
            if self.alerts_path:
                _atomic_write_json(self.alerts_path.with_suffix(".read.json"), {"updated_at": now, "read_map": kept, "read_ids": [k for k, _ in sorted(kept.items(), key=lambda kv: kv[1])]}, mode=0o600)
            for a in alerts:
                if a.get("event_id") and str(a["event_id"]) in kept:
                    a["read"] = True
        return {"ok": True, "unread_count": sum(1 for a in alerts if not a.get("read")), "alerts": alerts}, None, 200
