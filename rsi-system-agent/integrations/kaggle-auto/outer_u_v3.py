"""Minimal Autonomous Outer Agent U (V3) for RSI Competition Profile.

Bypass entry alongside legacy `u_runner.py` (without mutating its 23-probe pipeline):
1. Reuses `director_native.run_native_turn` + `u_runner` RO mount expansion (no Docker) + checkout binding.
2. Controlled network & Host MCP channels (including Host-mediated `web_research` ToolPlugin) + `--offline`.
3. Standalone Git method workspace (`u-workspace/`) with ownership guard, shared `flock`, `git archive`, `base_main_sha` trials, `promote`/`rollback`, and soft reminders.
4. Full-identity `(run_mode, competition, round_id, evidence_rev)` versioned receipts, per-attempt evidence dirs, atomic publish, and directly-parseable `NEXT_ROUND_LAUNCH_SPEC.json` forcing `--post-round-u-mode off`.
5. Host-exclusive `delivery/` + fail-closed `staging/ -> delivery/` intake gate (ZIP/streaming blacklist + JSON/Parquet/CSV holdout overlap zero-tolerance + yellow-card licensing + boundary symlink checks).
"""
from __future__ import annotations

import csv, fcntl, hashlib, importlib, importlib.abc, importlib.machinery, importlib.util, io, json, os, re, shlex, shutil, subprocess, sys, tarfile, time, uuid, zipfile
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable

_KA_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _KA_DIR.parents[1]
if str(_KA_DIR) not in sys.path:
    sys.path.insert(0, str(_KA_DIR))

GOAL_MAX_BYTES, MEMORY_MAX_BYTES = 2048, 15360
METHOD_SOFT_MAX_BYTES, TOOLS_SOFT_MAX_COUNT, TOOL_STALE_DAYS = 4096, 8, 30
YELLOW_CARD_LICENSE_TAG = "needs_license_audit_before_final_award"
WORKSPACE_MARKER = ".outer_u_v3_workspace.json"
WEB_RESEARCH_PLUGIN_SPEC = "rsi_agent.tool_plugins.web_research:WebResearchToolPlugin"

DEFAULT_PUBLIC_HOSTS: tuple[str, ...] = (
    "www.kaggle.com", "kaggle.com", "github.com", "raw.githubusercontent.com", "api.github.com",
    "arxiv.org", "export.arxiv.org", "api.openalex.org", "huggingface.co", "pypi.org",
    "files.pythonhosted.org", "semanticscholar.org",
)
DEFAULT_WEB_RESEARCH_BIN = Path("/home/zengzhitao/.local/bin/web-research")
DEFAULT_WEB_RESEARCH_URL = "http://127.0.0.1:18795"
DEFAULT_WEB_RESEARCH_TOKEN_FILE = Path.home() / ".config/web-research-gateway/token"
DEFAULT_HOST_SOURCE = Path("/mnt/disk1/zengzhitao/rsi-lab/rsi-research-host")
DEFAULT_HOST_PYTHON = Path("/mnt/disk1/zengzhitao/rsi-lab/rsi-research-host/.venv/bin/python")
DEFAULT_AGENT_PYTHON = Path("/mnt/disk1/zengzhitao/rsi-lab/rsi-system-agent/.venv/bin/python")
DEFAULT_CODEX_BIN = Path("/home/zengzhitao/.local/bin/codex")
DEFAULT_CLAUDE_BIN = Path("/usr/local/node-v20.20.2/lib/node_modules/@anthropic-ai/claude-code/bin/claude.exe")
PUBLIC_MCP_CAPS = ("web_search", "web_fetch", "paper_search", "deep_research", "kaggle_read", "public_sources", "public_asset")

_SHA256_RE = re.compile(r"\b[0-9a-fA-F]{64}\b")
_TEXT_EXTS = frozenset({".py", ".ipynb", ".json", ".jsonl", ".yaml", ".yml", ".toml", ".md", ".txt", ".csv", ".tsv", ".sh", ".cfg", ".ini", ".r", ".cpp", ".c", ".h"})
_ID_COL_HINTS = ("id", "sample", "spectrum", "inchi", "smiles", "prompt", "fingerprint", "sha256", "key")
_PERMISSIVE_LICENSES = frozenset({"mit", "apache-2.0", "apache 2.0", "apache2", "bsd", "bsd-2-clause", "bsd-3-clause", "isc", "cc0", "cc0-1.0", "cc-by-4.0", "cc by 4.0", "unlicense", "public domain", "mpl-2.0"})
_RESTRICTIVE_LICENSE_RE = re.compile(r"\b(?:cc[- ]?by[- ]?nc|nc-sa|non[- ]?commercial|gpl|agpl|proprietary|research[- ]?only|unknown|unspecified|custom)\b", re.I)
_TRUSTED_SPEC_CARRY_KEYS = (
    "agent_source", "host_source", "agent_python", "host_python", "host_env_file", "resource_registry",
    "gpu_host", "exclude_gpu_index", "gpu_pool_policy", "gpu_sched_state", "gpu_mib", "gpu_runtime_template",
    "hours", "max_executors", "reserve_final", "mid_cap", "model_name", "director_auth", "director_reasoning_effort",
    "standard_worker_model", "standard_worker_auth", "standard_reasoning_effort", "standard_max_output_tokens",
    "frontier_worker_model", "frontier_worker_auth", "frontier_reasoning_effort", "frontier_max_output_tokens",
    "fallback_model", "max_output_tokens", "no_auto_prior_art", "no_public_kernels_scout",
    "discussions_brief", "metric", "mode", "submission_filename", "t0_public_score", "t0_dev_score",
    "public_sota_score", "public_sota_ref", "target_sota", "startpoint_lineage_json", "deanchor_startpoint",
    "marginal_gain_key", "min_gap_closure_ratio", "require_sota_sources", "allow_binary_startpoint", "probe_imports",
    "forbidden_symlink_root", "score_command", "readonly_path", "anchor_readonly_path", "rule",
    "authorization_ref", "codex_bin", "codex_auth",
)
_STARTER_METHOD_MD = (
    "# Outer Agent U Method (V3)\n\n"
    "- Diagnose root causes from authoritative round evidence and late-arriving Public LB scores.\n"
    "- Keep `GOAL.md <= 2 KB`, total `M/*.md < 15 KB`, and `RESIDUAL_DIAGNOSIS.md` grounded in real evidence IDs.\n"
    "- Stage reusable code/notebooks/data in the exact `staging_dir` path given in the trigger with provenance metadata (`source_url`, `license`, `fetched_at`).\n"
    "- Propose method/tool edits only in `trial_method_dir` (committed to an isolated `trial/` branch; never overwrite `main`).\n"
)


class _CheckoutPackageFinder(importlib.abc.MetaPathFinder):
    """Pin `rsi_agent` imports strictly to the active checkout instead of any editable main install."""

    def __init__(self, pkg_roots: dict[str, Path]):
        self.pkg_roots = pkg_roots

    def find_spec(self, fullname: str, path: Any = None, target: Any = None):
        for pkg, root in self.pkg_roots.items():
            if fullname == pkg or fullname.startswith(pkg + "."):
                rel = fullname[len(pkg):].lstrip(".")
                base = root.joinpath(*rel.split(".")) if rel else root
                if base.is_dir():
                    init_py = base / "__init__.py"
                    if init_py.is_file():
                        return importlib.util.spec_from_file_location(fullname, init_py, submodule_search_locations=[str(base)])
                    spec = importlib.machinery.ModuleSpec(fullname, loader=None, is_package=True)
                    spec.submodule_search_locations = [str(base)]
                    return spec
                py_file = base.with_suffix(".py")
                if py_file.is_file():
                    return importlib.util.spec_from_file_location(fullname, py_file)
        return None


def _locate_rsi_skills_dir(root: Path) -> Path | None:
    cand = (root / "rsi-skills").resolve()
    if (cand / "__init__.py").is_file():
        return cand
    git_p = root / ".git"
    if git_p.is_file():
        try:
            txt = git_p.read_text(encoding="utf-8", errors="ignore").strip()
            if txt.startswith("gitdir:"):
                gd = Path(txt.split(":", 1)[1].strip())
                if not gd.is_absolute():
                    gd = (root / gd).resolve()
                # Worktree gitdir is <common>/.git/worktrees/<name>
                common_parent = gd.parents[2] if gd.parent.name == "worktrees" else gd.parent
                alt = (common_parent / "rsi-skills").resolve()
                if (alt / "__init__.py").is_file():
                    return alt
        except (OSError, IndexError):
            pass
    return None


def ensure_checkout_import_binding(repo_root: Path | None = None, shim_parent: Path | None = None) -> Path | None:
    """Bind `rsi_agent` in-process (and via `.pythonpath-shim` for subprocesses) strictly to this checkout."""
    root = Path(repo_root or _REPO_ROOT).resolve()
    ka_dir = (root / "integrations" / "kaggle-auto").resolve()
    pkg_roots = {
        "rsi_agent": ka_dir,
        "rsi_agent.methods": (root / "skills").resolve(),
        "rsi_agent.memory": (root / "memory").resolve(),
    }
    rsi_skills_dir = _locate_rsi_skills_dir(root)
    if rsi_skills_dir is not None:
        pkg_roots["rsi_skills"] = rsi_skills_dir
    sys.meta_path[:] = [f for f in sys.meta_path if not isinstance(f, _CheckoutPackageFinder)]
    sys.meta_path.insert(0, _CheckoutPackageFinder(pkg_roots))
    if str(ka_dir) not in sys.path:
        sys.path.insert(0, str(ka_dir))
    existing = sys.modules.get("rsi_agent")
    if existing is not None:
        ef = getattr(existing, "__file__", None)
        if not ef or Path(ef).resolve().parent != ka_dir:
            for k in [name for name in list(sys.modules) if name == "rsi_agent" or name.startswith("rsi_agent.")]:
                del sys.modules[k]
    if shim_parent is None:
        return None
    shim_root = Path(shim_parent).resolve() / ".pythonpath-shim"
    shim_root.mkdir(parents=True, exist_ok=True)
    shim_links = [("rsi_agent", ka_dir)] + ([("rsi_skills", rsi_skills_dir)] if rsi_skills_dir else [])
    for name, target in shim_links:
        link = shim_root / name
        if link.is_symlink() or link.exists():
            if not (link.is_symlink() and link.resolve() == target):
                link.unlink()
                link.symlink_to(target, target_is_directory=True)
        else:
            link.symlink_to(target, target_is_directory=True)
    if str(shim_root) not in sys.path:
        sys.path.insert(0, str(shim_root))
    return shim_root


ensure_checkout_import_binding(_REPO_ROOT)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _safe_token(raw: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", str(raw or "").strip()).strip("-.") or "default"


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def _assert_no_symlinks_within(target: Path, boundary: Path, *, allow_missing: bool = False) -> Path:
    """Refuse symlink target, symlink ancestors inside boundary, nested symlinks, or boundary escape."""
    bound = boundary.resolve()
    raw = Path(target)
    if raw.is_symlink():
        raise ValueError(f"Symlink refused: {raw}")
    if not raw.exists():
        if allow_missing:
            return raw
        raise FileNotFoundError(f"Path not found: {raw}")
    cur = raw
    while True:
        if cur.is_symlink():
            raise ValueError(f"Symlink ancestor refused: {cur}")
        if cur == bound or cur.parent == cur:
            break
        cur = cur.parent
    res = raw.resolve()
    if res != bound and not res.is_relative_to(bound):
        raise ValueError(f"Path escapes boundary {bound}: {raw}")
    if res.is_dir():
        for dp, dns, fns in os.walk(res, followlinks=False):
            dp_p = Path(dp)
            for name in (*dns, *fns):
                if (dp_p / name).is_symlink():
                    raise ValueError(f"Nested symlink refused: {dp_p / name}")
    return res


def _copy_tree_no_symlinks(src: Path, dst: Path, *, skip_names: frozenset[str] = frozenset({".git"})) -> None:
    """Copy `src` -> `dst` refusing ANY symlink anywhere inside `src` (never dereferences symlinks)."""
    src_p = _assert_no_symlinks_within(src, src.parent)
    dst_p = Path(dst)
    dst_p.mkdir(parents=True, exist_ok=True)
    for c in list(dst_p.iterdir()):
        if c.name not in skip_names:
            shutil.rmtree(c) if c.is_dir() and not c.is_symlink() else c.unlink()
    for dp, dns, fns in os.walk(src_p, followlinks=False):
        dp_p = Path(dp)
        dns[:] = [d for d in sorted(dns) if d not in skip_names]
        rel_dir = dp_p.relative_to(src_p)
        out_dir = dst_p / rel_dir
        out_dir.mkdir(parents=True, exist_ok=True)
        for d in dns:
            if (dp_p / d).is_symlink():
                raise ValueError(f"Symlink refused during copy: {dp_p / d}")
        for fn in sorted(fns):
            if fn in skip_names:
                continue
            sp = dp_p / fn
            if sp.is_symlink():
                raise ValueError(f"Symlink refused during copy: {sp}")
            shutil.copy2(sp, out_dir / fn)


def _sha256_path(path: Path) -> str:
    h = hashlib.sha256()
    files = [path] if path.is_file() else [p for p in sorted(path.rglob("*")) if p.is_file() and not p.is_symlink()]
    for f in files:
        if path.is_dir():
            h.update(f.relative_to(path).as_posix().encode("utf-8") + b"\0")
        with f.open("rb") as fh:
            for chunk in iter(lambda: fh.read(65536), b""):
                h.update(chunk)
    return h.hexdigest()


def _load_u_runner_ro_helpers() -> tuple[Callable[..., list[str]], Callable[[Path], list[Path]]]:
    ensure_checkout_import_binding(_REPO_ROOT)
    from rsi_agent.plugins import u_runner as ur  # type: ignore
    return ur._expand_non_ancestor_ro_paths, ur._collect_forbidden_ro_roots


def _is_private_host(host: str) -> bool:
    h = host.strip().lower().rstrip(".")
    return (not h) or h in ("localhost", "127.0.0.1", "::1") or h.endswith((".local", ".internal", ".rsi"))


# --- 2. Controlled Network & Host MCP Research Channels (incl. `web_research` ToolPlugin) ---
def build_research_channels(
    *, workspace: Path, offline: bool = False, public_hosts: Iterable[str] | None = None,
    enable_host_mcp: bool = False, enable_web_research_mcp: bool = True,
    shim_root: Path | None = None, host_source: Path = DEFAULT_HOST_SOURCE,
    agent_python: Path = DEFAULT_AGENT_PYTHON, host_env_file: Path | None = None,
    web_research_bin: Path = DEFAULT_WEB_RESEARCH_BIN, web_research_url: str = DEFAULT_WEB_RESEARCH_URL,
    web_research_token_file: Path = DEFAULT_WEB_RESEARCH_TOKEN_FILE, deadline_epoch: float | None = None,
) -> dict[str, Any]:
    if offline:
        return {"offline": True, "public_hosts": [], "web_search": "disabled", "mcp": {}, "services": []}
    raw = list(DEFAULT_PUBLIC_HOSTS) if public_hosts is None else list(public_hosts)
    hosts = list(dict.fromkeys(h.strip().lower() for h in raw if h and not _is_private_host(h)))
    mcp_cfg, services = {}, []
    if enable_host_mcp:
        ensure_checkout_import_binding(_REPO_ROOT)
        from rsi_agent.mcp_binding import prepare as prepare_mcp  # type: ignore
        eff_shim = shim_root or ensure_checkout_import_binding(_REPO_ROOT, Path(workspace).resolve().parent)
        caps = list(PUBLIC_MCP_CAPS)
        tool_plugins: list[str] = []
        if enable_web_research_mcp:
            tool_plugins.append(WEB_RESEARCH_PLUGIN_SPEC)
            caps.append("web_research")
        cfg: dict[str, Any] = {
            "mcp": {
                "required": True, "tool_capabilities": caps, "tool_plugins": tool_plugins,
                "binding": {"gpu_mib": 0},
                "research_service_python": str(agent_python),
                "research_service_pythonpath": str(eff_shim),
                "web_research_bin": str(web_research_bin),
                "web_research_url": str(web_research_url),
                "web_research_token_file": str(web_research_token_file),
                **({"host_environment_file": str(host_env_file.resolve())} if host_env_file else {}),
            },
            "native": {"python": str(agent_python)},
        }
        prepared = prepare_mcp(workspace, cfg, float(deadline_epoch or (time.time() + 1800)), str(host_source))
        mcp_cfg, services = prepared.get("mcp") or {}, prepared.get("services") or []
    return {"offline": False, "public_hosts": hosts, "web_search": "live" if hosts else "disabled",
            "mcp": mcp_cfg, "services": services, "shim_root": str(eff_shim) if enable_host_mcp else None}


# --- 3. Independent Git Method Workspace (`u-workspace/`) ---
class UWorkspace:
    def __init__(self, root: Path):
        self.root = Path(root).resolve()

    def _git(self, *args: str, cwd: Path | None = None, check: bool = True) -> str:
        proc = subprocess.run(["git", "-C", str(cwd or self.root), *args], capture_output=True, text=True, check=False)
        if check and proc.returncode != 0:
            raise RuntimeError(f"git {' '.join(args)} failed: {proc.stderr.strip() or proc.stdout.strip()}")
        return proc.stdout.strip()

    @staticmethod
    def branch_name(competition: str, round_id: str, evidence_rev: str) -> str:
        return f"trial/{_safe_token(competition)}-{_safe_token(round_id)}-{_safe_token(evidence_rev)}"

    @contextmanager
    def _lock(self):
        lock_p = (self.root / ".git" / "outer_u_workspace.lock") if (self.root / ".git").is_dir() else (self.root.parent / f".{self.root.name}.outer_u_ws.lock")
        lock_p.parent.mkdir(parents=True, exist_ok=True)
        with lock_p.open("a", encoding="utf-8") as fh:
            fcntl.flock(fh, fcntl.LOCK_EX)
            yield

    def _assert_owned(self, *, allow_new: bool = False) -> None:
        marker_p = self.root / WORKSPACE_MARKER
        has_git = (self.root / ".git").exists()
        if marker_p.is_file():
            doc = _read_json(marker_p)
            if isinstance(doc, dict) and doc.get("managed_by") == "outer_u_v3":
                return
            raise ValueError(f"Invalid outer_u_v3 workspace marker: {marker_p}")
        if not allow_new:
            raise ValueError(f"Refusing operation on non-outer_u_v3 workspace (missing {WORKSPACE_MARKER}): {self.root}")
        if has_git:
            raise ValueError(f"Refusing to adopt existing non-U Git repository as u-workspace: {self.root}")
        if self.root.exists() and any(self.root.iterdir()):
            raise ValueError(f"Refusing to initialize u-workspace in non-empty unmanaged directory: {self.root}")

    def _assert_clean_worktree(self) -> None:
        if self._git("status", "--porcelain"):
            raise ValueError(f"Refusing promote/rollback on dirty u-workspace (uncommitted changes present): {self.root}")

    def init(self) -> dict[str, Any]:
        with self._lock():
            self._assert_owned(allow_new=True)
            self.root.mkdir(parents=True, exist_ok=True)
            if not (self.root / ".git").exists():
                self._git("init", "-b", "main")
            marker_p = self.root / WORKSPACE_MARKER
            if not marker_p.exists():
                _write_json_atomic(marker_p, {"schema_version": 1, "managed_by": "outer_u_v3", "created_utc": _utc_now()})
            for sub in ("tools", "memory", "archive"):
                (self.root / sub).mkdir(parents=True, exist_ok=True)
                (self.root / sub / ".gitkeep").touch(exist_ok=True)
            if not (self.root / "METHOD.md").exists():
                (self.root / "METHOD.md").write_text(_STARTER_METHOD_MD, encoding="utf-8")
            if not self._git("rev-parse", "--verify", "HEAD", check=False):
                self._git("add", "-A")
                self._git("-c", "user.name=outer-u", "-c", "user.email=outer-u@local", "commit", "-m", "init u-workspace")
        return self.status()

    def collect_soft_reminders(self, target_dir: Path | None = None) -> list[str]:
        base = Path(target_dir or self.root)
        reminders: list[str] = []
        mp = base / "METHOD.md"
        mtxt = mp.read_text(encoding="utf-8", errors="replace") if mp.is_file() else ""
        if len(mtxt.encode("utf-8")) > METHOD_SOFT_MAX_BYTES:
            reminders.append(f"METHOD.md is {len(mtxt.encode('utf-8'))} B (>{METHOD_SOFT_MAX_BYTES} B soft target); consider pruning to archive/.")
        tdir = base / "tools"
        tools = sorted(p for p in tdir.iterdir() if p.is_file() and not p.name.startswith(".")) if tdir.is_dir() else []
        if len(tools) > TOOLS_SOFT_MAX_COUNT:
            reminders.append(f"tools/ has {len(tools)} scripts (>{TOOLS_SOFT_MAX_COUNT} soft target); consider archiving unused tools.")
        now = time.time()
        for t in tools:
            age_d = (now - t.stat().st_mtime) / 86400.0
            if age_d > TOOL_STALE_DAYS and t.name not in mtxt:
                reminders.append(f"tools/{t.name} is unreferenced in METHOD.md and untouched for {int(age_d)}d.")
        return reminders

    def export_main_snapshot(self, target_dir: Path) -> str:
        """Export committed `main` via `git archive` under lock (never copies dirty working tree)."""
        self.init()
        with self._lock():
            self._assert_owned()
            base_sha = self._git("rev-parse", "main")
            dst = Path(target_dir).resolve()
            if dst.exists():
                shutil.rmtree(dst)
            dst.mkdir(parents=True, exist_ok=True)
            proc = subprocess.run(["git", "-C", str(self.root), "archive", "--format=tar", base_sha], capture_output=True, check=True)
            with tarfile.open(fileobj=io.BytesIO(proc.stdout), mode="r:") as tf:
                for m in tf.getmembers():
                    if m.issym() or m.islnk() or Path(m.name).is_absolute() or ".." in Path(m.name).parts:
                        raise ValueError(f"Unsafe archive member in u-workspace main: {m.name}")
                    out = dst / m.name
                    if m.isdir():
                        out.mkdir(parents=True, exist_ok=True)
                    elif m.isfile():
                        out.parent.mkdir(parents=True, exist_ok=True)
                        with tf.extractfile(m) as src_f:  # type: ignore[union-attr]
                            out.write_bytes(src_f.read())
            return base_sha

    def sync_and_commit_trial(
        self, competition: str, round_id: str, evidence_rev: str, edited_dir: Path, message: str,
        *, base_main_sha: str | None = None,
    ) -> dict[str, Any]:
        self.init()
        with self._lock():
            self._assert_owned()
            branch = self.branch_name(competition, round_id, evidence_rev)
            start_ref = base_main_sha or self._git("rev-parse", "main")
            wt = self.root / ".git" / f"outer-u-wt-{os.getpid()}-{uuid.uuid4().hex[:8]}"
            exists = bool(self._git("rev-parse", "--verify", f"refs/heads/{branch}", check=False))
            self._git("worktree", "add", *([str(wt), branch] if exists else ["-b", branch, str(wt), start_ref]))
            try:
                _copy_tree_no_symlinks(Path(edited_dir), wt, skip_names=frozenset({".git", WORKSPACE_MARKER}))
                if not (wt / WORKSPACE_MARKER).exists():
                    shutil.copy2(self.root / WORKSPACE_MARKER, wt / WORKSPACE_MARKER)
                reminders, committed = self.collect_soft_reminders(wt), False
                if self._git("status", "--porcelain", cwd=wt):
                    self._git("add", "-A", cwd=wt)
                    self._git("-c", "user.name=outer-u", "-c", "user.email=outer-u@local", "commit", "-m", message, cwd=wt)
                    committed = True
                return {"branch": branch, "base_main_sha": start_ref, "committed": committed,
                        "commit_sha": self._git("rev-parse", "HEAD", cwd=wt),
                        "main_sha": self._git("rev-parse", "main"), "soft_reminders": reminders}
            finally:
                self._git("worktree", "remove", "--force", str(wt), check=False)
                shutil.rmtree(wt, ignore_errors=True)

    def promote(self, branch: str) -> dict[str, Any]:
        with self._lock():
            self._assert_owned()
            self._assert_clean_worktree()
            if not branch.startswith("trial/") or not self._git("rev-parse", "--verify", f"refs/heads/{branch}", check=False):
                raise ValueError(f"Invalid or missing trial branch: {branch}")
            prev_main = self._git("rev-parse", "main")
            self._git("checkout", "main")
            self._git("-c", "user.name=outer-u", "-c", "user.email=outer-u@local", "merge", "--no-ff", branch, "-m", f"promote {branch}")
            new_main = self._git("rev-parse", "main")
            with (self.root / ".git" / "outer_u_promotions.jsonl").open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({"ts": _utc_now(), "action": "promote", "branch": branch, "prev_main": prev_main, "new_main": new_main}) + "\n")
            return {"status": "promoted", "branch": branch, "previous_main": prev_main, "new_main": new_main,
                    "soft_reminders": self.collect_soft_reminders()}

    def rollback(self, steps: int = 1) -> dict[str, Any]:
        with self._lock():
            self._assert_owned()
            self._assert_clean_worktree()
            if steps < 1:
                raise ValueError("steps must be >= 1")
            cur_main = self._git("rev-parse", "main")
            log_p = self.root / ".git" / "outer_u_promotions.jsonl"
            stack: list[str] = []
            if log_p.is_file():
                for ln in log_p.read_text(encoding="utf-8").splitlines():
                    if not ln.strip():
                        continue
                    ev = json.loads(ln)
                    if ev.get("action") == "promote" and ev.get("prev_main"):
                        stack.append(ev["prev_main"])
                    elif ev.get("action") == "rollback":
                        for _ in range(int(ev.get("steps") or 1)):
                            if stack:
                                stack.pop()
            if len(stack) < steps:
                raise ValueError(f"Cannot rollback {steps} step(s): only {len(stack)} recorded outer_u_v3 promotion(s)")
            target = stack[-steps]
            self._git("checkout", "main")
            self._git("reset", "--hard", target)
            with log_p.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({"ts": _utc_now(), "action": "rollback", "steps": steps, "prev_main": cur_main, "restored_main": target}) + "\n")
            return {"status": "rolled_back", "previous_main": cur_main, "restored_main": target}

    def status(self) -> dict[str, Any]:
        self._assert_owned()
        branches = [b.strip().lstrip("* ") for b in self._git("branch", "--list", "trial/*", check=False).splitlines() if b.strip()]
        mp = self.root / "METHOD.md"
        return {"root": str(self.root), "main_sha": self._git("rev-parse", "main", check=False),
                "trial_branches": branches, "method_bytes": mp.stat().st_size if mp.is_file() else 0,
                "soft_reminders": self.collect_soft_reminders()}


# --- 5. Fail-Closed `staging/` -> Host `delivery/` Intake Gate ---
def normalize_fingerprint(raw: str) -> str:
    txt = " ".join(str(raw or "").strip().lower().split())
    return txt if re.fullmatch(r"[0-9a-f]{64}", txt) else hashlib.sha256(txt.encode("utf-8")).hexdigest()


def load_holdout_fingerprints(source: Path | Iterable[str] | None) -> tuple[set[str], bool]:
    """Fail-closed holdout loader: returns `(fp_set, configured)`. Missing/empty file raises."""
    if source is None:
        return set(), False
    if isinstance(source, (str, Path)):
        p = Path(source)
        if not p.is_file():
            raise FileNotFoundError(f"Configured holdout fingerprints file not found: {p}")
        raw = p.read_text(encoding="utf-8", errors="replace").strip()
        if not raw:
            raise ValueError(f"Configured holdout fingerprints file is empty: {p}")
        if p.suffix.lower() == ".json":
            doc = json.loads(raw)
            items = doc.get("fingerprints", []) if isinstance(doc, dict) else (doc if isinstance(doc, list) else [])
            fps = {normalize_fingerprint(str(x)) for x in items if str(x).strip()}
        else:
            fps = {normalize_fingerprint(ln) for ln in raw.splitlines() if ln.strip()}
        if not fps:
            raise ValueError(f"Configured holdout fingerprints file yielded zero fingerprints: {p}")
        return fps, True
    fps = {normalize_fingerprint(str(x)) for x in source if str(x).strip()}
    if not fps:
        raise ValueError("Configured holdout_fingerprints iterable is empty")
    return fps, True


def _extract_json_value_fps(obj: Any, fps: set[str], *, parent_key: str = "") -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            ks = str(k).lower()
            if isinstance(v, (str, int)) and any(h in ks for h in _ID_COL_HINTS) and str(v).strip():
                fps.add(normalize_fingerprint(str(v)))
            else:
                _extract_json_value_fps(v, fps, parent_key=ks)
    elif isinstance(obj, list):
        is_id_list = any(h in parent_key for h in _ID_COL_HINTS)
        for item in obj:
            if isinstance(item, (str, int)) and is_id_list and str(item).strip():
                fps.add(normalize_fingerprint(str(item)))
            elif isinstance(item, (dict, list)):
                _extract_json_value_fps(item, fps, parent_key=parent_key)


def _extract_fps_from_bytes(name: str, data: bytes, fps: set[str]) -> None:
    ext = Path(name).suffix.lower()
    if ext == ".parquet":
        try:
            import pyarrow.parquet as pq  # type: ignore
            tbl = pq.read_table(io.BytesIO(data))
            for col in tbl.column_names:
                if any(h in col.lower() for h in _ID_COL_HINTS):
                    for v in tbl[col].to_pylist():
                        if v is not None and str(v).strip():
                            fps.add(normalize_fingerprint(str(v)))
            return
        except Exception:
            try:
                import pandas as pd  # type: ignore
                df = pd.read_parquet(io.BytesIO(data))
                for col in df.columns:
                    if any(h in str(col).lower() for h in _ID_COL_HINTS):
                        for v in df[col].dropna().tolist():
                            if str(v).strip():
                                fps.add(normalize_fingerprint(str(v)))
            except Exception:
                pass
        return
    if ext not in _TEXT_EXTS:
        return
    txt = data.decode("utf-8", errors="replace")
    fps.update(tok.lower() for tok in _SHA256_RE.findall(txt))
    if ext in (".csv", ".tsv"):
        rows = list(csv.reader(txt.splitlines(), delimiter="\t" if ext == ".tsv" else ","))
        if rows:
            id_cols = [i for i, col in enumerate(c.strip().lower() for c in rows[0]) if any(h in col for h in _ID_COL_HINTS)]
            for r in rows[1:]:
                if any(c.strip() for c in r):
                    fps.add(normalize_fingerprint(",".join(c.strip() for c in r)))
                    fps.update(normalize_fingerprint(r[i]) for i in id_cols if i < len(r) and r[i].strip())
    elif ext == ".json":
        try:
            _extract_json_value_fps(json.loads(txt), fps)
        except ValueError:
            pass
    elif ext == ".jsonl":
        for ln in txt.splitlines():
            if ln.strip():
                fps.add(normalize_fingerprint(ln))
                try:
                    _extract_json_value_fps(json.loads(ln), fps)
                except ValueError:
                    pass
    elif ext == ".txt" and any(h in Path(name).name.lower() for h in ("sample", "id", "fingerprint", "split", "val", "dev")):
        fps.update(normalize_fingerprint(ln) for ln in txt.splitlines() if ln.strip())


def _stream_scan_forbid(fh: io.BufferedIOBase | Any, patterns: list[tuple[str, re.Pattern[str]]], where: str) -> list[dict[str, str]]:
    """Stream-scan arbitrarily large text/notebook/ZIP members in 512 KiB overlapping chunks (no 4 MiB bypass)."""
    hits: list[dict[str, str]] = []
    matched: set[str] = set()
    tail = ""
    while True:
        chunk = fh.read(512 * 1024)
        if not chunk:
            break
        text = tail + (chunk.decode("utf-8", errors="replace") if isinstance(chunk, (bytes, bytearray)) else str(chunk))
        for raw_pat, rx in patterns:
            if raw_pat not in matched and rx.search(text):
                matched.add(raw_pat)
                hits.append({"pattern": raw_pat, "where": where})
        if len(matched) == len(patterns):
            break
        tail = text[-4096:]
    return hits


def _scan_asset_forbid_and_fps(
    entry: Path, meta: dict[str, Any], patterns: list[tuple[str, re.Pattern[str]]], collect_fps: bool
) -> tuple[list[dict[str, str]], set[str], list[str]]:
    forbid_hits: list[dict[str, str]] = []
    extra_reasons: list[str] = []
    fps: set[str] = set()
    if collect_fps:
        fps.update(normalize_fingerprint(str(v)) for k in ("sample_fingerprints", "sample_ids", "fingerprints")
                   for v in (meta.get(k) if isinstance(meta.get(k), list) else []) if str(v).strip())
    meta_blob = json.dumps(meta, ensure_ascii=False)
    for raw_pat, rx in patterns:
        if rx.search(entry.name) or rx.search(meta_blob):
            forbid_hits.append({"pattern": raw_pat, "where": "metadata_or_name"})

    scan_files = [entry] if entry.is_file() else [p for p in sorted(entry.rglob("*")) if p.is_file()]
    for f in scan_files:
        rel = f.name if entry.is_file() else f.relative_to(entry).as_posix()
        for raw_pat, rx in patterns:
            if rx.search(rel):
                forbid_hits.append({"pattern": raw_pat, "where": rel})
        ext = f.suffix.lower()
        if ext == ".zip":
            try:
                with zipfile.ZipFile(f, "r") as zf:
                    for info in zf.infolist():
                        if info.is_dir():
                            continue
                        mname = info.filename.lstrip("./")
                        if Path(mname).is_absolute() or ".." in Path(mname).parts:
                            extra_reasons.append("unsafe_zip_member")
                            continue
                        mwhere = f"{rel}!/{mname}"
                        for raw_pat, rx in patterns:
                            if rx.search(mname):
                                forbid_hits.append({"pattern": raw_pat, "where": mwhere})
                        mext = Path(mname).suffix.lower()
                        if mext in _TEXT_EXTS and patterns:
                            with zf.open(info, "r") as zfh:
                                forbid_hits.extend(_stream_scan_forbid(zfh, patterns, mwhere))
                        if collect_fps and (mext in _TEXT_EXTS or mext == ".parquet") and info.file_size <= 32 * 1024 * 1024:
                            _extract_fps_from_bytes(mname, zf.read(info), fps)
            except zipfile.BadZipFile:
                extra_reasons.append("corrupt_zip_archive")
            continue
        if ext in _TEXT_EXTS and patterns:
            with f.open("rb") as fh:
                forbid_hits.extend(_stream_scan_forbid(fh, patterns, rel))
        if collect_fps and (ext in _TEXT_EXTS or ext == ".parquet") and f.stat().st_size <= 32 * 1024 * 1024:
            _extract_fps_from_bytes(f.name, f.read_bytes(), fps)
    return forbid_hits, fps, extra_reasons


def _detect_license(asset: Path, meta: dict[str, Any]) -> tuple[str, bool]:
    declared = str(meta.get("license") or "").strip()
    if not declared and asset.is_dir():
        for name in ("LICENSE", "LICENSE.md", "LICENSE.txt"):
            lp = asset / name
            if lp.is_file() and not lp.is_symlink():
                non_empty = [ln.strip() for ln in lp.read_text(encoding="utf-8", errors="replace")[:400].splitlines() if ln.strip()]
                if non_empty:
                    declared = non_empty[0]
                    break
    norm = declared.lower().strip()
    if not norm:
        return "unspecified", True
    if _RESTRICTIVE_LICENSE_RE.search(norm):
        return declared, True
    if norm in _PERMISSIVE_LICENSES or any(t in norm for t in ("mit license", "apache license", "bsd license")):
        return declared, False
    return declared, True


def intake_staging_to_delivery(
    staging_dir: Path, delivery_dir: Path, *, forbid_patterns: Iterable[str] | None = None,
    holdout_fingerprints: Path | Iterable[str] | None = None, max_overlap_rate: float = 0.0,
) -> dict[str, Any]:
    """Atomically promote clean assets `staging/` -> Host-owned `delivery/`. Zero-tolerance on blacklist & overlap."""
    if float(max_overlap_rate) > 0.0:
        raise ValueError("Known holdout overlap cannot be waived (max_overlap_rate must be 0.0)")
    raw_staging = Path(staging_dir)
    if raw_staging.is_symlink():
        raise ValueError(f"Refusing symlink staging_dir: {raw_staging}")
    staging = raw_staging.resolve()
    delivery = Path(delivery_dir).resolve()
    patterns = [(p, re.compile(p, re.IGNORECASE)) for p in (forbid_patterns or []) if str(p).strip()]
    holdout_set, overlap_configured = load_holdout_fingerprints(holdout_fingerprints)

    manifest_map: dict[str, Any] = {}
    sm_path = staging / "STAGING_MANIFEST.json"
    if sm_path.is_symlink():
        raise ValueError(f"Refusing symlink STAGING_MANIFEST.json: {sm_path}")
    if sm_path.is_file():
        manifest_in = _read_json(sm_path)
        if isinstance(manifest_in, dict) and isinstance(manifest_in.get("assets"), dict):
            manifest_map = manifest_in["assets"]

    # Build fresh atomic delivery directory so NO stale unchecked or previously rejected files ever survive.
    tmp_delivery = delivery.parent / f".{delivery.name}.staging.{os.getpid()}.{uuid.uuid4().hex[:6]}"
    tmp_delivery.mkdir(parents=True, exist_ok=True)
    admitted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []

    try:
        if staging.is_dir():
            for entry in sorted(staging.iterdir()):
                if entry.name == "STAGING_MANIFEST.json" or entry.name.endswith(".meta.json") or entry.name.startswith("."):
                    continue
                sidecar = staging / f"{entry.name}.meta.json"
                if sidecar.is_symlink():
                    rejected.append({"asset_id": entry.name, "status": "rejected", "reasons": ["symlink_not_allowed"]})
                    continue
                try:
                    _assert_no_symlinks_within(entry, staging)
                except ValueError:
                    rejected.append({"asset_id": entry.name, "status": "rejected", "reasons": ["symlink_not_allowed"]})
                    continue
                meta = dict(manifest_map.get(entry.name) or {})
                for mp in (sidecar, entry / "META.json"):
                    if mp.is_file() and not mp.is_symlink():
                        loaded = _read_json(mp)
                        if isinstance(loaded, dict):
                            meta.update(loaded)

                forbid_hits, cand_fps, extra_reasons = _scan_asset_forbid_and_fps(entry, meta, patterns, overlap_configured)
                overlap_count = len(cand_fps & holdout_set) if overlap_configured else 0
                checked = len(cand_fps) if overlap_configured else 0
                overlap_rate = round(overlap_count / checked, 6) if checked else 0.0
                overlap_status = "unconfigured" if not overlap_configured else ("overlap_detected" if overlap_count > 0 else "verified_zero_overlap")
                overlap_stats = {"status": overlap_status, "checked_items": checked, "overlap_count": overlap_count, "overlap_rate": overlap_rate}

                if forbid_hits or overlap_count > 0 or extra_reasons:
                    reasons = list(dict.fromkeys(
                        (["forbid_pattern_match"] if forbid_hits else [])
                        + (["holdout_fingerprint_overlap"] if overlap_count > 0 else [])
                        + extra_reasons
                    ))
                    rejected.append({"asset_id": entry.name, "status": "rejected", "reasons": reasons,
                                     "forbid_hits": forbid_hits[:10], "overlap_stats": overlap_stats})
                    continue

                lic_str, yellow = _detect_license(entry, meta)
                dst_tmp = tmp_delivery / entry.name
                _copy_tree_no_symlinks(entry, dst_tmp, skip_names=frozenset()) if entry.is_dir() else shutil.copy2(entry, dst_tmp)
                src_url = str(meta.get("source_url") or "").strip() or None
                fetched_at = str(meta.get("fetched_at") or "").strip() or None
                missing_prov = [k for k, v in (("source_url", src_url), ("fetched_at", fetched_at)) if v is None]
                admitted.append({
                    "asset_id": entry.name, "status": "admitted", "delivery_path": str(delivery / entry.name),
                    "sha256": _sha256_path(dst_tmp), "source_url": src_url, "fetched_at": fetched_at,
                    "admitted_at": _utc_now(), "provenance_missing": missing_prov,
                    "license": lic_str, "yellow_card": yellow, "tags": [YELLOW_CARD_LICENSE_TAG] if yellow else [],
                    "overlap_stats": overlap_stats,
                })

        _write_json_atomic(tmp_delivery / "DELIVERY_MANIFEST.json", {"schema_version": 1, "updated_utc": _utc_now(), "assets": admitted})
        report = {
            "schema_version": 1, "updated_utc": _utc_now(), "staging_dir": str(staging), "delivery_dir": str(delivery),
            "overlap_check_status": "configured" if overlap_configured else "unconfigured",
            "admitted": admitted, "rejected": rejected,
            "yellow_carded_ids": [a["asset_id"] for a in admitted if a["yellow_card"]],
            "manifest_path": str(delivery / "DELIVERY_MANIFEST.json"),
        }
        _write_json_atomic(tmp_delivery / "INTAKE_REPORT.json", report)
        backup = delivery.parent / f".{delivery.name}.old.{os.getpid()}.{uuid.uuid4().hex[:6]}" if delivery.exists() else None
        if backup is not None:
            delivery.rename(backup)
        tmp_delivery.rename(delivery)
        if backup is not None:
            shutil.rmtree(backup, ignore_errors=True)
        return report
    except BaseException:
        shutil.rmtree(tmp_delivery, ignore_errors=True)
        raise


# --- 1 & 4. Handoff Validation, `NEXT_ROUND_LAUNCH_SPEC.json`, RO Mounts & Versioned Runner ---
def validate_handoff_dir(handoff_dir: Path) -> dict[str, Any]:
    raw_hdir = Path(handoff_dir)
    if raw_hdir.is_symlink():
        return {"ok": False, "errors": [f"Symlink handoff_dir refused: {raw_hdir}"], "goal_bytes": 0, "memory_md_bytes": 0, "paths": {}}
    hdir = raw_hdir.resolve()
    goal_p, m_dir, m_idx, diag_p = hdir / "GOAL.md", hdir / "M", hdir / "M" / "INDEX.md", hdir / "RESIDUAL_DIAGNOSIS.md"
    errors: list[str] = []
    for label, p in (("GOAL.md", goal_p), ("M/", m_dir), ("RESIDUAL_DIAGNOSIS.md", diag_p)):
        try:
            _assert_no_symlinks_within(p, hdir, allow_missing=True)
        except ValueError as exc:
            errors.append(f"{label}: {exc}")
    goal_bytes = goal_p.stat().st_size if (goal_p.is_file() and not goal_p.is_symlink()) else 0
    if not goal_p.is_file() or goal_bytes == 0:
        errors.append("Missing or empty GOAL.md")
    elif goal_bytes > GOAL_MAX_BYTES:
        errors.append(f"GOAL.md exceeds {GOAL_MAX_BYTES} B limit ({goal_bytes} B)")
    mem_bytes = sum(p.stat().st_size for p in m_dir.rglob("*.md") if p.is_file() and not p.is_symlink()) if (m_dir.is_dir() and not m_dir.is_symlink()) else 0
    if not m_idx.is_file() or m_idx.is_symlink():
        errors.append("Missing M/INDEX.md")
    elif mem_bytes >= MEMORY_MAX_BYTES:
        errors.append(f"Total M/*.md ({mem_bytes} B) must be < {MEMORY_MAX_BYTES} B")
    return {"ok": not errors, "errors": errors, "goal_bytes": goal_bytes, "memory_md_bytes": mem_bytes,
            "paths": {"goal_md": str(goal_p) if goal_p.is_file() else None, "m_path": str(m_dir) if m_dir.is_dir() else None,
                      "residual_diagnosis": str(diag_p) if diag_p.is_file() else None}}


def build_next_round_launch_args(
    *, competition: str, handoff_dir: Path, baseline_dir: Path, next_run_dir: Path | None = None,
    forbid_patterns: Iterable[str] | None = None, base_launch_spec: dict[str, Any] | None = None,
    extra_overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Emit flat `NEXT_ROUND_LAUNCH_SPEC.json` (directly parseable by `launch_competition_rsi.py --spec`) + `NEXT_ROUND_LAUNCH_ARGS.json`."""
    if Path(handoff_dir).is_symlink():
        raise ValueError(f"Symlink handoff_dir refused: {handoff_dir}")
    hdir = Path(handoff_dir).resolve()
    spec: dict[str, Any] = {
        k: base_launch_spec[k] for k in _TRUSTED_SPEC_CARRY_KEYS
        if isinstance(base_launch_spec, dict) and base_launch_spec.get(k) not in (None, "", [])
    }
    merged_forbids = list(dict.fromkeys([
        *(list(base_launch_spec.get("forbid_pattern") or []) if isinstance(base_launch_spec, dict) else []),
        *(list(forbid_patterns or [])),
    ]))
    eff_run_dir = Path(next_run_dir).resolve() if next_run_dir else (hdir / "next_run").resolve()
    spec.update({
        "competition": competition,
        "run_dir": str(eff_run_dir),
        "goal_md": str(_assert_no_symlinks_within(hdir / "GOAL.md", hdir)),
        "m_path": str(_assert_no_symlinks_within(hdir / "M", hdir)),
        "baseline_dir": str(Path(baseline_dir).resolve()),
    })
    diag_p = hdir / "RESIDUAL_DIAGNOSIS.md"
    if diag_p.is_file():
        spec["residual_diagnosis"] = str(_assert_no_symlinks_within(diag_p, hdir))
    if merged_forbids:
        spec["forbid_pattern"] = merged_forbids
    if isinstance(extra_overrides, dict):
        spec.update(extra_overrides)
    # Hard anti-dual-U invariant: force `off` so `launch_competition_rsi.py` never spawns legacy `ExecStopPost`.
    spec["post_round_u_mode"] = "off"
    if spec.get("residual_diagnosis"):
        spec.pop("competition_tree", None)

    spec_path = hdir / "NEXT_ROUND_LAUNCH_SPEC.json"
    _write_json_atomic(spec_path, spec)
    cli_args = ["--spec", str(spec_path), "--post-round-u-mode", "off"]
    payload = {
        "schema_version": 1, "generated_utc": _utc_now(), "post_round_u_mode": "off",
        "launch_spec_path": str(spec_path), "launch_spec": spec, "cli_args": cli_args,
    }
    _write_json_atomic(hdir / "NEXT_ROUND_LAUNCH_ARGS.json", payload)
    return payload


def _discover_sensitive_descendants(root: Path) -> list[Path]:
    found: list[Path] = []
    if not root.is_dir() or root.is_symlink():
        return found
    for dp, dns, fns in os.walk(root, followlinks=False):
        dp_p = Path(dp)
        for name in list(dns):
            low = name.lower()
            if "zhitaoz" in low or low in (".kaggle", "web-research-gateway"):
                found.append((dp_p / name).resolve())
                dns.remove(name)
        for name in fns:
            low = name.lower()
            if "zhitaoz" in low or low == "kaggle.json":
                found.append((dp_p / name).resolve())
    return found


def build_readonly_mounts(
    readonly_paths: Iterable[str | Path], workspace: Path, *,
    forbidden_roots: Iterable[str | Path] | None = None,
    holdout_fingerprints: Path | str | None = None,
    host_env_file: Path | str | None = None,
    web_research_token_file: Path | str | None = None,
) -> list[str]:
    """Expand clean non-Docker Linux RO mounts, excluding ALL sensitive/truth/token/zhitaoz paths BEFORE expansion."""
    expand_ro, collect_fb = _load_u_runner_ro_helpers()
    ro_list = [Path(p).expanduser() for p in readonly_paths]
    ws = Path(workspace).resolve()
    tok_p = Path(web_research_token_file or os.environ.get("WEB_RESEARCH_TOKEN_FILE") or DEFAULT_WEB_RESEARCH_TOKEN_FILE).expanduser()
    raw_fb: list[Path] = [
        Path.home() / ".kaggle", Path.home() / ".config" / "kaggle",
        Path.home() / ".config" / "web-research-gateway", tok_p,
        *([] if not isinstance(holdout_fingerprints, (str, Path)) else [Path(holdout_fingerprints).expanduser()]),
        *([] if not host_env_file else [Path(host_env_file).expanduser()]),
        *(Path(p).expanduser() for p in (forbidden_roots or [])),
    ]
    forbidden: list[Path] = []
    for p in raw_fb:
        res = p.resolve()
        if res not in forbidden:
            forbidden.append(res)
    for raw in ro_list:
        res = raw.resolve()
        for fb in (*collect_fb(res), *_discover_sensitive_descendants(res)):
            if fb not in forbidden:
                forbidden.append(fb)
    mounts: list[str] = []
    for raw in ro_list:
        for p in expand_ro(raw, ws, forbidden_roots=forbidden, scan_descendants=True):
            pp = Path(p).resolve()
            if any(pp == fb or pp.is_relative_to(fb) or fb.is_relative_to(pp) for fb in forbidden):
                continue
            if p not in mounts and "zhitaoz" not in p.lower():
                mounts.append(p)
    return mounts


def build_outer_u_native_request(
    *, workspace: Path, evidence_dir: Path, prompt: str, readonly_paths: Iterable[str | Path],
    forbidden_roots: Iterable[str | Path] | None = None,
    holdout_fingerprints: Path | str | None = None,
    web_research_token_file: Path = DEFAULT_WEB_RESEARCH_TOKEN_FILE,
    offline: bool = False, public_hosts: Iterable[str] | None = None,
    enable_host_mcp: bool = False, enable_web_research_mcp: bool = True, shim_root: Path | None = None,
    executor: str = "codex", model_name: str = "gpt-6.2-astra", auth_mode: str = "chatgpt",
    host_source: Path = DEFAULT_HOST_SOURCE, host_python: Path = DEFAULT_HOST_PYTHON, agent_python: Path = DEFAULT_AGENT_PYTHON,
    host_env_file: Path | None = None, gateway_port: int | None = None, deadline_epoch: float | None = None,
) -> dict[str, Any]:
    ws, ev = Path(workspace).resolve(), Path(evidence_dir).resolve()
    ws.mkdir(parents=True, exist_ok=True)
    ev.mkdir(parents=True, exist_ok=True)
    deadline = float(deadline_epoch or (time.time() + 1800.0))
    eff_port = int(gateway_port) if gateway_port is not None else 0
    if eff_port < 0 or eff_port > 65535:
        raise ValueError(f"Invalid gateway_port: {eff_port}")
    needs_gateway = (not offline) and (executor == "claude" or auth_mode == "gateway")
    if needs_gateway and eff_port == 0:
        raise ValueError("Live codex+gateway and claude turns require a valid gateway_port > 0 (never port 0)")
    ch = build_research_channels(
        workspace=ws, offline=offline, public_hosts=public_hosts, enable_host_mcp=enable_host_mcp,
        enable_web_research_mcp=enable_web_research_mcp, shim_root=shim_root,
        host_source=host_source, agent_python=agent_python, host_env_file=host_env_file,
        web_research_token_file=web_research_token_file, deadline_epoch=deadline,
    )
    py_exe = agent_python if agent_python.is_file() else Path(sys.executable)
    native_cfg: dict[str, Any] = {
        "executor": executor, "host_source": str(Path(host_source).resolve()), "host_python": str(host_python),
        "python": str(py_exe), "python_bin": str(py_exe.parent), "threads": 4, "memory_gib": 16, "cpu_slot": 0,
        "public_hosts": ch["public_hosts"], "readonly_paths": [], "strict_readonly_mounts": True,
        "codex": str(DEFAULT_CODEX_BIN), "claude": str(DEFAULT_CLAUDE_BIN),
        **({"extra_env": {"PYTHONPATH": ch["shim_root"]}} if ch.get("shim_root") else {}),
    }
    if executor == "codex" and auth_mode == "chatgpt" and (Path.home() / ".codex" / "auth.json").is_file():
        native_cfg["codex_auth_file"] = str(Path.home() / ".codex" / "auth.json")
    schema = {"type": "object", "properties": {"summary": {"type": "string"}, "actions": {"type": "array", "items": {"type": "string"}},
              "method_updated": {"type": "boolean"}}, "required": ["summary", "actions", "method_updated"], "additionalProperties": False}
    ro_mounts = build_readonly_mounts(
        readonly_paths, ws, forbidden_roots=forbidden_roots,
        holdout_fingerprints=holdout_fingerprints, host_env_file=host_env_file,
        web_research_token_file=web_research_token_file,
    )
    if ch.get("shim_root"):
        for p_ro in (Path(ch["shim_root"]).resolve(), _KA_DIR, _locate_rsi_skills_dir(_REPO_ROOT)):
            if p_ro is not None and p_ro.exists() and str(p_ro) not in ro_mounts:
                ro_mounts.append(str(p_ro))
    return {
        "schema_version": 1, "workspace": str(ws), "evidence": str(ev), "prompt": prompt, "session": str(uuid.uuid4()),
        "resume": False, "deadline_epoch": deadline, "offline": ch["offline"], "web_search": ch["web_search"], "native": native_cfg,
        "cli": {"model": model_name, "auth_mode": auth_mode, "tools": "Read,Edit,Write,Bash,Glob,Grep",
                "allowed_tools": "Read,Edit,Write,Bash,Glob,Grep", "disallowed_tools": "Agent,Task,TeamCreate,TeamDelete,SendMessage",
                "max_turns": 40, "max_output_tokens": 32768, "json_schema": schema, "output_path": str(ws / "OUTER_U_SUMMARY.json")},
        "readonly": ro_mounts,
        "model_gateway": ({"port": eff_port, "owner": "outer-u-v3"} if eff_port > 0 else None),
        "mcp": ch["mcp"], "services": ch["services"],
    }


def _extract_forbids_from_config(cfg: dict[str, Any]) -> list[str]:
    cmd = (cfg.get("delivery_validation") or {}).get("command") or []
    tokens = shlex.split(cmd) if isinstance(cmd, str) else [str(x) for x in cmd]
    out: list[str] = []
    for i, tok in enumerate(tokens):
        if tok == "--forbid-pattern" and i + 1 < len(tokens):
            out.append(tokens[i + 1])
        elif tok.startswith("--forbid-pattern="):
            out.append(tok.split("=", 1)[1])
    return out


def _collect_run_snapshot(run_dir: Path | None, late_lb_updates: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    snap: dict[str, Any] = {"run_dir": str(run_dir) if run_dir else None, "late_lb_updates": list(late_lb_updates or [])}
    if not run_dir:
        return snap
    raw = Path(run_dir).resolve()
    if (raw / "run" / "RESULT.json").is_file() or (raw / "LAUNCH_SPEC.json").is_file():
        outer, inner = raw, (raw / "run" if (raw / "run").is_dir() else raw)
    elif raw.name == "run" and (raw.parent / "LAUNCH_SPEC.json").is_file():
        outer, inner = raw.parent, raw
    else:
        outer, inner = raw, raw
    res, ledger = _read_json(inner / "RESULT.json"), _read_json(inner / "control" / "MID_LEDGER.json")
    launch_spec = _read_json(outer / "LAUNCH_SPEC.json")
    cfg = _read_json(inner / "CONFIG.json")
    if isinstance(res, dict):
        sel = res.get("selection") or {}
        snap.update({"run_status": res.get("status"), "selected_candidate": sel.get("candidate_id"),
                     "lines": [{"line_id": ln.get("line_id"), "task_id": ln.get("task_id"), "status": ln.get("status")}
                               for ln in ((res.get("research_process") or {}).get("lines") or [])]})
    if isinstance(ledger, dict):
        snap["mid_items"] = [{"key": k, "phase": v.get("phase"), "submission_ref": v.get("submission_ref"),
                              "public_score": v.get("public_score"), "error": (str(v.get("error") or "")[:120] or None)}
                             for k, v in (ledger.get("items") or {}).items() if isinstance(v, dict)]
    if isinstance(launch_spec, dict):
        snap["base_launch_spec"] = launch_spec
    elif isinstance(cfg, dict):
        forbids = _extract_forbids_from_config(cfg)
        snap["base_launch_spec"] = {
            **({"forbid_pattern": forbids} if forbids else {}),
            **({"score_command": (cfg.get("evaluation") or {}).get("command")} if (cfg.get("evaluation") or {}).get("command") else {}),
            **({"forbidden_symlink_root": cfg.get("forbidden_symlink_roots")} if cfg.get("forbidden_symlink_roots") else {}),
        }
    return snap


def _offline_stub_turn(competition: str, round_id: str, evidence_rev: str, handoff_dir: Path, trial_dir: Path, snapshot: dict[str, Any]) -> dict[str, Any]:
    (handoff_dir / "M").mkdir(parents=True, exist_ok=True)
    late = snapshot.get("late_lb_updates") or []
    scored = ", ".join(f"{x.get('submission_ref')}={x.get('public_score')}" for x in late if x.get("public_score") is not None) or "pending_late_lb"
    cand = snapshot.get("selected_candidate") or "unknown"
    (handoff_dir / "GOAL.md").write_text(
        f"# Next Round Goal — {competition} (after {round_id}/{evidence_rev})\n\n"
        f"- Authoritative evidence rev: `{evidence_rev}` (late LB: `{scored}`; prior selected: `{cand}`).\n"
        f"- Keep local dev fold-safe; verify runtime activation before Kaggle MID; enforce `--post-round-u-mode off`.\n", encoding="utf-8")
    (handoff_dir / "M" / "INDEX.md").write_text(
        f"# Competition Memory — {competition}\n\n- `{round_id}/{evidence_rev}`: selected `{cand}`, late LB: `{scored}`.\n"
        f"- Never infer module ablation from flat ON/OFF scores without runtime activation logs.\n", encoding="utf-8")
    (handoff_dir / "RESIDUAL_DIAGNOSIS.md").write_text(
        f"# Residual Diagnosis — {competition} ({round_id} / {evidence_rev})\n\n"
        f"- MID items: {len(snapshot.get('mid_items') or [])}; late LB records: {len(late)}; lines: {len(snapshot.get('lines') or [])}\n", encoding="utf-8")
    note = trial_dir / "memory" / f"{_safe_token(round_id)}_{_safe_token(evidence_rev)}.md"
    note.parent.mkdir(parents=True, exist_ok=True)
    note.write_text(f"# Outer U Note ({round_id}/{evidence_rev})\n- Late LB: {scored}\n", encoding="utf-8")
    return {"summary": f"Offline stub synthesized handoff for {competition} {round_id} ({evidence_rev}).",
            "actions": ["write_handoff", "record_trial_note"], "method_updated": True}


def _rev_sort_key(rev: str) -> tuple[int, int, str]:
    m = re.search(r"(\d+)$", str(rev or "").strip())
    return (1, int(m.group(1)), str(rev)) if m else (0, 0, str(rev))


def _next_attempt_dir(rev_root: Path) -> tuple[int, Path]:
    rev_root.mkdir(parents=True, exist_ok=True)
    nums = [int(m.group(1)) for p in rev_root.iterdir() if p.is_dir() and (m := re.fullmatch(r"attempt_(\d+)", p.name))]
    nxt = (max(nums) + 1) if nums else 1
    ad = rev_root / f"attempt_{nxt:02d}"
    ad.mkdir(parents=True, exist_ok=False)
    return nxt, ad


def run_outer_u_turn(
    *, competition: str, round_id: str, evidence_rev: str, out_dir: Path, u_workspace_dir: Path, baseline_dir: Path,
    run_dir: Path | None = None, next_run_dir: Path | None = None, staging_dir: Path | None = None,
    forbid_patterns: Iterable[str] | None = None, holdout_fingerprints: Path | Iterable[str] | None = None,
    late_lb_updates: list[dict[str, Any]] | None = None, base_launch_spec: dict[str, Any] | None = None,
    readonly_paths: Iterable[str | Path] | None = None, forbidden_roots: Iterable[str | Path] | None = None,
    offline: bool = False, public_hosts: Iterable[str] | None = None,
    enable_host_mcp: bool = False, enable_web_research_mcp: bool = True,
    web_research_token_file: Path = DEFAULT_WEB_RESEARCH_TOKEN_FILE,
    executor: str = "codex", model_name: str = "gpt-6.2-astra", auth_mode: str = "chatgpt",
    host_source: Path = DEFAULT_HOST_SOURCE, host_python: Path = DEFAULT_HOST_PYTHON, agent_python: Path = DEFAULT_AGENT_PYTHON,
    host_env_file: Path | None = None, gateway_port: int | None = None,
    turn_runner: Callable[[dict[str, Any], Path, Path], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    out_root = Path(out_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    shim_root = ensure_checkout_import_binding(_REPO_ROOT, out_root)
    run_mode = "custom_runner" if turn_runner is not None else ("offline_stub" if offline else "live")
    comp_tok, round_tok, rev_tok = _safe_token(competition), _safe_token(round_id), _safe_token(evidence_rev)
    scope_dir = out_root / run_mode / comp_tok / round_tok
    scope_dir.mkdir(parents=True, exist_ok=True)
    trigger_key = f"{run_mode}::{competition}::{round_id}::{evidence_rev}"
    scope_key = f"{run_mode}::{competition}::{round_id}"
    receipt_path = scope_dir / f"OUTER_U_RECEIPT_{rev_tok}.json"
    index_path = out_root / "OUTER_U_RECEIPTS_INDEX.json"

    with (out_root / ".outer_u_v3.lock").open("a", encoding="utf-8") as lock_f:
        fcntl.flock(lock_f, fcntl.LOCK_EX)
        idx = _read_json(index_path) if index_path.is_file() else {}
        idx = idx if isinstance(idx, dict) else {}
        revs = idx.setdefault("revisions", {})
        if receipt_path.is_file():
            existing = _read_json(receipt_path) or {}
            if existing.get("status") == "executed" and (
                existing.get("run_mode"), existing.get("competition"), existing.get("round_id"), existing.get("evidence_rev")
            ) == (run_mode, competition, round_id, evidence_rev):
                return {"status": "already_completed", "run_mode": run_mode, "competition": competition,
                        "round_id": round_id, "evidence_rev": evidence_rev, "receipt_path": str(receipt_path),
                        "existing_receipt": existing}

        # Fail-closed validation of holdout_fingerprints BEFORE starting any turn.
        load_holdout_fingerprints(holdout_fingerprints)

        rev_root = scope_dir / "revs" / rev_tok
        attempt_num, attempt_dir = _next_attempt_dir(rev_root)
        sandbox_ws = attempt_dir / "sandbox"
        handoff_dir = sandbox_ws / "handoff"
        default_staging_dir = handoff_dir / "staging"
        trial_dir = sandbox_ws / "trial_method"
        evidence_dir = attempt_dir / "evidence"
        host_delivery_dir = rev_root / "host_delivery"  # Host-exclusive: outside sandbox writable root!
        for d in (handoff_dir, default_staging_dir, evidence_dir):
            d.mkdir(parents=True, exist_ok=True)

        ws_mgr = UWorkspace(u_workspace_dir)
        base_main_sha = ws_mgr.export_main_snapshot(trial_dir)
        snapshot = _collect_run_snapshot(Path(run_dir).resolve() if run_dir else None, late_lb_updates=late_lb_updates)
        snapshot_path = evidence_dir / "EVIDENCE_SNAPSHOT.json"
        _write_json_atomic(snapshot_path, snapshot)
        eff_spec = base_launch_spec if base_launch_spec is not None else snapshot.get("base_launch_spec")
        eff_staging_hint = Path(staging_dir) if staging_dir else default_staging_dir
        ro_inputs = [
            *list(readonly_paths or []),
            *([Path(run_dir).resolve()] if run_dir else []),
            snapshot_path,
        ]
        eff_forbidden_roots = [
            *list(forbidden_roots or []),
            *(list(eff_spec.get("forbidden_symlink_root") or []) if isinstance(eff_spec, dict) else []),
        ]
        ro_hint_lines = "".join(f"  - {Path(p).resolve()}\n" for p in ([*list(readonly_paths or []), *([Path(run_dir).resolve()] if run_dir else [])]))
        prompt = (
            f"{(trial_dir / 'METHOD.md').read_text(encoding='utf-8', errors='replace')}\n\n"
            f"## Trigger\n- competition: {competition}\n- round_id: {round_id}\n- evidence_rev: {evidence_rev}\n- attempt: {attempt_num}\n"
            f"- GOAL.md target (<=2 KB): {handoff_dir / 'GOAL.md'}\n"
            f"- M/INDEX.md target (<15 KB total M): {handoff_dir / 'M' / 'INDEX.md'}\n"
            f"- RESIDUAL_DIAGNOSIS.md target: {handoff_dir / 'RESIDUAL_DIAGNOSIS.md'}\n"
            f"- staging_dir (place staged assets here): {eff_staging_hint}\n"
            f"- trial_method_dir (branch {ws_mgr.branch_name(competition, round_id, evidence_rev)}, base {base_main_sha[:10]}): {trial_dir}\n"
            f"- snapshot: {snapshot_path}\n"
            + (f"- readonly_inputs:\n{ro_hint_lines}" if ro_hint_lines else "")
        )

        budget = None
        eff_gw_port = int(gateway_port) if gateway_port is not None else 0
        eff_deadline: float | None = None
        try:
            if run_mode == "live":
                import rsi_agent  # type: ignore
                if Path(rsi_agent.__file__).resolve().parent != _KA_DIR:
                    raise RuntimeError(f"Checkout binding violated: rsi_agent resolved to {rsi_agent.__file__}")
                if eff_gw_port == 0:
                    api_key = os.environ.get("KAGGLE_AUTO_API_KEY") or os.environ.get("KAGGLE_PHANROUTER_API_KEY") or ""
                    if (executor == "claude" or auth_mode == "gateway") and not api_key:
                        raise ValueError("Live codex+gateway / claude requires --gateway-port > 0 or KAGGLE_AUTO_API_KEY for managed ModelBudget")
                    from rsi_agent.director_budget import ModelBudget  # type: ignore
                    now = time.time()
                    eff_deadline = now + 1800.0
                    m_cfg = {"name": model_name, "auth_mode": auth_mode, "max_output_tokens": 32768}
                    budget = ModelBudget(attempt_dir / "budget", {"started_epoch": now, "model": m_cfg, "director_model": m_cfg,
                                         "budget": {"deadline_epoch": eff_deadline, "model_requests": None, "request_bytes": None,
                                                    "max_output_tokens": 32768, "gpu_seconds": 0}})
                    eff_gw_port = budget.start(api_key or "codex-subscription-local")
                    budget.owner_models["outer-u-v3"] = m_cfg
                    budget.owner_phases["outer-u-v3"] = "outer_u"
                    budget.owner_deadlines["outer-u-v3"] = eff_deadline
                    budget.owner_workspaces["outer-u-v3"] = str(sandbox_ws)
                if eff_gw_port <= 0:
                    raise ValueError("Live native turn requires a bound gateway port > 0")

            request = build_outer_u_native_request(
                workspace=sandbox_ws, evidence_dir=evidence_dir, prompt=prompt, readonly_paths=ro_inputs,
                forbidden_roots=eff_forbidden_roots, holdout_fingerprints=holdout_fingerprints if isinstance(holdout_fingerprints, (str, Path)) else None,
                web_research_token_file=web_research_token_file, offline=offline, public_hosts=public_hosts,
                enable_host_mcp=enable_host_mcp, enable_web_research_mcp=enable_web_research_mcp, shim_root=shim_root,
                executor=executor, model_name=model_name, auth_mode=auth_mode, host_source=host_source,
                host_python=host_python, agent_python=agent_python, host_env_file=host_env_file, gateway_port=eff_gw_port or None,
                deadline_epoch=eff_deadline,
            )
            _write_json_atomic(evidence_dir / "OUTER_U_REQUEST.json", request)

            if turn_runner is not None:
                res_raw = turn_runner(request, handoff_dir, trial_dir)
                if isinstance(res_raw, tuple) and len(res_raw) == 2:
                    rc, turn_summary = int(res_raw[0]), res_raw[1]
                else:
                    rc, turn_summary = (int(res_raw.get("exit_code", 0)) if isinstance(res_raw, dict) else 0), res_raw
            elif offline:
                rc = 0
                turn_summary = _offline_stub_turn(competition, round_id, evidence_rev, handoff_dir, trial_dir, snapshot)
            else:
                from rsi_agent import director_native  # type: ignore
                rc = int(director_native.run_native_turn(host_source, request, evidence_dir, host_python=host_python))
                turn_summary = _read_json(Path(request["cli"]["output_path"])) or {"exit_code": rc}
        finally:
            if budget is not None:
                budget.close()

        hcheck = validate_handoff_dir(handoff_dir) if rc == 0 else {"ok": False, "errors": [f"Turn exited with code {rc}"], "goal_bytes": 0, "memory_md_bytes": 0, "paths": {}}
        if rc != 0 or not hcheck["ok"]:
            fail_rec = {
                "schema_version": 1, "status": "failed", "run_mode": run_mode, "competition": competition,
                "round_id": round_id, "evidence_rev": evidence_rev, "attempt": attempt_num, "exit_code": rc or 1,
                "completed_utc": _utc_now(), "evidence_dir": str(evidence_dir),
                "handoff_validation": hcheck, "turn_summary": turn_summary,
            }
            _write_json_atomic(attempt_dir / "ATTEMPT_RECEIPT.json", fail_rec)
            return {"status": "failed", "run_mode": run_mode, "competition": competition, "round_id": round_id,
                    "evidence_rev": evidence_rev, "attempt": attempt_num, "exit_code": fail_rec["exit_code"],
                    "attempt_receipt_path": str(attempt_dir / "ATTEMPT_RECEIPT.json"), "receipt": fail_rec}

        # Publish ONLY after turn & handoff succeed: commit trial (from base_main_sha), atomic Host delivery, launch spec, receipt.
        trial_commit = ws_mgr.sync_and_commit_trial(
            competition, round_id, evidence_rev, trial_dir,
            f"outer-u {competition} {round_id} {evidence_rev}", base_main_sha=base_main_sha,
        )
        eff_forbids = list(dict.fromkeys([
            *(list(eff_spec.get("forbid_pattern") or []) if isinstance(eff_spec, dict) else []),
            *(list(forbid_patterns or [])),
        ]))
        intake = intake_staging_to_delivery(
            eff_staging_hint, host_delivery_dir, forbid_patterns=eff_forbids, holdout_fingerprints=holdout_fingerprints,
        )
        largs = build_next_round_launch_args(
            competition=competition, handoff_dir=handoff_dir, baseline_dir=baseline_dir,
            next_run_dir=next_run_dir, forbid_patterns=eff_forbids, base_launch_spec=eff_spec,
        )
        receipt = {
            "schema_version": 1, "status": "executed", "run_mode": run_mode, "competition": competition,
            "round_id": round_id, "evidence_rev": evidence_rev, "turn_mode": run_mode, "attempt": attempt_num,
            "exit_code": 0, "completed_utc": _utc_now(), "offline": bool(offline),
            "public_hosts": request["native"]["public_hosts"], "readonly_mount_count": len(request["readonly"]),
            "handoff_dir": str(handoff_dir), "host_delivery_dir": str(host_delivery_dir), "evidence_dir": str(evidence_dir),
            "handoff_validation": hcheck,
            "next_round_launch_spec_path": largs["launch_spec_path"],
            "next_round_launch_args_path": str(handoff_dir / "NEXT_ROUND_LAUNCH_ARGS.json"),
            "post_round_u_mode": largs["post_round_u_mode"], "u_workspace": trial_commit, "intake": intake, "turn_summary": turn_summary,
        }
        _write_json_atomic(attempt_dir / "ATTEMPT_RECEIPT.json", receipt)
        _write_json_atomic(receipt_path, receipt)
        revs[trigger_key] = {
            "run_mode": run_mode, "competition": competition, "round_id": round_id, "evidence_rev": evidence_rev,
            "status": "executed", "attempt": attempt_num, "receipt_path": str(receipt_path), "completed_utc": receipt["completed_utc"],
        }
        latest_map = idx.setdefault("latest_succeeded", {})
        prev_latest = latest_map.get(scope_key)
        if not isinstance(prev_latest, dict) or _rev_sort_key(evidence_rev) >= _rev_sort_key(str(prev_latest.get("evidence_rev") or "")):
            latest_map[scope_key] = {"evidence_rev": evidence_rev, "receipt_path": str(receipt_path), "completed_utc": receipt["completed_utc"]}
        _write_json_atomic(index_path, idx)
        return {"status": "executed", "run_mode": run_mode, "competition": competition, "round_id": round_id,
                "evidence_rev": evidence_rev, "turn_mode": run_mode, "attempt": attempt_num,
                "receipt_path": str(receipt_path), "receipt": receipt}
