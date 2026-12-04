"""Minimal Autonomous Outer Agent U (V3) for RSI Competition Profile.

Bypass entry alongside legacy `u_runner.py` (without mutating its 23-probe pipeline):
1. Reuses `director_native.run_native_turn` + `u_runner` RO mount expansion (no Docker).
2. Controlled network & research channels (public hosts, Host MCP, local `web-research`) + `--offline`.
3. Standalone Git method workspace (`u-workspace/`) with `trial/` isolation, `promote`/`rollback`, soft reminders.
4. Versioned `(competition, round_id, evidence_rev)` receipts (`flock`) + forced `--post-round-u-mode off`.
5. Lightweight `staging/` -> `delivery/` intake gate: hard-blocks ONLY blacklist & holdout overlap; yellow-cards unclear/NC licenses.
"""
from __future__ import annotations

import csv, fcntl, hashlib, importlib.util, json, os, re, shutil, subprocess, sys, time, uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable

_KA_DIR = Path(__file__).resolve().parent
if str(_KA_DIR) not in sys.path:
    sys.path.insert(0, str(_KA_DIR))

GOAL_MAX_BYTES, MEMORY_MAX_BYTES = 2048, 15360
METHOD_SOFT_MAX_BYTES, TOOLS_SOFT_MAX_COUNT, TOOL_STALE_DAYS = 4096, 8, 30
YELLOW_CARD_LICENSE_TAG = "needs_license_audit_before_final_award"

DEFAULT_PUBLIC_HOSTS: tuple[str, ...] = (
    "www.kaggle.com", "kaggle.com", "github.com", "raw.githubusercontent.com", "api.github.com",
    "arxiv.org", "export.arxiv.org", "api.openalex.org", "huggingface.co", "pypi.org",
    "files.pythonhosted.org", "semanticscholar.org",
)
DEFAULT_WEB_RESEARCH_BIN = Path("/home/zengzhitao/.local/bin/web-research")
DEFAULT_WEB_RESEARCH_URL = "http://127.0.0.1:18795"
DEFAULT_HOST_SOURCE = Path("/mnt/disk1/zengzhitao/rsi-lab/rsi-research-host")
DEFAULT_HOST_PYTHON = Path("/mnt/disk1/zengzhitao/rsi-lab/rsi-research-host/.venv/bin/python")
DEFAULT_AGENT_PYTHON = Path("/mnt/disk1/zengzhitao/rsi-lab/rsi-system-agent/.venv/bin/python")
DEFAULT_CODEX_BIN = Path("/home/zengzhitao/.local/bin/codex")
DEFAULT_CLAUDE_BIN = Path("/usr/local/node-v20.20.2/lib/node_modules/@anthropic-ai/claude-code/bin/claude.exe")
PUBLIC_MCP_CAPS = ("web_search", "web_fetch", "paper_search", "deep_research", "kaggle_read", "public_sources", "public_asset")

_SHA256_RE = re.compile(r"\b[0-9a-fA-F]{64}\b")
_TEXT_EXTS = frozenset({".py", ".ipynb", ".json", ".jsonl", ".yaml", ".yml", ".toml", ".md", ".txt", ".csv", ".tsv", ".sh", ".cfg", ".ini"})
_ID_COL_HINTS = ("id", "sample", "spectrum", "inchi", "smiles", "prompt", "fingerprint", "sha256", "key")
_PERMISSIVE_LICENSES = frozenset({"mit", "apache-2.0", "apache 2.0", "apache2", "bsd", "bsd-2-clause", "bsd-3-clause", "isc", "cc0", "cc0-1.0", "cc-by-4.0", "cc by 4.0", "unlicense", "public domain", "mpl-2.0"})
_RESTRICTIVE_LICENSE_RE = re.compile(r"\b(?:cc[- ]?by[- ]?nc|nc-sa|non[- ]?commercial|gpl|agpl|proprietary|research[- ]?only|unknown|unspecified|custom)\b", re.I)
_STARTER_METHOD_MD = (
    "# Outer Agent U Method (V3)\n\n"
    "- Diagnose root causes from authoritative round evidence and late-arriving Public LB scores.\n"
    "- Keep `GOAL.md <= 2 KB`, total `M/*.md < 15 KB`, and `RESIDUAL_DIAGNOSIS.md` grounded in real evidence IDs.\n"
    "- Stage reusable code/notebooks/data in `staging/` with provenance metadata (`source_url`, `license`, `fetched_at`).\n"
    "- Propose method/tool edits only on your isolated `trial/` branch; never overwrite `main`.\n"
)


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
    try:
        from rsi_agent.plugins import u_runner as ur  # type: ignore
        return ur._expand_non_ancestor_ro_paths, ur._collect_forbidden_ro_roots
    except Exception:
        mod_path = _KA_DIR / "plugins" / "u_runner.py"
        spec = importlib.util.spec_from_file_location("_outer_u_v3_ur_helpers", mod_path)
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod._expand_non_ancestor_ro_paths, mod._collect_forbidden_ro_roots


def _is_private_host(host: str) -> bool:
    h = host.strip().lower().rstrip(".")
    return (not h) or h in ("localhost", "127.0.0.1", "::1") or h.endswith((".local", ".internal", ".rsi"))


# --- 2. Controlled Network & Research Channels ---
def build_research_channels(
    *, workspace: Path, offline: bool = False, public_hosts: Iterable[str] | None = None,
    enable_host_mcp: bool = False, host_source: Path = DEFAULT_HOST_SOURCE,
    agent_python: Path = DEFAULT_AGENT_PYTHON, host_env_file: Path | None = None,
    web_research_bin: Path = DEFAULT_WEB_RESEARCH_BIN, web_research_url: str = DEFAULT_WEB_RESEARCH_URL,
    deadline_epoch: float | None = None,
) -> dict[str, Any]:
    if offline:
        return {"offline": True, "public_hosts": [], "web_search": "disabled", "mcp": {}, "services": [],
                "web_research": {"enabled": False, "reason": "offline"}}
    raw = list(DEFAULT_PUBLIC_HOSTS) if public_hosts is None else list(public_hosts)
    hosts = list(dict.fromkeys(h.strip().lower() for h in raw if h and not _is_private_host(h)))
    mcp_cfg, services = {}, []
    if enable_host_mcp:
        try:
            from rsi_agent.mcp_binding import prepare as prepare_mcp  # type: ignore
        except Exception:
            import mcp_binding  # type: ignore
            prepare_mcp = mcp_binding.prepare
        cfg = {
            "mcp": {
                "required": True, "tool_capabilities": list(PUBLIC_MCP_CAPS), "binding": {"gpu_mib": 0},
                "research_service_python": str(agent_python), "research_service_pythonpath": str(_KA_DIR),
                **({"host_environment_file": str(host_env_file.resolve())} if host_env_file else {}),
            },
            "native": {"python": str(agent_python)},
        }
        prepared = prepare_mcp(workspace, cfg, float(deadline_epoch or (time.time() + 1800)), str(host_source))
        mcp_cfg, services = prepared.get("mcp") or {}, prepared.get("services") or []
    return {
        "offline": False, "public_hosts": hosts, "web_search": "live" if hosts else "disabled",
        "mcp": mcp_cfg, "services": services,
        "web_research": {"enabled": web_research_bin.is_file(), "binary": str(web_research_bin),
                         "gateway_url": web_research_url, "host_only": True},
    }


def invoke_web_research(
    prompt: str, *, provider: str = "chatgpt_pro", slug: str = "outer-u", offline: bool = False,
    web_research_bin: Path = DEFAULT_WEB_RESEARCH_BIN, gateway_url: str = DEFAULT_WEB_RESEARCH_URL, timeout: int = 300,
) -> dict[str, Any]:
    if offline:
        return {"ok": False, "status": "offline_disabled"}
    if not web_research_bin.is_file():
        return {"ok": False, "status": "binary_missing", "binary": str(web_research_bin)}
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith("KAGGLE_")}
    env["WEB_RESEARCH_GATEWAY_URL"] = gateway_url
    cmd = [str(web_research_bin), "--url", gateway_url, "run", "--provider", provider, "--slug", _safe_token(slug), "--prompt", prompt, "--json"]
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=timeout, check=False)
    try:
        parsed = json.loads(proc.stdout) if proc.stdout.strip() else None
    except ValueError:
        parsed = None
    return {"ok": proc.returncode == 0, "returncode": proc.returncode, "result": parsed, "stderr": proc.stderr[-500:]}


def _copy_clean_tree(src: Path, dst: Path) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    for c in list(dst.iterdir()):
        if c.name != ".git":
            shutil.rmtree(c) if c.is_dir() else c.unlink()
    for c in sorted(src.iterdir()):
        if c.name != ".git" and not c.is_symlink():
            shutil.copytree(c, dst / c.name, symlinks=False) if c.is_dir() else shutil.copy2(c, dst / c.name)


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

    def init(self) -> dict[str, Any]:
        self.root.mkdir(parents=True, exist_ok=True)
        if not (self.root / ".git").exists():
            self._git("init", "-b", "main")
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
        self.init()
        _copy_clean_tree(self.root, Path(target_dir).resolve())
        return self._git("rev-parse", "main")

    def sync_and_commit_trial(self, competition: str, round_id: str, evidence_rev: str, edited_dir: Path, message: str) -> dict[str, Any]:
        self.init()
        branch = self.branch_name(competition, round_id, evidence_rev)
        wt = self.root / ".git" / f"outer-u-wt-{os.getpid()}-{uuid.uuid4().hex[:8]}"
        exists = bool(self._git("rev-parse", "--verify", f"refs/heads/{branch}", check=False))
        self._git("worktree", "add", *([str(wt), branch] if exists else ["-b", branch, str(wt), "main"]))
        try:
            _copy_clean_tree(Path(edited_dir).resolve(), wt)
            reminders, committed = self.collect_soft_reminders(wt), False
            if self._git("status", "--porcelain", cwd=wt):
                self._git("add", "-A", cwd=wt)
                self._git("-c", "user.name=outer-u", "-c", "user.email=outer-u@local", "commit", "-m", message, cwd=wt)
                committed = True
            return {"branch": branch, "committed": committed, "commit_sha": self._git("rev-parse", "HEAD", cwd=wt),
                    "main_sha": self._git("rev-parse", "main"), "soft_reminders": reminders}
        finally:
            self._git("worktree", "remove", "--force", str(wt), check=False)
            shutil.rmtree(wt, ignore_errors=True)

    def promote(self, branch: str) -> dict[str, Any]:
        self.init()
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
        self.init()
        if steps < 1:
            raise ValueError("steps must be >= 1")
        cur_main, target = self._git("rev-parse", "main"), None
        log_p = self.root / ".git" / "outer_u_promotions.jsonl"
        if log_p.is_file():
            stack: list[str] = []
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
            if len(stack) >= steps:
                target = stack[-steps]
        target = target or self._git("rev-parse", f"main~{steps}")
        self._git("checkout", "main")
        self._git("reset", "--hard", target)
        with log_p.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"ts": _utc_now(), "action": "rollback", "steps": steps, "prev_main": cur_main, "restored_main": target}) + "\n")
        return {"status": "rolled_back", "previous_main": cur_main, "restored_main": target}

    def status(self) -> dict[str, Any]:
        branches = [b.strip().lstrip("* ") for b in self._git("branch", "--list", "trial/*", check=False).splitlines() if b.strip()]
        mp = self.root / "METHOD.md"
        return {"root": str(self.root), "main_sha": self._git("rev-parse", "main", check=False),
                "trial_branches": branches, "method_bytes": mp.stat().st_size if mp.is_file() else 0,
                "soft_reminders": self.collect_soft_reminders()}


# --- 5. Lightweight `staging/` -> `delivery/` Intake Gate (~100 lines) ---
def normalize_fingerprint(raw: str) -> str:
    txt = " ".join(str(raw or "").strip().lower().split())
    return txt if re.fullmatch(r"[0-9a-f]{64}", txt) else hashlib.sha256(txt.encode("utf-8")).hexdigest()


def load_holdout_fingerprints(source: Path | Iterable[str] | None) -> set[str]:
    if source is None:
        return set()
    if isinstance(source, (str, Path)):
        p = Path(source)
        if not p.is_file():
            return set()
        raw = p.read_text(encoding="utf-8", errors="replace").strip()
        if not raw:
            return set()
        if p.suffix.lower() == ".json":
            doc = json.loads(raw)
            items = doc.get("fingerprints", []) if isinstance(doc, dict) else (doc if isinstance(doc, list) else [])
            return {normalize_fingerprint(str(x)) for x in items if str(x).strip()}
        return {normalize_fingerprint(ln) for ln in raw.splitlines() if ln.strip()}
    return {normalize_fingerprint(str(x)) for x in source if str(x).strip()}


def _extract_asset_fingerprints(asset: Path, meta: dict[str, Any]) -> set[str]:
    fps = {normalize_fingerprint(str(v)) for k in ("sample_fingerprints", "sample_ids", "fingerprints")
           for v in (meta.get(k) if isinstance(meta.get(k), list) else []) if str(v).strip()}
    files = [asset] if asset.is_file() else [p for p in sorted(asset.rglob("*")) if p.is_file() and not p.is_symlink()]
    for f in files:
        ext = f.suffix.lower()
        if ext not in _TEXT_EXTS or f.stat().st_size > 8 * 1024 * 1024:
            continue
        txt = f.read_text(encoding="utf-8", errors="replace")
        fps.update(tok.lower() for tok in _SHA256_RE.findall(txt))
        if ext in (".csv", ".tsv"):
            rows = list(csv.reader(txt.splitlines(), delimiter="\t" if ext == ".tsv" else ","))
            if rows:
                id_cols = [i for i, col in enumerate(c.strip().lower() for c in rows[0]) if any(h in col for h in _ID_COL_HINTS)]
                for r in rows[1:]:
                    if any(c.strip() for c in r):
                        fps.add(normalize_fingerprint(",".join(c.strip() for c in r)))
                        fps.update(normalize_fingerprint(r[i]) for i in id_cols if i < len(r) and r[i].strip())
        elif ext == ".jsonl":
            for ln in txt.splitlines():
                if ln.strip():
                    fps.add(normalize_fingerprint(ln))
                    try:
                        obj = json.loads(ln)
                    except ValueError:
                        continue
                    if isinstance(obj, dict):
                        fps.update(normalize_fingerprint(str(v)) for k, v in obj.items()
                                   if isinstance(v, (str, int)) and any(h in k.lower() for h in _ID_COL_HINTS))
        elif ext == ".txt" and any(h in f.name.lower() for h in ("sample", "id", "fingerprint", "split", "val", "dev")):
            fps.update(normalize_fingerprint(ln) for ln in txt.splitlines() if ln.strip())
    return fps


def _detect_license(asset: Path, meta: dict[str, Any]) -> tuple[str, bool]:
    declared = str(meta.get("license") or "").strip()
    if not declared and asset.is_dir():
        for name in ("LICENSE", "LICENSE.md", "LICENSE.txt"):
            if (asset / name).is_file():
                declared = (asset / name).read_text(encoding="utf-8", errors="replace")[:400].splitlines()[0].strip()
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
    """Promote `staging/` -> `delivery/`. Hard-blocks ONLY competition blacklist & holdout overlap."""
    staging, delivery = Path(staging_dir).resolve(), Path(delivery_dir).resolve()
    delivery.mkdir(parents=True, exist_ok=True)
    patterns = [(p, re.compile(p, re.IGNORECASE)) for p in (forbid_patterns or []) if str(p).strip()]
    holdout_set = load_holdout_fingerprints(holdout_fingerprints)
    manifest_in = _read_json(staging / "STAGING_MANIFEST.json")
    manifest_map = manifest_in.get("assets", {}) if isinstance(manifest_in, dict) and isinstance(manifest_in.get("assets"), dict) else {}
    admitted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []

    if staging.is_dir():
        for entry in sorted(staging.iterdir()):
            if entry.name == "STAGING_MANIFEST.json" or entry.name.endswith(".meta.json") or entry.name.startswith("."):
                continue
            if entry.is_symlink() or (entry.is_dir() and any(p.is_symlink() for p in entry.rglob("*"))):
                rejected.append({"asset_id": entry.name, "status": "rejected", "reasons": ["symlink_not_allowed"]})
                continue
            meta = dict(manifest_map.get(entry.name) or {})
            for mp in (staging / f"{entry.name}.meta.json", entry / "META.json"):
                if mp.is_file() and isinstance(_read_json(mp), dict):
                    meta.update(_read_json(mp))

            # Hard Block 1: Competition blacklist (`forbid_patterns`); NO global license whitelist.
            forbid_hits: list[dict[str, str]] = []
            meta_blob = json.dumps(meta, ensure_ascii=False)
            for raw_pat, rx in patterns:
                if rx.search(entry.name) or rx.search(meta_blob):
                    forbid_hits.append({"pattern": raw_pat, "where": "metadata_or_name"})
            scan_files = [entry] if entry.is_file() else [p for p in sorted(entry.rglob("*")) if p.is_file() and not p.is_symlink()]
            for f in scan_files:
                rel = f.name if entry.is_file() else f.relative_to(entry).as_posix()
                txt = f.read_text(encoding="utf-8", errors="replace") if (f.suffix.lower() in _TEXT_EXTS and f.stat().st_size <= 4 * 1024 * 1024) else ""
                for raw_pat, rx in patterns:
                    if rx.search(rel) or (txt and rx.search(txt)):
                        forbid_hits.append({"pattern": raw_pat, "where": rel})

            # Hard Block 2: Host holdout/private-truth overlap (aggregate counts & rate ONLY; zero raw truth returned).
            cand_fps = _extract_asset_fingerprints(entry, meta) if holdout_set else set()
            overlap_count, checked = (len(cand_fps & holdout_set), len(cand_fps)) if holdout_set else (0, 0)
            overlap_rate = round(overlap_count / checked, 6) if checked else 0.0
            overlap_stats = {"checked_items": checked, "overlap_count": overlap_count, "overlap_rate": overlap_rate}
            overlap_blocked = bool(overlap_count > 0 and (max_overlap_rate <= 0.0 or overlap_rate > max_overlap_rate))

            if forbid_hits or overlap_blocked:
                reasons = (["forbid_pattern_match"] if forbid_hits else []) + (["holdout_fingerprint_overlap"] if overlap_blocked else [])
                rejected.append({"asset_id": entry.name, "status": "rejected", "reasons": reasons,
                                 "forbid_hits": forbid_hits[:10], "overlap_stats": overlap_stats})
                continue

            lic_str, yellow = _detect_license(entry, meta)
            dst = delivery / entry.name
            if dst.exists():
                shutil.rmtree(dst) if dst.is_dir() else dst.unlink()
            shutil.copytree(entry, dst, symlinks=False) if entry.is_dir() else shutil.copy2(entry, dst)
            admitted.append({
                "asset_id": entry.name, "status": "admitted", "delivery_path": str(dst), "sha256": _sha256_path(dst),
                "source_url": str(meta.get("source_url") or ""), "timestamp_utc": str(meta.get("fetched_at") or _utc_now()),
                "license": lic_str, "yellow_card": yellow, "tags": [YELLOW_CARD_LICENSE_TAG] if yellow else [],
                "overlap_stats": overlap_stats,
            })

    manifest_path = delivery / "DELIVERY_MANIFEST.json"
    _write_json_atomic(manifest_path, {"schema_version": 1, "updated_utc": _utc_now(), "assets": admitted})
    report = {
        "schema_version": 1, "updated_utc": _utc_now(), "staging_dir": str(staging), "delivery_dir": str(delivery),
        "admitted": admitted, "rejected": rejected,
        "yellow_carded_ids": [a["asset_id"] for a in admitted if a["yellow_card"]], "manifest_path": str(manifest_path),
    }
    _write_json_atomic(delivery / "INTAKE_REPORT.json", report)
    return report


# --- 1 & 4. Handoff Validation, Launch Args, RO Mounts & Versioned Runner ---
def validate_handoff_dir(handoff_dir: Path) -> dict[str, Any]:
    hdir = Path(handoff_dir).resolve()
    goal_p, m_dir, m_idx, diag_p = hdir / "GOAL.md", hdir / "M", hdir / "M" / "INDEX.md", hdir / "RESIDUAL_DIAGNOSIS.md"
    errors: list[str] = []
    goal_bytes = goal_p.stat().st_size if goal_p.is_file() else 0
    if not goal_p.is_file() or goal_bytes == 0:
        errors.append("Missing or empty GOAL.md")
    elif goal_bytes > GOAL_MAX_BYTES:
        errors.append(f"GOAL.md exceeds {GOAL_MAX_BYTES} B limit ({goal_bytes} B)")
    mem_bytes = sum(p.stat().st_size for p in m_dir.rglob("*.md") if p.is_file()) if m_dir.is_dir() else 0
    if not m_idx.is_file():
        errors.append("Missing M/INDEX.md")
    elif mem_bytes >= MEMORY_MAX_BYTES:
        errors.append(f"Total M/*.md ({mem_bytes} B) must be < {MEMORY_MAX_BYTES} B")
    return {"ok": not errors, "errors": errors, "goal_bytes": goal_bytes, "memory_md_bytes": mem_bytes,
            "paths": {"goal_md": str(goal_p) if goal_p.is_file() else None, "m_path": str(m_dir) if m_dir.is_dir() else None,
                      "residual_diagnosis": str(diag_p) if diag_p.is_file() else None}}


def build_next_round_launch_args(
    *, competition: str, handoff_dir: Path, baseline_dir: Path, forbid_patterns: Iterable[str] | None = None,
    base_launch_spec: dict[str, Any] | None = None, extra_overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    hdir = Path(handoff_dir).resolve()
    carry = ("metric", "mode", "submission_filename", "discussions_brief", "target_sota", "public_sota_score",
             "public_sota_ref", "t0_public_score", "require_sota_sources", "anchor_readonly_path", "forbidden_symlink_root", "rule")
    spec: dict[str, Any] = {k: base_launch_spec[k] for k in carry if isinstance(base_launch_spec, dict) and base_launch_spec.get(k) not in (None, "", [])}
    merged_forbids = list(dict.fromkeys([*(list(base_launch_spec.get("forbid_pattern") or []) if isinstance(base_launch_spec, dict) else []), *(list(forbid_patterns or []))]))
    spec.update({"competition": competition, "goal_md": str((hdir / "GOAL.md").resolve()),
                 "m_path": str((hdir / "M").resolve()), "baseline_dir": str(Path(baseline_dir).resolve())})
    if (hdir / "RESIDUAL_DIAGNOSIS.md").is_file():
        spec["residual_diagnosis"] = str((hdir / "RESIDUAL_DIAGNOSIS.md").resolve())
    if merged_forbids:
        spec["forbid_pattern"] = merged_forbids
    if isinstance(extra_overrides, dict):
        spec.update(extra_overrides)
    # Hard anti-dual-U invariant: force `off` so `launch_competition_rsi.py` never spawns legacy `ExecStopPost`.
    spec["post_round_u_mode"] = "off"
    if spec.get("residual_diagnosis"):
        spec.pop("competition_tree", None)

    cli_args = ["--competition", str(spec["competition"]), "--m-path", str(spec["m_path"]),
                "--goal-md", str(spec["goal_md"]), "--baseline-dir", str(spec["baseline_dir"]),
                "--post-round-u-mode", "off"]
    for key, flag in (("residual_diagnosis", "--residual-diagnosis"), ("discussions_brief", "--discussions-brief"),
                      ("target_sota", "--target-sota"), ("public_sota_score", "--public-sota-score"), ("public_sota_ref", "--public-sota-ref")):
        if spec.get(key) not in (None, ""):
            cli_args.extend([flag, str(spec[key])])
    for pat in spec.get("forbid_pattern", []):
        cli_args.extend(["--forbid-pattern", str(pat)])
    for anch in spec.get("anchor_readonly_path", []):
        cli_args.extend(["--anchor-readonly-path", str(anch)])
    payload = {"schema_version": 1, "generated_utc": _utc_now(), "post_round_u_mode": "off", "launch_spec": spec, "cli_args": cli_args}
    _write_json_atomic(hdir / "NEXT_ROUND_LAUNCH_ARGS.json", payload)
    return payload


def build_readonly_mounts(readonly_paths: Iterable[str | Path], workspace: Path, *, forbidden_roots: Iterable[str | Path] | None = None) -> list[str]:
    expand_ro, collect_fb = _load_u_runner_ro_helpers()
    ws = Path(workspace).resolve()
    forbidden = list(dict.fromkeys(Path(p).expanduser().resolve() for p in (Path.home() / ".kaggle", Path.home() / ".config" / "kaggle", *(forbidden_roots or []))))
    for raw in readonly_paths:
        for fb in collect_fb(Path(raw).expanduser().resolve()):
            if fb not in forbidden:
                forbidden.append(fb)
    mounts: list[str] = []
    for raw in readonly_paths:
        for p in expand_ro(raw, ws, forbidden_roots=forbidden, scan_descendants=True):
            if p not in mounts and "zhitaoz" not in p.lower():
                mounts.append(p)
    return mounts


def build_outer_u_native_request(
    *, workspace: Path, evidence_dir: Path, prompt: str, readonly_paths: Iterable[str | Path],
    forbidden_roots: Iterable[str | Path] | None = None, offline: bool = False, public_hosts: Iterable[str] | None = None,
    enable_host_mcp: bool = False, executor: str = "codex", model_name: str = "gpt-6.2-astra", auth_mode: str = "chatgpt",
    host_source: Path = DEFAULT_HOST_SOURCE, host_python: Path = DEFAULT_HOST_PYTHON, agent_python: Path = DEFAULT_AGENT_PYTHON,
    host_env_file: Path | None = None, gateway_port: int = 0, deadline_epoch: float | None = None,
) -> dict[str, Any]:
    ws, ev = Path(workspace).resolve(), Path(evidence_dir).resolve()
    ws.mkdir(parents=True, exist_ok=True)
    ev.mkdir(parents=True, exist_ok=True)
    deadline = float(deadline_epoch or (time.time() + 1800.0))
    ch = build_research_channels(workspace=ws, offline=offline, public_hosts=public_hosts, enable_host_mcp=enable_host_mcp,
                                 host_source=host_source, agent_python=agent_python, host_env_file=host_env_file, deadline_epoch=deadline)
    py_exe = agent_python if agent_python.is_file() else Path(sys.executable)
    native_cfg: dict[str, Any] = {
        "executor": executor, "host_source": str(Path(host_source).resolve()), "host_python": str(host_python),
        "python": str(py_exe), "python_bin": str(py_exe.parent), "threads": 4, "memory_gib": 16, "cpu_slot": 0,
        "public_hosts": ch["public_hosts"], "readonly_paths": [], "strict_readonly_mounts": True,
        "codex": str(DEFAULT_CODEX_BIN), "claude": str(DEFAULT_CLAUDE_BIN),
    }
    if executor == "codex" and auth_mode == "chatgpt" and (Path.home() / ".codex" / "auth.json").is_file():
        native_cfg["codex_auth_file"] = str(Path.home() / ".codex" / "auth.json")
    schema = {"type": "object", "properties": {"summary": {"type": "string"}, "actions": {"type": "array", "items": {"type": "string"}},
              "method_updated": {"type": "boolean"}}, "required": ["summary", "actions", "method_updated"], "additionalProperties": False}
    return {
        "schema_version": 1, "workspace": str(ws), "evidence": str(ev), "prompt": prompt, "session": str(uuid.uuid4()),
        "resume": False, "deadline_epoch": deadline, "offline": ch["offline"], "web_search": ch["web_search"], "native": native_cfg,
        "cli": {"model": model_name, "auth_mode": auth_mode, "tools": "Read,Edit,Write,Bash,Glob,Grep",
                "allowed_tools": "Read,Edit,Write,Bash,Glob,Grep", "disallowed_tools": "Agent,Task,TeamCreate,TeamDelete,SendMessage",
                "max_turns": 40, "max_output_tokens": 32768, "json_schema": schema, "output_path": str(ws / "OUTER_U_SUMMARY.json")},
        "readonly": build_readonly_mounts(readonly_paths, ws, forbidden_roots=forbidden_roots),
        "model_gateway": {"port": int(gateway_port), "owner": "outer-u-v3"},
        "mcp": ch["mcp"], "services": ch["services"], "research_channels": ch["web_research"],
    }


def _collect_run_snapshot(run_dir: Path | None, late_lb_updates: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    snap: dict[str, Any] = {"run_dir": str(run_dir) if run_dir else None, "late_lb_updates": list(late_lb_updates or [])}
    if not run_dir:
        return snap
    inner = (run_dir / "run") if (run_dir / "run" / "RESULT.json").is_file() else run_dir
    res, ledger, launch_spec = _read_json(inner / "RESULT.json"), _read_json(inner / "control" / "MID_LEDGER.json"), _read_json(run_dir / "LAUNCH_SPEC.json")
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


def run_outer_u_turn(
    *, competition: str, round_id: str, evidence_rev: str, out_dir: Path, u_workspace_dir: Path, baseline_dir: Path,
    run_dir: Path | None = None, staging_dir: Path | None = None, forbid_patterns: Iterable[str] | None = None,
    holdout_fingerprints: Path | Iterable[str] | None = None, late_lb_updates: list[dict[str, Any]] | None = None,
    base_launch_spec: dict[str, Any] | None = None, readonly_paths: Iterable[str | Path] | None = None,
    forbidden_roots: Iterable[str | Path] | None = None, offline: bool = False, public_hosts: Iterable[str] | None = None,
    enable_host_mcp: bool = False, executor: str = "codex", model_name: str = "gpt-6.2-astra", auth_mode: str = "chatgpt",
    host_source: Path = DEFAULT_HOST_SOURCE, host_python: Path = DEFAULT_HOST_PYTHON, agent_python: Path = DEFAULT_AGENT_PYTHON,
    host_env_file: Path | None = None, gateway_port: int = 0,
    turn_runner: Callable[[dict[str, Any], Path, Path], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    out_root = Path(out_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    rev_tok, trigger_key = _safe_token(evidence_rev), f"{competition}::{round_id}::{evidence_rev}"
    receipt_path, index_path = out_root / f"OUTER_U_RECEIPT_{rev_tok}.json", out_root / "OUTER_U_RECEIPTS_INDEX.json"

    with (out_root / ".outer_u_v3.lock").open("a", encoding="utf-8") as lock_f:
        fcntl.flock(lock_f, fcntl.LOCK_EX)
        idx = _read_json(index_path) if index_path.is_file() else {}
        idx = idx if isinstance(idx, dict) else {}
        revs = idx.setdefault("revisions", {})
        indexed = revs.get(trigger_key)
        cand_receipt = Path(indexed["receipt_path"]) if isinstance(indexed, dict) and indexed.get("receipt_path") else receipt_path
        existing = _read_json(cand_receipt) if cand_receipt.is_file() else None
        if isinstance(existing, dict) and existing.get("status") == "executed" and (
            existing.get("competition"), existing.get("round_id"), existing.get("evidence_rev")
        ) == (competition, round_id, evidence_rev):
            return {"status": "already_completed", "competition": competition, "round_id": round_id,
                    "evidence_rev": evidence_rev, "receipt_path": str(cand_receipt), "existing_receipt": existing}
        if isinstance(existing, dict) and (existing.get("competition"), existing.get("round_id")) != (competition, round_id):
            receipt_path = out_root / f"OUTER_U_RECEIPT_{_safe_token(round_id)}_{rev_tok}.json"

        rev_dir = out_root / "revs" / f"{_safe_token(round_id)}_{rev_tok}"
        handoff_dir, evidence_dir, delivery_dir, trial_dir = rev_dir / "handoff", rev_dir / "evidence", rev_dir / "delivery", rev_dir / "trial_method"
        handoff_dir.mkdir(parents=True, exist_ok=True)
        evidence_dir.mkdir(parents=True, exist_ok=True)
        ws_mgr = UWorkspace(u_workspace_dir)
        base_main = ws_mgr.export_main_snapshot(trial_dir)
        snapshot = _collect_run_snapshot(Path(run_dir).resolve() if run_dir else None, late_lb_updates=late_lb_updates)
        _write_json_atomic(evidence_dir / "EVIDENCE_SNAPSHOT.json", snapshot)
        eff_spec = base_launch_spec if base_launch_spec is not None else snapshot.get("base_launch_spec")
        ro_inputs = [*list(readonly_paths or []), *([Path(run_dir).resolve()] if run_dir else [])]
        prompt = (
            f"{(trial_dir / 'METHOD.md').read_text(encoding='utf-8', errors='replace')}\n\n"
            f"## Trigger\n- competition: {competition}\n- round_id: {round_id}\n- evidence_rev: {evidence_rev}\n"
            f"- handoff_dir: {handoff_dir}\n- trial_method_dir (branch {ws_mgr.branch_name(competition, round_id, evidence_rev)}, base {base_main[:10]}): {trial_dir}\n"
            f"- snapshot: {evidence_dir / 'EVIDENCE_SNAPSHOT.json'}\n"
        )
        request = build_outer_u_native_request(
            workspace=rev_dir, evidence_dir=evidence_dir, prompt=prompt, readonly_paths=ro_inputs,
            forbidden_roots=forbidden_roots, offline=offline, public_hosts=public_hosts, enable_host_mcp=enable_host_mcp,
            executor=executor, model_name=model_name, auth_mode=auth_mode, host_source=host_source,
            host_python=host_python, agent_python=agent_python, host_env_file=host_env_file, gateway_port=gateway_port,
        )
        _write_json_atomic(evidence_dir / "OUTER_U_REQUEST.json", request)

        if turn_runner is not None:
            turn_mode, turn_summary, rc = "custom_runner", turn_runner(request, handoff_dir, trial_dir), 0
        elif offline:
            turn_mode, rc = "offline_stub", 0
            turn_summary = _offline_stub_turn(competition, round_id, evidence_rev, handoff_dir, trial_dir, snapshot)
        else:
            turn_mode = "native_live"
            import director_native  # type: ignore
            rc = director_native.run_native_turn(host_source, request, evidence_dir, host_python=host_python)
            turn_summary = _read_json(Path(request["cli"]["output_path"])) or {"exit_code": rc}

        trial_commit = ws_mgr.sync_and_commit_trial(competition, round_id, evidence_rev, trial_dir, f"outer-u {competition} {round_id} {evidence_rev}")
        eff_forbids = list(dict.fromkeys([*(list(eff_spec.get("forbid_pattern") or []) if isinstance(eff_spec, dict) else []), *(list(forbid_patterns or []))]))
        intake = intake_staging_to_delivery(Path(staging_dir).resolve() if staging_dir else (handoff_dir / "staging"),
                                            delivery_dir, forbid_patterns=eff_forbids, holdout_fingerprints=holdout_fingerprints)
        hcheck = validate_handoff_dir(handoff_dir)
        largs = build_next_round_launch_args(competition=competition, handoff_dir=handoff_dir, baseline_dir=baseline_dir,
                                             forbid_patterns=eff_forbids, base_launch_spec=eff_spec)
        receipt = {
            "schema_version": 1, "status": "executed" if (rc == 0 and hcheck["ok"]) else "failed",
            "competition": competition, "round_id": round_id, "evidence_rev": evidence_rev, "turn_mode": turn_mode,
            "exit_code": rc, "completed_utc": _utc_now(), "offline": bool(offline),
            "public_hosts": request["native"]["public_hosts"], "readonly_mount_count": len(request["readonly"]),
            "handoff_dir": str(handoff_dir), "handoff_validation": hcheck,
            "next_round_launch_args_path": str(handoff_dir / "NEXT_ROUND_LAUNCH_ARGS.json"),
            "post_round_u_mode": largs["post_round_u_mode"], "u_workspace": trial_commit, "intake": intake, "turn_summary": turn_summary,
        }
        _write_json_atomic(receipt_path, receipt)
        revs[trigger_key] = {"competition": competition, "round_id": round_id, "evidence_rev": evidence_rev,
                             "status": receipt["status"], "turn_mode": turn_mode, "receipt_path": str(receipt_path), "completed_utc": receipt["completed_utc"]}
        idx["latest_key"] = trigger_key
        _write_json_atomic(index_path, idx)
        return {"status": receipt["status"], "competition": competition, "round_id": round_id,
                "evidence_rev": evidence_rev, "turn_mode": turn_mode, "receipt_path": str(receipt_path), "receipt": receipt}
