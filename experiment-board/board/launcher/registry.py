"""Target catalog discovery, declarative Darvin manifest loader, and clean seed helpers."""

from __future__ import annotations

import fcntl
import hashlib
import json
import logging
import math
import os
import re
from board.launcher import astra63
from board.quota import (
    DEFAULT_PERSONAL_RESERVE_CREDITS,
    ROUTE_PERSONAL_THEN_RSI,
    default_reserve_for_window,
    export_pool_routing_catalog,
)
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from board.tree_handoff import (
    discover_published_trees,
    resolve_u_local_dir_state,
    u_local_part_revoked,
)
from board.launcher.host import resolve_runner_capabilities
from board.launcher.memory import (
    build_target_memory_sources,
    normalize_trusted_direction,
    sanitize_public_memory_sources,
)
from board.launcher.schema import (
    _CARRYOVER_MOUNT_TOKENS,
    _BATCH_LLM_PARAMS,
    _BORROW_LARGE_GPU_THRESHOLD_GB,
    _BORROW_MAX_UTIL_PCT,
    _BORROW_MIN_FREE_LARGE_GB,
    _BORROW_MIN_FREE_SMALL_GB,
    _DARVIN_JUDGE_PRESET_OPTIONS,
    _DEFAULT_DARVIN_JUDGE_PRESET,
    _DEFAULT_PROXY_URL,
    _KAGGLE_MAIN_ACCOUNT,
    _KNOWN_MODELS,
    _L2_PROXY_PRESETS,
    _PARAM_BY_KEY,
    _PARAM_GROUPS,
    _PARAM_SCHEMA_LIST,
    _SAFE_ACCOUNT_RE,
    _compute_gen2_artifact_hash,
    _contract_forbids_platform_submission,
    _resolve_task_timeouts,
    _validate_timeout_value,
    _stop_semantics_for_line,
)
from board.launcher.store import (
    _GW_KEY_VARS,
    _SEARCH_KEY_VARS,
    _atomic_write_json,
    _natural_sort_key,
    _probe_python_binary,
    _read_json_safe,
    _read_yaml_safe,
    _safe_resolve_under,
    _telemetry_freshness,
)

_LOGGER = logging.getLogger(__name__)
_DARVIN_MANIFEST_SCHEMA_VERSION = "darvin-launcher-targets/v1"
_DISALLOWED_PATH_CHARS = ("\x00", "\n", "\r")
_PY_BASENAME_RE = re.compile(r"^python3?(?:\.\d+)*$")
_PY3_BASENAME_RE = re.compile(r"^python3(?:\.\d+)*$")
_ALLOWED_GPU_POLICIES = frozenset({"disabled", "optional", "required"})
_ALLOWED_AUTH_LOCKS = frozenset({"gateway", "subscription"})
_ALLOWED_GW_KEYS = frozenset({"darvin", "word"})


_TOOL_DEFAULT_KEYS = (
    "l1_max_calls_per_run", "alt_worker_max_calls", "dr_max_per_run",
    "dr_default_provider", "dr_allowed_providers", "dr_allow_follow_up",
    "batch_llm_enabled", *_BATCH_LLM_PARAMS,
)


def _resolve_kaggle_trusted_direction(
    doc: Dict[str, Any],
    task_dir: Path,
) -> Tuple[Optional[int], str, Optional[str]]:
    """Resolve Kaggle direction by cross-checking task contract direction against VALIDATION_LOCK.json."""
    contract_dir = normalize_trusted_direction(doc.get("direction") if "direction" in doc else doc.get("metric_direction"))
    lock_dir: Optional[int] = None
    lock_candidates: List[Path] = []
    val_root = doc.get("validation_root")
    if isinstance(val_root, str) and val_root.strip():
        lock_candidates.append(Path(val_root.strip()) / "VALIDATION_LOCK.json")
    lock_candidates.append(task_dir / "VALIDATION_LOCK.json")
    lock_candidates.append(task_dir / "validation" / "VALIDATION_LOCK.json")
    for cand in lock_candidates:
        ldoc = _read_json_safe(cand)
        if isinstance(ldoc, dict):
            raw_ld = ldoc.get("direction") if "direction" in ldoc else ldoc.get("metric_direction")
            parsed_ld = normalize_trusted_direction(raw_ld)
            if parsed_ld is not None:
                lock_dir = parsed_ld
                break

    if contract_dir is not None and lock_dir is not None and contract_dir != lock_dir:
        return (
            None,
            "conflict",
            f"赛题契约 direction ({contract_dir}) 与 VALIDATION_LOCK direction ({lock_dir}) 冲突，已关闭自动择优",
        )
    if lock_dir is not None:
        return lock_dir, "validation_lock", None
    if contract_dir is not None:
        return contract_dir, "contract", None
    return (
        None,
        "unknown",
        "赛题契约与 VALIDATION_LOCK 均缺少可信 direction 声明，已关闭自动择优，请手动选择起点",
    )


def _extract_valid_task_timeout_defaults(raw_doc: Any) -> Dict[str, int]:
    """Extract per-field valid integer timeout defaults from `eval_timeouts` / top-level fields (NEW-P1-8).

    Never reads KaggleBridge stage `timeouts` as local eval timeouts; validates against contract bounds.
    """
    out: Dict[str, int] = {}
    if not isinstance(raw_doc, dict):
        return out
    t_sub = raw_doc.get("eval_timeouts") if isinstance(raw_doc.get("eval_timeouts"), dict) else {}
    for field_name in ("score_timeout", "delivery_timeout"):
        if field_name in t_sub:
            val = t_sub.get(field_name)
        elif field_name in raw_doc:
            val = raw_doc.get(field_name)
        else:
            continue
        try:
            out[field_name] = _validate_timeout_value(field_name, val)
        except ValueError:
            continue
    return out


def _extract_frozen_timeout(lp: Any, field_name: str) -> Optional[int]:
    """Extract a frozen integer timeout from LAUNCH_POLICY.json for catalog resumable_runs (NEW-P2-3)."""
    if not isinstance(lp, dict):
        return None
    tb = lp.get("timing_budget") if isinstance(lp.get("timing_budget"), dict) else {}
    raw = tb.get(field_name) if field_name in tb else lp.get(field_name)
    try:
        return _validate_timeout_value(field_name, raw)
    except ValueError:
        return None


def _seed_issue(doc: Dict[str, Any]) -> Optional[str]:
    # Mirror the Host Type C lock gate when choosing the default and clean skeleton.
    if doc.get("type") == "type_c" and doc.get("validation_root") and doc.get("t0_dev_score") is not None:
        lock = _read_json_safe(Path(doc["validation_root"]) / "VALIDATION_LOCK.json") or {}
        baseline = lock.get("t0_baseline")
        score = baseline.get("dev_score") if isinstance(baseline, dict) else None
        if type(score) not in (int, float) or not math.isfinite(score) or score != doc["t0_dev_score"]:
            return "T0 分数缺失或与 VALIDATION_LOCK 不符"
    return None


def _kaggle_startpoint_submission_ban(contract: Dict[str, Any], rules_path: Path) -> Optional[str]:
    if contract.get("workspace_snapshot") is not None:
        return "快照对照仅限本地，禁止平台提交"
    return _contract_forbids_platform_submission(contract, rules_path)


def _brief_score_summary(report: Dict[str, Any], promotion: Dict[str, Any]) -> Tuple[str, float]:
    action = report.get("t0_promotion_action") or promotion.get("action")
    action_label = {"keep_t0": "保留原 T0", "pending_calibration": "待校准", "promote": "升格"}.get(action)
    notes = [action_label or ("降级结算" if report.get("status") == "degraded" else "已结算")]
    score = report.get("lockbox_score", report.get("sealed_score"))
    score_label = "锁箱分"
    if score is None:
        candidate_key = "prior_t0" if action == "keep_t0" else "promoted_candidate"
        candidate = promotion.get(candidate_key)
        if isinstance(candidate, dict) and (action == "keep_t0" or action_label == "升格"):
            score = candidate.get("dev_score")
            score_label = "T0 Dev 分" if action == "keep_t0" else "升格 Dev 分"
    rank = -math.inf
    if isinstance(score, (int, float)) and not isinstance(score, bool) and math.isfinite(score):
        notes.append(f"{score_label} {score:.5g}")
        rank = -score if promotion.get("direction") == -1 else score
    return " · ".join(notes), rank


def _has_unsafe_path_syntax(raw: str) -> bool:
    if not raw or any(ch in raw for ch in _DISALLOWED_PATH_CHARS):
        return True
    return ".." in Path(raw).parts


def _rel_tree_label(tree_path: Optional[Path], *bases: Path) -> Optional[str]:
    if tree_path is None or not tree_path.is_file():
        return None
    for base in bases:
        try:
            return str(tree_path.resolve().relative_to(base.resolve()))
        except (OSError, ValueError):
            continue
    return tree_path.name


def _published_tree_label(tree: Dict[str, Any]) -> str:
    label = f"来自 {tree['source_label']}"
    if tree["agent_tree_verified"] and tree["t0_promotion_action"] != "promote":
        label += "（保留原 T0）"
    return label


class LauncherRegistryMixin:
    """Discovers Kaggle/Darvin targets, accounts, env profiles, image receipts, briefs, and resumable runs."""

    def _discover_kaggle_accounts(
        self,
        *,
        competition: Optional[str] = None,
        task_accounts_file: Optional[Path] = None,
        daily_limit: int = 5,
        main_only: bool = False,
    ) -> List[Dict[str, Any]]:
        """Aggregate sanitized Kaggle account pool metadata + today's remaining quota (NEVER reads tokens)."""
        today_utc = datetime.fromtimestamp(self._clock(), tz=timezone.utc).strftime("%Y-%m-%d")
        entries: Dict[str, Dict[str, Any]] = {}

        # 1. Read pool.json (test accounts; skipped for main-account-only contracts)
        pool_state_doc: Dict[str, Any] = {}
        if self.kaggle_pool_path is not None and self.kaggle_pool_path.is_file():
            pool_doc = _read_json_safe(self.kaggle_pool_path) or {}
            st_file = self.kaggle_pool_path.parent / "pool_state.json"
            if st_file.is_file():
                pool_state_doc = _read_json_safe(st_file) or {}
            if not main_only:
                for item in (pool_doc.get("accounts") or ()):
                    if not isinstance(item, dict):
                        continue
                    owner = str(item.get("owner") or item.get("name") or "").strip().lower()
                    if not owner or not _SAFE_ACCOUNT_RE.match(owner):
                        continue
                    alias = str(item.get("name") or owner).strip()
                    excluded_comps = [str(c).lower() for c in (item.get("exclude_competitions") or ()) if isinstance(c, str)]
                    is_excluded = bool(competition and competition.lower() in excluded_comps)
                    entries[owner] = {
                        "account": owner,
                        "alias": alias,
                        "role": "main" if owner == _KAGGLE_MAIN_ACCOUNT else "test",
                        "is_main": owner == _KAGGLE_MAIN_ACCOUNT,
                        "enabled": bool(item.get("enabled", True)) and not is_excluded,
                        "priority": int(item.get("priority") or 50),
                        "reserve_final": int(item.get("reserve_final") or 0),
                        "excluded_for_competition": is_excluded,
                        "in_task_accounts_file": False,
                    }

        # 2. Merge task-level accounts.json (if present)
        task_accts_set: set[str] = set()
        if task_accounts_file is not None and task_accounts_file.is_file():
            tdoc = _read_json_safe(task_accounts_file) or {}
            for acct_key, info in (tdoc.get("accounts") or {}).items():
                owner = str(acct_key).strip().lower()
                if not owner or not _SAFE_ACCOUNT_RE.match(owner):
                    continue
                if main_only and owner != _KAGGLE_MAIN_ACCOUNT:
                    continue
                task_accts_set.add(owner)
                if owner not in entries:
                    entries[owner] = {
                        "account": owner,
                        "alias": str((info or {}).get("pool_alias") or owner) if isinstance(info, dict) else owner,
                        "role": "main" if owner == _KAGGLE_MAIN_ACCOUNT else str((info or {}).get("role") or "test"),
                        "is_main": owner == _KAGGLE_MAIN_ACCOUNT,
                        "enabled": True,
                        "priority": 10 if owner != _KAGGLE_MAIN_ACCOUNT else 99,
                        "reserve_final": 1 if owner == _KAGGLE_MAIN_ACCOUNT else 0,
                        "excluded_for_competition": False,
                        "in_task_accounts_file": True,
                    }
                else:
                    entries[owner]["in_task_accounts_file"] = True

        # 3. Always include main account `zhitaoz` explicitly at the end so owner can view quota & explicitly select
        if _KAGGLE_MAIN_ACCOUNT not in entries:
            entries[_KAGGLE_MAIN_ACCOUNT] = {
                "account": _KAGGLE_MAIN_ACCOUNT,
                "alias": "main",
                "role": "main",
                "is_main": True,
                "enabled": True,
                "priority": 999,
                "reserve_final": 1,
                "excluded_for_competition": False,
                "in_task_accounts_file": _KAGGLE_MAIN_ACCOUNT in task_accts_set,
            }

        # 4. Compute today's used/remaining & inflight counts per account for this competition
        days_map = pool_state_doc.get("days") if isinstance(pool_state_doc.get("days"), dict) else {}
        today_comp_map = {}
        if competition and isinstance(days_map.get(today_utc), dict):
            comp_day = days_map[today_utc].get(competition)
            if isinstance(comp_day, dict):
                today_comp_map = comp_day
        inflight_root = pool_state_doc.get("type_c_inflight") if isinstance(pool_state_doc.get("type_c_inflight"), dict) else {}
        inflight_comp = inflight_root.get(competition) if (competition and isinstance(inflight_root.get(competition), dict)) else {}

        result: List[Dict[str, Any]] = []
        for owner, row in sorted(entries.items(), key=lambda kv: (1 if kv[1]["is_main"] else 0, kv[1]["priority"], kv[0])):
            used_today = 0
            if competition:
                acct_day_file = self.gen2_state_dir / "_kaggle-accounts" / competition / owner / f"{today_utc}.json"
                if acct_day_file.is_file():
                    day_doc = _read_json_safe(acct_day_file)
                    if isinstance(day_doc, dict):
                        used_today = max(used_today, len(day_doc))
            alias = row["alias"]
            ps_entry = today_comp_map.get(alias) or today_comp_map.get(owner) or {}
            exhausted = bool(ps_entry.get("exhausted")) if isinstance(ps_entry, dict) else False
            ineligible = bool(ps_entry.get("ineligible")) if isinstance(ps_entry, dict) else False
            claims = ps_entry.get("claims") if isinstance(ps_entry, dict) and isinstance(ps_entry.get("claims"), dict) else {}
            used_today = max(used_today, len(claims))

            inf_entry = inflight_comp.get(alias) or inflight_comp.get(owner) or {}
            inflight_count = len(inf_entry) if isinstance(inf_entry, dict) else 0

            eff_limit = max(1, int(daily_limit or 5))
            remaining = 0 if exhausted else max(0, eff_limit - used_today)
            if row["excluded_for_competition"] or ineligible or not row["enabled"]:
                status = "ineligible"
            elif exhausted or remaining <= 0:
                status = "exhausted"
            elif inflight_count > 0:
                status = "inflight"
            else:
                status = "ready"

            result.append(
                {
                    "account": owner,
                    "alias": alias,
                    "role": row["role"],
                    "is_main": row["is_main"],
                    "enabled": row["enabled"],
                    "priority": row["priority"],
                    "daily_limit": eff_limit,
                    "used_today": used_today,
                    "remaining_today": remaining,
                    "inflight_count": inflight_count,
                    "status": status,
                    "in_task_accounts_file": bool(row["in_task_accounts_file"]),
                }
            )
        return result

    # ── Service, Image & Python Probing ──────────────────────────────────────

    def _probe_python(self, py_path: Path) -> Dict[str, Any]:
        key = str(py_path)
        now = self._clock()
        with self._lock:
            cached = self._python_probe_cache.get(key)
            if cached and (now - cached[0]) < 120.0:
                return dict(cached[1])
        res = _probe_python_binary(py_path, self._runner)
        with self._lock:
            self._python_probe_cache[key] = (now, res)
        return dict(res)

    def _probe_systemd_user(self) -> Dict[str, Any]:
        try:
            proc = self._runner(["systemctl", "--user", "is-system-running"], timeout=3.0)
            lines = [ln.strip() for ln in (proc.stdout or proc.stderr or "").splitlines() if ln.strip()]
            label = lines[0] if lines else "unknown"
            ok = label in {"running", "degraded", "starting"}
            return {"ok": ok, "state": label}
        except Exception as exc:
            return {"ok": False, "state": "unavailable", "error": str(exc)[:120]}

    @staticmethod
    def _inspect_env_var_names(path: Path) -> set[str]:
        """Read ONLY variable names (left of '=') from a `.env` file; never store or return values."""
        names: set[str] = set()
        try:
            for raw in path.read_text(encoding="utf-8", errors="ignore").splitlines():
                line = raw.strip()
                if not line or line.startswith("#"):
                    continue
                if line.startswith("export "):
                    line = line[len("export ") :].strip()
                if "=" not in line:
                    continue
                k, _, v = line.partition("=")
                k = k.strip()
                v_clean = v.strip().strip('"').strip("'").strip()
                if k and v_clean:
                    names.add(k)
        except OSError:
            pass
        return names

    def _discover_env_profiles(self) -> Dict[str, Dict[str, Any]]:
        """Discover whitelisted `.env` profiles by safe ID and variable-name role (never reads/returns secret values)."""
        profiles: Dict[str, Dict[str, Any]] = {}
        for root, group in ((self.secrets_dir, "rsi-secrets"), (self.ppt_secrets_dir, "ppt-darvin")):
            if root is None or not root.is_dir():
                continue
            for p in sorted(root.glob("*.env")):
                resolved = _safe_resolve_under(p, [root], expect="file")
                if resolved is None:
                    continue
                pid = p.stem if group == "rsi-secrets" else f"{group}-{p.stem}"
                var_names = self._inspect_env_var_names(resolved)
                has_model_gateway = bool("RSI_MODEL_BASE_URL" in var_names and (var_names & _GW_KEY_VARS))
                has_search_keys = bool(var_names & _SEARCH_KEY_VARS)
                roles: List[str] = []
                if has_model_gateway:
                    roles.append("gateway")
                if has_search_keys:
                    roles.append("search")
                if "PPT_AGENT_BASE_URL" in var_names:
                    roles.append("service")
                role_tag = "+".join(roles) if roles else group
                profiles[pid] = {
                    "id": pid,
                    "label": f"{pid} ({role_tag})",
                    "group": group,
                    "roles": roles,
                    "has_model_gateway": has_model_gateway,
                    "has_search_keys": has_search_keys,
                    "path": resolved,
                    "exists": True,
                }
        return profiles

    def _discover_image_receipts(self) -> Dict[str, Dict[str, Any]]:
        """Discover verified image receipts distinctly for `full`, `vllm`, and `office`."""
        receipts: Dict[str, Dict[str, Any]] = {}
        if not self.gen2_images_dir.is_dir():
            return receipts

        # 1. full: gen2-dev-full-*.json
        full_cands = [
            p
            for p in self.gen2_images_dir.glob("gen2-dev-full-*.json")
            if _safe_resolve_under(p, [self.gen2_images_dir], expect="file") is not None
        ]
        if full_cands:
            newest = max(full_cands, key=lambda p: p.stat().st_mtime).resolve()
            doc = _read_json_safe(newest) or {}
            receipts["full"] = {
                "profile": "full",
                "label": "full (gen2-dev:full 标准全量镜像)",
                "tag": str(doc.get("tag") or "gen2-dev:full"),
                "image_id": str(doc.get("image_id") or ""),
                "receipt_path": newest,
            }

        # 2. vllm: gen2-dev-vllm-*.json (only if receipt exists)
        vllm_cands = [
            p
            for p in self.gen2_images_dir.glob("gen2-dev-vllm-*.json")
            if _safe_resolve_under(p, [self.gen2_images_dir], expect="file") is not None
        ]
        if vllm_cands:
            newest = max(vllm_cands, key=lambda p: p.stat().st_mtime).resolve()
            doc = _read_json_safe(newest) or {}
            receipts["vllm"] = {
                "profile": "vllm",
                "label": "vllm (gen2-dev:vllm 推理镜像)",
                "tag": str(doc.get("tag") or "gen2-dev:vllm"),
                "image_id": str(doc.get("image_id") or ""),
                "receipt_path": newest,
            }

        # 3. office: gen2-dev-office/BUILD_RECEIPT.json
        office_receipt = self.gen2_images_dir / "gen2-dev-office" / "BUILD_RECEIPT.json"
        resolved_office = _safe_resolve_under(office_receipt, [self.gen2_images_dir], expect="file")
        if resolved_office is not None:
            doc = _read_json_safe(resolved_office) or {}
            img_meta = doc.get("image") if isinstance(doc.get("image"), dict) else {}
            receipts["office"] = {
                "profile": "office",
                "label": "office (gen2-dev:office 文档/PPT专用)",
                "tag": str(img_meta.get("tag") or doc.get("tag") or "gen2-dev:office"),
                "image_id": str(img_meta.get("image_id") or doc.get("image_id") or ""),
                "receipt_path": resolved_office,
            }

        return receipts

    def _discover_readonly_briefs(
        self,
        competition: str,
        gen2_runs: Sequence[Dict[str, Any]] = (),
        *,
        line: str = "kaggle",
    ) -> List[Dict[str, Any]]:
        """Discover strictly read-only published U-Local `DEV_BRIEF_NEXT.md` files (NEVER contract DEV_BRIEF.md or work/ drafts).

        Resolves `<output_root>/<run_id>/u-local/CURRENT.json` -> `generations/<generation_id>/DEV_BRIEF_NEXT.md`
        (fail-closed on corrupt pointer; read-only legacy flat `u-local/DEV_BRIEF_NEXT.md` fallback ONLY when
        `CURRENT.json` is absent). Enforces `LOCK_SH` on `.u-local.publish.lock` and uniform P0-3 revocation
        via `PUBLISH_STATE.json`. Stops discovering legacy root `<run_id>/DEV_BRIEF_NEXT.md` rejected by Runner.
        """
        briefs: List[Dict[str, Any]] = []
        seen_run_digest: set[Tuple[str, str]] = set()
        comp_tokens = self._competition_tokens(competition)
        comp_low = (competition or "").strip().lower()

        output_root = self.darvin_output_root if line == "darvin" else self.kaggle_output_root
        root_res = output_root.resolve()
        u_dirs: List[Path] = []

        if output_root.is_dir():
            for p in output_root.glob("*/u-local"):
                u_dirs.append(p)

        # Check discovered historical Gen 2 runs that belong to this line's output root
        for r in gen2_runs:
            if not isinstance(r, dict):
                continue
            rdir_raw = str(r.get("run_dir") or "").strip()
            if not rdir_raw:
                continue
            rdir = _safe_resolve_under(Path(rdir_raw), [root_res], expect="dir")
            if rdir is not None and rdir.parent == root_res:
                cand_u = rdir / "u-local"
                if cand_u.is_dir() and not cand_u.is_symlink():
                    u_dirs.append(cand_u)

        uniq_u_dirs: Dict[str, Path] = {}
        for u_cand in u_dirs:
            if u_cand.is_symlink() or not u_cand.is_dir():
                continue
            resolved_u = _safe_resolve_under(u_cand, [root_res], expect="dir")
            if resolved_u is None:
                continue
            rel_u = resolved_u.relative_to(root_res).parts
            if len(rel_u) != 2 or rel_u[1] != "u-local" or any(part.startswith(".") for part in rel_u):
                continue
            uniq_u_dirs[str(resolved_u)] = resolved_u

        def _matches_target_value(val: str) -> bool:
            s = (val or "").strip().lower()
            if not s:
                return False
            if s == comp_low or s == f"{line}:{comp_low}":
                return True
            if ":" in s:
                prefix, s_slug = s.split(":", 1)
                if prefix != line:
                    return False
                if s_slug == comp_low:
                    return True
            return any(tok in s for tok in comp_tokens)

        for u_local_dir in sorted(uniq_u_dirs.values(), key=lambda p: str(p)):
            run_dir_p = u_local_dir.parent
            run_id_name = run_dir_p.name
            lock_p = run_dir_p / ".u-local.publish.lock"
            lock_fd: Optional[int] = None
            try:
                if lock_p.is_file() and not lock_p.is_symlink():
                    lock_fd = os.open(str(lock_p), os.O_RDONLY)
                    fcntl.flock(lock_fd, fcntl.LOCK_SH)

                u_state = resolve_u_local_dir_state(u_local_dir, lock_already_held=True)
                if not u_state["ok"] or u_state["payload_dir"] is None:
                    continue
                if u_local_part_revoked(u_state["publish_state"], "brief"):
                    continue
                payload_dir = Path(u_state["payload_dir"])
                fp = _safe_resolve_under(payload_dir / "DEV_BRIEF_NEXT.md", [root_res], expect="file")
                if fp is None or not fp.is_file() or fp.is_symlink():
                    continue

                # Structured identity check first: exact (run_id, competition/target) match prevents cross-competition bleed
                meta_matched: Optional[bool] = None
                pub_meta_p = payload_dir / "PUBLISH_META.json"
                if pub_meta_p.is_file() and not pub_meta_p.is_symlink():
                    pmeta = _read_json_safe(pub_meta_p) or {}
                    p_rid = str(pmeta.get("run_id") or "").strip()
                    if pmeta.get("line") not in (None, "", line) or (p_rid and p_rid != run_id_name):
                        continue
                    p_targets = [
                        str(pmeta.get("competition") or ""),
                        str(pmeta.get("target_slug") or ""),
                        str(pmeta.get("target_id") or ""),
                    ]
                    if any(x.strip() for x in p_targets):
                        meta_matched = any(_matches_target_value(x) for x in p_targets)

                urep_p = payload_dir / "U_REPORT.json"
                udoc = (_read_json_safe(urep_p) or {}) if not urep_p.is_symlink() else {}
                if udoc.get("run_id") not in (None, "", run_id_name) or udoc.get("status") not in (None, "ok", "degraded"):
                    continue
                u_comp = str(udoc.get("competition") or udoc.get("task") or "").strip()
                if meta_matched is None and u_comp and u_comp.lower() not in ("kaggle", "darvin"):
                    meta_matched = _matches_target_value(u_comp)
                promotion_p = payload_dir / "T0_PROMOTION.json"
                promotion = (_read_json_safe(promotion_p) or {}) if not promotion_p.is_symlink() else {}
                if promotion.get("run_id") not in (None, "", run_id_name):
                    promotion = {}
                score_summary, score_rank = _brief_score_summary(udoc, promotion)

                if meta_matched is None:
                    judge_p = self.gen2_state_dir / run_id_name / "JUDGE.json"
                    if judge_p.is_file() and not judge_p.is_symlink():
                        jdoc = _read_json_safe(judge_p) or {}
                        j_comp = str(
                            ((jdoc.get("kaggle") or {}).get("competition") if isinstance(jdoc.get("kaggle"), dict) else "")
                            or ((jdoc.get("darvin") or {}).get("slug") if isinstance(jdoc.get("darvin"), dict) else "")
                            or ((jdoc.get("word") or {}).get("slug") if isinstance(jdoc.get("word"), dict) else "")
                        ).strip()
                        if j_comp:
                            meta_matched = _matches_target_value(j_comp)

                if meta_matched is False:
                    continue
                if meta_matched is None:
                    # Fallback strictly on run_id directory name (NEVER loose body text matching!)
                    if not _matches_target_value(run_id_name):
                        continue

                content_bytes = fp.read_bytes()
                if not content_bytes.strip():
                    continue
                content_digest = hashlib.sha256(content_bytes).hexdigest()[:16]
                st = fp.stat()
            except OSError:
                continue
            finally:
                if lock_fd is not None:
                    try:
                        fcntl.flock(lock_fd, fcntl.LOCK_UN)
                    except OSError:
                        pass
                    try:
                        os.close(lock_fd)
                    except OSError:
                        pass

            run_bucket = run_id_name
            if content_digest and (run_bucket, content_digest) in seen_run_digest:
                continue
            if content_digest:
                seen_run_digest.add((run_bucket, content_digest))
            rel = f"{run_id_name}/u-local/DEV_BRIEF_NEXT.md"
            bid = "u-brief:" + hashlib.sha1(rel.encode("utf-8")).hexdigest()[:10]
            size_txt = f"{st.st_size / 1024:.1f} KB" if st.st_size >= 1024 else f"{st.st_size} B"
            time_txt = datetime.fromtimestamp(st.st_mtime, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
            briefs.append(
                {
                    "id": bid,
                    "label": f"{run_id_name} · {score_summary} · {size_txt} · {time_txt}",
                    "kind": "u_local_scheme_a",
                    "source_label": rel,
                    "path": fp,
                    "owner_root": root_res,
                    "mtime": st.st_mtime,
                    "size_bytes": st.st_size,
                    "degraded": udoc.get("status") == "degraded",
                    "score_rank": score_rank,
                }
            )
        briefs.sort(key=lambda b: (not b["degraded"], b["mtime"], b["score_rank"]), reverse=True)
        return briefs

    @staticmethod
    def _competition_tokens(competition: str) -> List[str]:
        from board.benchmarks import competition_alias_tokens

        return competition_alias_tokens(competition)


    def _discover_resumable_runs(
        self,
        line: str,
        competition_or_slug: str,
        *,
        gen2_runs: Sequence[Dict[str, Any]] = (),
        sd_states: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> List[Dict[str, Any]]:
        """Discover strictly eligible non-sealed, writer-exited runs with intact frozen policy."""
        out: List[Dict[str, Any]] = []
        if not self.gen2_state_dir.is_dir():
            return out
        low_target = competition_or_slug.lower()
        gen2_by_id = {str(r.get("run_id") or ""): r for r in gen2_runs if isinstance(r, dict)}

        for child in sorted(self.gen2_state_dir.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
            if child.is_symlink() or not child.is_dir() or child.name.startswith("_") or child.name.startswith("."):
                continue
            run_doc = _read_json_safe(child / "RUN.json")
            if not run_doc:
                continue
            judge_doc = _read_json_safe(child / "JUDGE.json") or {}
            task_kind = str(judge_doc.get("task") or "").lower()
            if line == "kaggle":
                if task_kind != "kaggle":
                    continue
                k_comp = str(((judge_doc.get("kaggle") or {}).get("competition")) or "").lower()
                if k_comp != low_target:
                    continue
            elif line == "darvin":
                if task_kind != "darvin":
                    continue
                d_slug = str(((judge_doc.get("darvin") or {}).get("slug")) or "").lower()
                if d_slug != low_target and low_target not in child.name.lower():
                    continue
            else:
                continue

            assessed = self._assess_run_state(
                child.name,
                gen2_run=gen2_by_id.get(child.name),
                sd_states=sd_states,
            )
            if assessed is None or not assessed["can_resume"]:
                continue

            launch_policy = _read_json_safe(child / "LAUNCH_POLICY.json")
            host_snapshot = run_doc.get("host_snapshot") if isinstance(run_doc.get("host_snapshot"), dict) else None
            snap_script: Optional[Path] = None
            if host_snapshot and host_snapshot.get("snapshot_path"):
                cand_snap = Path(str(host_snapshot["snapshot_path"])) / "scripts/gen2_run.py"
                resolved_snap = _safe_resolve_under(cand_snap, [Path(assessed["run_dir"])], expect="file")
                if resolved_snap is None:
                    # Frozen snapshot referenced in RUN.json is missing/drifted -> exclude from resumable
                    continue
                snap_script = resolved_snap

            kind_label = "基于此轮新建延续目录 (New Continuation)" if assessed["resume_kind"] == "new_continuation" else "原地续跑"
            out.append(
                {
                    "run_id": child.name,
                    "run_dir": assessed["run_dir"],
                    "private_dir": str(child.resolve()),
                    "phase": assessed["phase"],
                    "worker": run_doc.get("host"),
                    "session_id": run_doc.get("session_id"),
                    "resumable": True,
                    "resume_kind": assessed["resume_kind"],
                    "launch_policy": launch_policy,
                    "judge_doc": judge_doc,
                    "snapshot_script": str(snap_script) if snap_script else None,
                    "label": f"{child.name} ({assessed['phase']}, {run_doc.get('host') or '?'} · {kind_label})",
                }
            )
        return out[:20]

    def _find_active_same_competition_runs(
        self,
        target: Dict[str, Any],
        *,
        gen2_runs: Sequence[Dict[str, Any]] = (),
        sd_states: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> List[Dict[str, Any]]:
        """Identify active runs on the same competition/slug and their TREE writeback and submission reservations."""
        slug_low = str(target.get("slug") or "").lower()
        tid = str(target.get("id") or "")
        found: Dict[str, Dict[str, Any]] = {}

        def _read_policy(rid: str) -> Dict[str, Any]:
            lp = _read_json_safe(self.gen2_state_dir / rid / "LAUNCH_POLICY.json")
            return lp if isinstance(lp, dict) else {}

        def _submission_accounts(lp: Dict[str, Any]) -> List[str]:
            sub = lp.get("submission")
            if not isinstance(sub, dict) or sub.get("effective_enabled", sub.get("enabled")) is False:
                return []
            accts = sub.get("accounts")
            return [a.strip().lower() for a in accts if isinstance(a, str)] if isinstance(accts, list) else []

        def _holds_tree_writeback(lp: Dict[str, Any], job_doc: Optional[Dict[str, Any]] = None) -> bool:
            sp = lp.get("startpoint") if isinstance(lp.get("startpoint"), dict) else {}
            if "tree_writeback_enabled" in sp:
                return bool(sp["tree_writeback_enabled"])
            if "tree_writeback" in lp:
                return bool(lp["tree_writeback"])
            if "tree" in lp:
                return bool(lp["tree"])
            if isinstance(job_doc, dict) and job_doc.get("tree_writeback_auto_downgraded"):
                return False
            return True

        for r in gen2_runs:
            if not isinstance(r, dict):
                continue
            if str(r.get("effective_status") or "").lower() not in ("running", "active"):
                continue
            rid = str(r.get("run_id") or "").strip()
            comp_low = str(r.get("competition") or "").lower()
            if not rid:
                continue
            if comp_low == slug_low or (not comp_low and slug_low and slug_low in rid.lower()):
                lp = _read_policy(rid)
                found[rid] = {
                    "run_id": rid,
                    "worker": r.get("worker"),
                    "gpu_indices": r.get("gpu_indices"),
                    "phase": r.get("phase"),
                    "holds_tree_writeback": _holds_tree_writeback(lp),
                    "submission_accounts": _submission_accounts(lp),
                }

        target_tree_norm = (
            str(Path(str(target["tree_path"])).resolve())
            if target.get("tree_path")
            else None
        )
        with self._lock:
            jobs_snap = list(self._jobs[:80])
        for j in jobs_snap:
            if j.get("action") != "start":
                continue
            j_tree_norm = str(Path(str(j["tree_path"])).resolve()) if j.get("tree_path") else None
            same_target = str(j.get("target_id") or "") == tid
            same_tree = bool(target_tree_norm and j_tree_norm and target_tree_norm == j_tree_norm)
            if not (same_target or same_tree):
                continue
            if j.get("status") not in ("pending_start", "start_unknown", "launched"):
                continue
            uname = str(j.get("unit_name") or "")
            if j.get("status") == "launched" and sd_states and uname in sd_states:
                if sd_states[uname].get("active_state") not in ("active", "activating", "reloading"):
                    continue
            rid = str(j.get("run_id") or "").strip()
            if not rid:
                continue
            existing = found.get(rid)
            lp = _read_policy(rid)
            accounts = _submission_accounts(lp)
            if not isinstance(lp.get("submission"), dict):
                accounts = j.get("submission_accounts") or []
                if not accounts and j.get("launch_profile_path"):
                    accounts = _submission_accounts(_read_json_safe(Path(j["launch_profile_path"])) or {})
            if existing is not None:
                existing["submission_accounts"] = accounts
            else:
                holds_wb = (
                    bool(j["tree_writeback_reserved"])
                    if "tree_writeback_reserved" in j
                    else _holds_tree_writeback(lp, job_doc=j)
                )
                found[rid] = {
                    "run_id": rid,
                    "worker": j.get("worker"),
                    "gpu_indices": j.get("gpu_indices"),
                    "phase": j.get("status") or "starting",
                    "holds_tree_writeback": holds_wb,
                    "submission_accounts": accounts,
                }

        return list(found.values())

    # ── Target Discovery (Internal Rich Registry) ────────────────────────────

    def _build_internal_registry(
        self,
        *,
        gen2_runs: Sequence[Dict[str, Any]] = (),
        sd_states: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        env_profiles = self._discover_env_profiles()
        image_receipts = self._discover_image_receipts()
        kaggle_py = self.kaggle_repo_dir / ".venv/bin/python"
        kaggle_script = self.kaggle_repo_dir / "scripts/gen2_run.py"
        darvin_py = self.darvin_repo_dir / ".venv/bin/python"

        # Pre-batch systemd states for all ledger jobs if caller didn't supply them
        if sd_states is None:
            with self._lock:
                unit_names = [
                    str(j.get("unit_name") or "")
                    for j in self._jobs[:60]
                    if j.get("action") == "start" and j.get("unit_name")
                ]
            sd_states = self._query_systemd_units_batch(unit_names)

        targets: Dict[str, Dict[str, Any]] = {}

        # Kaggle valid image profiles: intersection of gen2_run IMAGE_PROFILES={"full","vllm"} & discovered receipts
        kaggle_img_opts = [
            {"value": k, "label": image_receipts[k]["label"]}
            for k in ("full", "vllm")
            if k in image_receipts
        ] or [{"value": "full", "label": "full (gen2-dev:full · 缺少本地回执)"}]

        # ── 1. Kaggle Gen 2 Targets from ~/.local/state/gen2-tasks/* ─────────
        by_comp: Dict[str, List[Tuple[Path, Dict[str, Any]]]] = {}
        if self.kaggle_tasks_dir.is_dir():
            for td in sorted(self.kaggle_tasks_dir.iterdir()):
                if td.name.startswith(("_", ".")):
                    continue
                resolved_td = _safe_resolve_under(td, [self.kaggle_tasks_dir], expect="dir")
                if resolved_td is None:
                    continue
                contract_p = _safe_resolve_under(resolved_td / "kaggle_contract.json", [resolved_td], expect="file")
                if contract_p is None:
                    continue
                doc = _read_json_safe(contract_p)
                if not doc or not doc.get("competition"):
                    continue
                comp = str(doc["competition"]).strip()
                by_comp.setdefault(comp, []).append((resolved_td, doc))

        for comp, items in sorted(by_comp.items()):
            issues = {td: _seed_issue(doc) for td, doc in items}
            items_sorted = sorted(
                items,
                key=lambda x: (x[1].get("workspace_snapshot") is None, not issues[x[0]], x[0].stat().st_mtime, _natural_sort_key(x[0].name)),
                reverse=True,
            )
            latest_dir, latest_doc = items_sorted[0]
            if latest_doc.get("workspace_snapshot") is not None:
                continue  # Snapshot tasks cannot define the competition default.
            tid = f"kaggle:{comp}"

            plat_doc = _read_json_safe(latest_dir / "platform_config.json") or {}
            acct_policy = latest_doc.get("account_policy") if isinstance(latest_doc.get("account_policy"), dict) else {}
            acct_policy_accounts = {
                str(k).strip().lower()
                for k in (acct_policy.get("accounts") or {}).keys()
                if str(k).strip()
            }
            selected_acct = str(acct_policy.get("selected_account") or "").strip().lower()
            allowed_accts = [str(x).strip().lower() for x in (plat_doc.get("allowed_accounts") or []) if str(x).strip()]
            main_only_contract = (
                acct_policy_accounts == {_KAGGLE_MAIN_ACCOUNT}
                and (not allowed_accts or set(allowed_accts) == {_KAGGLE_MAIN_ACCOUNT})
            )
            task_accts_file = Path(str(plat_doc["accounts_file"])) if plat_doc.get("accounts_file") else None
            daily_limit = int(acct_policy.get("daily_limit") or 5)
            account_pool = self._discover_kaggle_accounts(
                competition=comp,
                task_accounts_file=task_accts_file,
                daily_limit=daily_limit,
                main_only=main_only_contract,
            )

            startpoints: List[Dict[str, Any]] = []
            for idx, (td, doc) in enumerate(items_sorted):
                t0_score = doc.get("t0_dev_score")
                score_note = f" · T0={t0_score:.5g}" if isinstance(t0_score, (int, float)) else ""
                gpu_doc = doc.get("gpu") if isinstance(doc.get("gpu"), dict) else {}
                mb_doc = doc.get("model_budget") if isinstance(doc.get("model_budget"), dict) else {}
                pricing_doc = mb_doc.get("pricing") if isinstance(mb_doc.get("pricing"), dict) else {}
                eff_model = str(pricing_doc.get("model") or doc.get("model") or "gpt-6.2-astra")
                online_tools = [str(x) for x in (doc.get("online_tools") or []) if isinstance(x, str)]
                ban_reason = _kaggle_startpoint_submission_ban(doc, td / "rules.md")
                platform = _read_json_safe(td / "platform_config.json") or {}
                sp_acct_policy = doc.get("account_policy") if isinstance(doc.get("account_policy"), dict) else {}
                sp_accts = {
                    str(k).strip().lower()
                    for k in (sp_acct_policy.get("accounts") or {}).keys()
                    if str(k).strip()
                }
                sp_allowed = [str(x).strip().lower() for x in (platform.get("allowed_accounts") or []) if str(x).strip()]
                sp_main_only = (
                    sp_accts == {_KAGGLE_MAIN_ACCOUNT}
                    and (not sp_allowed or set(sp_allowed) == {_KAGGLE_MAIN_ACCOUNT})
                )
                asset_policy = td / "asset_policy.json"
                ro_map = doc.get("readonly") if isinstance(doc.get("readonly"), dict) else {}
                ro_mounts = sorted(str(k) for k in ro_map.keys() if str(k).strip())
                sp_dir, sp_dir_source, sp_dir_warn = _resolve_kaggle_trusted_direction(doc, td)
                startpoints.append(
                    {
                        "id": f"task:{td.name}",
                        "label": ("[快照恢复] " if doc.get("workspace_snapshot") is not None else "") + f"{td.name}{'（默认）' if idx == 0 else ''}{score_note}" + (f" · {issues[td]}" if issues[td] else ""),
                        "kind": "kaggle_task_contract",
                        "startpoint_kind": "history_carryover",
                        "task_dir": str(td),
                        "contract_path": str(td / "kaggle_contract.json"),
                        "platform_config_path": str(td / "platform_config.json"),
                        "asset_policy_path": str(asset_policy) if asset_policy.is_file() else None,
                        "rules_path": str(td / "rules.md"),
                        "t0_dev_score": t0_score,
                        "t0_entry": str(doc.get("t0_entry") or "").strip() or None,
                        "metric": str(doc.get("metric") or "").strip() or None,
                        "direction": sp_dir,
                        "direction_source": sp_dir_source,
                        "direction_warning": sp_dir_warn,
                        "fixed_split": str(doc.get("fixed_split") or "").strip() or None,
                        "competition_type": str(doc.get("type") or "").strip() or None,
                        "readonly_mounts": ro_mounts,
                        "carryover_mounts": [key for key in ro_mounts if any(
                            token in f"{key} {Path(str(ro_map[key])).name}".lower()
                            for token in _CARRYOVER_MOUNT_TOKENS
                        )],
                        "stripped_carryover_mounts": [],
                        "round_id": doc.get("round_id") or td.name,
                        "auth_mode": str(doc.get("auth_mode") or "subscription"),
                        "pi_api": str(doc.get("pi_api") or "openai-responses"),
                        "model": eff_model,
                        "contract_subagent": mb_doc.get("subagent_model"),
                        "allowed_models": list(mb_doc.get("allowed_models") or ()),
                        "astra63": bool(astra63.binding(td / "kaggle_contract.json", doc)),
                        "submission_deadline": doc.get("submission_deadline"),
                        "min_free_gib": float(gpu_doc.get("min_free_gib") or 16),
                        "gpu_count": int(gpu_doc.get("gpu_count") or 1),
                        "online_tools": online_tools,
                        "account_allowlist": list(platform.get("allowed_accounts") or ()),
                        "test_pool": (not ban_reason and not sp_main_only and doc.get("type") == "direct_zip"),
                        "platform_submissions_disabled": ban_reason is not None,
                        "platform_submissions_disabled_reason": ban_reason,
                        "has_valid_seed": not issues[td],
                        "snapshot": doc.get("workspace_snapshot") is not None,
                        "eval_timeouts": _extract_valid_task_timeout_defaults(doc),
                    }
                )
            # Clean greenfield seed entry: bind a REAL independent read-only skeleton dir + structured public data allowlist
            warm_sp_id = startpoints[0]["id"]
            clean_sp_id = f"clean:{latest_dir.name}"
            latest_sp = startpoints[0]
            t0_entry_name = str(latest_doc.get("t0_entry") or "candidate.py").strip() or "candidate.py"
            clean_seed_dir = self._ensure_kaggle_clean_seed(comp, t0_entry_name)
            raw_ro = latest_doc.get("readonly") if isinstance(latest_doc.get("readonly"), dict) else {}
            clean_public_allowlist = sorted(
                str(k)
                for k, v in raw_ro.items()
                if not any(tok in f"{k} {Path(str(v)).name}".lower() for tok in _CARRYOVER_MOUNT_TOKENS)
            )
            all_ro_keys = sorted(str(k) for k in raw_ro.keys() if str(k).strip())
            stripped_carryover = [k for k in all_ro_keys if k not in set(clean_public_allowlist)]
            _clean_shared_keys = (
                "metric", "direction", "direction_source", "direction_warning", "fixed_split", "competition_type", "task_dir", "contract_path",
                "platform_config_path", "asset_policy_path", "rules_path", "auth_mode", "pi_api", "model", "astra63", "contract_subagent", "allowed_models",
                "submission_deadline", "min_free_gib", "gpu_count", "eval_timeouts",
                "platform_submissions_disabled", "platform_submissions_disabled_reason", "test_pool", "account_allowlist",
            )
            startpoints.append(
                {
                    "id": clean_sp_id,
                    "label": (
                        f"空白起步骨架 · {comp}"
                        if clean_seed_dir is not None
                        else f"缺少空白骨架 · {latest_dir.name}（暂不可用）"
                    ),
                    "kind": "kaggle_clean_seed",
                    "startpoint_kind": "clean_skeleton" if clean_seed_dir is not None else "missing_clean_skeleton",
                    "startpoint_path": str(clean_seed_dir) if clean_seed_dir is not None else None,
                    "has_valid_seed": clean_seed_dir is not None,
                    "public_data_allowlist": clean_public_allowlist,
                    "readonly_mounts": list(clean_public_allowlist),
                    "stripped_carryover_mounts": stripped_carryover,
                    "t0_entry": t0_entry_name,
                    "t0_dev_score": None,
                    "round_id": f"{latest_dir.name}-clean",
                    "online_tools": list(latest_sp["online_tools"]),
                    **{k: latest_sp.get(k) for k in _clean_shared_keys},
                }
            )

            briefs = self._discover_readonly_briefs(comp, gen2_runs=gen2_runs)
            resumable = self._discover_resumable_runs("kaggle", comp, gen2_runs=gen2_runs, sd_states=sd_states)
            # List verified sources by startpoint, without selecting a previous run.
            trees = {}
            for td, doc in items_sorted:
                for tree in discover_published_trees(
                    competition=comp, output_root=self.kaggle_output_root, gen2_state_dir=self.gen2_state_dir,
                    gen2_runs=gen2_runs, expected_contract_doc=doc,
                ):
                    entry = trees.setdefault(tree["run_id"], {**tree, "startpoint_ids": []})
                    entry["startpoint_ids"].append("task:" + td.name)
                    if td == latest_dir:
                        entry["startpoint_ids"].append(clean_sp_id)
            mb = latest_doc.get("model_budget") if isinstance(latest_doc.get("model_budget"), dict) else {}
            gpu_cfg = latest_doc.get("gpu") if isinstance(latest_doc.get("gpu"), dict) else {}
            default_sub_model = str(mb.get("subagent_model") or "phanrouter-PR-O-6.2-sol")
            default_sub_cost = float(mb.get("subagent_max_cost_usd") or 250.0)
            default_sub_prof = "rsi-lab-kaggle-provider" if "rsi-lab-kaggle-provider" in env_profiles else (next(iter(env_profiles), ""))
            comp_type = str(latest_doc.get("type") or "type_c")
            task_timeouts = _resolve_task_timeouts(
                comp,
                "kaggle",
                task_defaults=_extract_valid_task_timeout_defaults(latest_doc),
            )
            default_score_timeout = task_timeouts["score_timeout"]
            default_delivery_timeout = task_timeouts["delivery_timeout"]
            latest_ban_reason = latest_sp.get("platform_submissions_disabled_reason")
            platform_disabled_latest = bool(latest_sp.get("platform_submissions_disabled"))
            contract_min_free = float(gpu_cfg.get("min_free_gib") or 16)
            contract_auth_mode = str(latest_doc.get("auth_mode") or "subscription")
            online_tools_latest = [str(x) for x in (latest_doc.get("online_tools") or []) if isinstance(x, str)]
            web_search_auth_latest = "web_search" in online_tools_latest
            default_search_prof = (
                "rsi-lab-provider"
                if (web_search_auth_latest and "rsi-lab-provider" in env_profiles and env_profiles["rsi-lab-provider"].get("has_search_keys"))
                else next(
                    (pid for pid, p in env_profiles.items() if web_search_auth_latest and p.get("has_search_keys")),
                    "none",
                )
            )
            default_sub_prof = (
                "rsi-lab-kaggle-provider"
                if ("rsi-lab-kaggle-provider" in env_profiles and env_profiles["rsi-lab-kaggle-provider"].get("has_model_gateway"))
                else next(
                    (pid for pid, p in env_profiles.items() if p.get("has_model_gateway")),
                    "",
                )
            )

            defaults: Dict[str, Any] = {
                "start_mode": "warm",
                "startpoint_id": warm_sp_id,
                "resume_run_id": "",
                "dev_brief_id": "none",
                "tree_source_id": "none",
                "tree_enabled": False,
                "tree_writeback_enabled": True,
                "isolate_cache": True,
                "memory_sources": [],
                "memory_delivery_mode": "manual",
                "context_auto_compact": True,
                "context_reset_interval_min": 0,
                "context_reset_context_tokens": 0,
                "run_label": "",
                "image_profile": kaggle_img_opts[0]["value"],
                "seconds": 21600,
                "seal_buffer": int(latest_doc.get("seal_buffer_sec") or 1800),
                "early_finish": "deny",
                "subagent_max_cost_usd": default_sub_cost,
                "score_timeout": default_score_timeout,
                "delivery_timeout": default_delivery_timeout,
                "eval_concurrency": 1,
                "crash_limit": 2,
                "worker": "auto",
                "gpu_borrow_mode": "dedicated",
                "gpu_borrow_allow_idle_serving": False,
                "gpu_borrow_max_concurrent_jobs": 1,
                "gpu_enabled": True,
                "gpus": int(gpu_cfg.get("gpu_count") or 1),
                "gpu_indices": "",
                "min_free_gib": int(contract_min_free) if contract_min_free.is_integer() else contract_min_free,
                "cpus": 16,
                "memory_gib": 64,
                "shm_gib": int(_PARAM_BY_KEY["shm_gib"]["default"]),
                "pids": 1024,
                "auth_mode": contract_auth_mode,
                "model": latest_sp["model"],
                "thinking": "high",
                "gateway_profile": default_sub_prof,
                "subagent_enabled": bool(default_sub_model),
                "subagent_model": default_sub_model,
                "subagent_route_mode": ROUTE_PERSONAL_THEN_RSI,
                "personal_reserve_credits": default_reserve_for_window(self._active_phanthy_window_kind()),
                "subagent_upstream": "gateway",
                "subagent_gateway_profile": default_sub_prof,
                "subagent_thinking": "high",
                "quota_policy": "pause",
                "quota_limit": 0,
                "vision": "auto",
                "enable_platform": False,
                "submission_accounts": [],
                "allow_main_account_explicit_ack": False,
                **{k: _PARAM_BY_KEY[k]["default"] for k in (*_TOOL_DEFAULT_KEYS, "asset_auto_enabled", "asset_allow_remote_fetch")},
                "l1_search_enabled": web_search_auth_latest,
                "search_profile": default_search_prof,
                "fetch_enabled": True,
                "paper_enabled": True,
                "l2_egress_enabled": True,
                "l2_allow_public": True,
                "l2_proxy_url": _DEFAULT_PROXY_URL,
                "l2_allowed_domains": "",
                "enable_dr": True,
                "dr_max_per_day": 50,
                "dr_timeout": 2400,
                "dr_min_remaining": 600,
                "alt_worker_enabled": True,
                "alt_worker_model": "claude-opus-5-5",
                "post_run_auto_u_local": True,
                "post_run_save_assets": True,
                "post_run_notify": True,
                "frozen_snapshot": "auto",
                "default_skills": True,
                "final_slots": 2,
            }

            # Explicit variants follow the ordinary defaults. Only a discovered same-run brief is eligible.
            for td, _ in items_sorted:
                cfg = self.kaggle_tasks_dir / "_solver_handoffs" / (td.name + ".json")
                if not cfg.is_file():
                    continue
                handoff = _read_json_safe(cfg)
                if (not isinstance(handoff, dict) or handoff.get("task") != td.name
                        or not all(isinstance(handoff.get(k), str) and handoff[k]
                                   for k in ("label", "source_run", "skill", "skills_dir"))):
                    continue
                rel = f"{handoff.get('source_run')}/u-local/DEV_BRIEF_NEXT.md"
                brief = next((b for b in briefs if b["source_label"] == rel), None)
                if brief and handoff.get("label"):
                    key = "handoff:" + hashlib.sha256(cfg.read_bytes()).hexdigest()
                    briefs.append({**brief, "id": key, "label": handoff["label"],
                                   "handoff": handoff, "config_file": cfg})
            supported_keys = [p["key"] for p in _PARAM_SCHEMA_LIST if "kaggle" in p["lines"]]
            stop_sem = _stop_semantics_for_line("kaggle")
            kaggle_runner_caps = resolve_runner_capabilities(kaggle_script, workdir=self.kaggle_repo_dir, line="kaggle")
            targets[tid] = {
                "id": tid,
                "line": "kaggle",
                "name": comp,
                "slug": comp,
                "metric": latest_doc.get("metric"),
                "direction": latest_sp.get("direction"),
                "direction_source": latest_sp.get("direction_source"),
                "direction_warning": latest_sp.get("direction_warning"),
                "competition_type": comp_type,
                "competition_deadline_utc": latest_doc.get("submission_deadline"),
                "test_account": None if main_only_contract else (selected_acct or (allowed_accts[0] if allowed_accts else None)),
                "main_account_locked": _KAGGLE_MAIN_ACCOUNT,
                "account_pool": account_pool,
                "online_submit_enabled": not platform_disabled_latest,
                "runner_kind": "kaggle_gen2_run",
                "python_path": kaggle_py,
                "script_path": kaggle_script,
                "workdir": self.kaggle_repo_dir,
                "output_root": self.kaggle_output_root,
                "image_receipts": image_receipts,
                "image_profile_options": kaggle_img_opts,
                "startpoints": startpoints,
                "briefs": briefs,
                "trees": trees,
                "resumable_runs": resumable,
                "defaults": defaults,
                "supported_params": supported_keys,
                "capabilities": {
                    "gpu_policy": "required",
                    "multi_gpu": True,
                    "max_gpus": 4,
                    "min_free_gib_floor": contract_min_free,
                    "supports_dynamic_gpu_borrow": True,
                    "dynamic_gpu_borrow_reason": None,
                    "borrow_min_free_large_gib": _BORROW_MIN_FREE_LARGE_GB,
                    "borrow_min_free_small_gib": _BORROW_MIN_FREE_SMALL_GB,
                    "borrow_large_gpu_threshold_gib": _BORROW_LARGE_GPU_THRESHOLD_GB,
                    "borrow_max_util_pct": _BORROW_MAX_UTIL_PCT,
                    "auth_mode_locked": contract_auth_mode,
                    "web_search_authorized": web_search_auth_latest,
                    "platform_submissions_disabled": platform_disabled_latest,
                    "platform_submissions_disabled_reason": latest_ban_reason,
                    "tree_locked": False,
                    "vision_can_disable": True,
                    "supports_host_profile": True,
                    "supports_greenfield": True,
                    "supports_resume": True,
                    "supports_memory_v2": kaggle_runner_caps["supports_memory_v2"],
                    "supports_context_reset": kaggle_runner_caps["supports_context_reset"],
                    "supports_pool_routing": kaggle_runner_caps["supports_pool_routing"],
                    "capabilities_source": kaggle_runner_caps["source"],
                    "preflight_mode": "host_profile",
                    "clean_startpoint_id": clean_sp_id,
                    "warm_startpoint_id": warm_sp_id,
                    "resume_mode_label": "原地续跑 (--resume · 锁定原策略)",
                    **stop_sem,
                },
            }
            targets[tid]["memory_sources_internal"] = build_target_memory_sources(
                targets[tid],
                gen2_runs=gen2_runs,
                gen2_state_dir=self.gen2_state_dir,
                output_root=self.kaggle_output_root,
            )

        for target in targets.values():
            active_runs = self._find_active_same_competition_runs(target, gen2_runs=gen2_runs, sd_states=sd_states)
            target["active_same_runs"] = active_runs
            pool = target["account_pool"]
            for account in pool:
                account["active_runs"] = [r["run_id"] for r in active_runs if account["account"] in r["submission_accounts"]]
        # ── 2. Darvin Gen 2 Targets ──────────────────────────────────────────
        gw_candidates = [pid for pid, p in env_profiles.items() if p.get("has_model_gateway")]
        default_darvin_gw = (
            "rsi-research-provider"
            if "rsi-research-provider" in gw_candidates
            else (
                "rsi-lab-kaggle-provider"
                if "rsi-lab-kaggle-provider" in gw_candidates
                else (gw_candidates[0] if gw_candidates else next(iter(env_profiles), ""))
            )
        )
        default_word_gw = (
            "rsi-research-provider"
            if "rsi-research-provider" in gw_candidates
            else default_darvin_gw
        )
        search_candidates = [pid for pid, p in env_profiles.items() if p.get("has_search_keys")]
        default_darvin_search = (
            "rsi-lab-provider"
            if "rsi-lab-provider" in search_candidates
            else (search_candidates[0] if search_candidates else "none")
        )
        darvin_stop_sem = _stop_semantics_for_line("darvin")
        darvin_office_img_opts = (
            [{"value": "office", "label": image_receipts["office"]["label"]}]
            if "office" in image_receipts
            else [{"value": "office", "label": "office (gen2-dev:office · 缺少本地回执)"}]
        )

        darvin_v012_toolbox_params = [
            *_TOOL_DEFAULT_KEYS, "default_skills", "l1_search_enabled", "search_profile",
            "fetch_enabled", "paper_enabled", "l2_egress_enabled", "l2_allow_public",
            "l2_proxy_url", "l2_allowed_domains", "enable_dr", "dr_max_per_day", "dr_timeout", "dr_min_remaining",
            "alt_worker_enabled", "alt_worker_model", "post_run_auto_u_local",
        ]
        darvin_v012_toolbox_defaults: Dict[str, Any] = {
            **{k: _PARAM_BY_KEY[k]["default"] for k in _TOOL_DEFAULT_KEYS},
            "default_skills": True,
            "l1_search_enabled": default_darvin_search != "none",
            "search_profile": default_darvin_search,
            "fetch_enabled": True,
            "paper_enabled": True,
            "l2_egress_enabled": True,
            "l2_allow_public": True,
            "l2_proxy_url": _DEFAULT_PROXY_URL,
            "l2_allowed_domains": "",
            "enable_dr": True,
            "dr_max_per_day": 50,
            "dr_timeout": 2400,
            "dr_min_remaining": 600,
            "alt_worker_enabled": True,
            "alt_worker_model": "claude-opus-5-5",
            "post_run_auto_u_local": True,
        }

        self._register_specialized_darvin_targets(
            targets=targets,
            darvin_py=darvin_py,
            default_darvin_gw=default_darvin_gw,
            default_word_gw=default_word_gw,
            image_receipts=image_receipts,
            darvin_office_img_opts=darvin_office_img_opts,
            darvin_v012_toolbox_params=darvin_v012_toolbox_params,
            darvin_v012_toolbox_defaults=darvin_v012_toolbox_defaults,
            darvin_stop_sem=darvin_stop_sem,
            gen2_runs=gen2_runs,
            sd_states=sd_states,
        )

        return {
            "targets": targets,
            "env_profiles": env_profiles,
            "image_receipts": image_receipts,
            "gen2_runs": list(gen2_runs),
            "sd_states": sd_states,
        }

    # ── Declarative Darvin Specialized Targets Manifest ──────────────────────

    def _darvin_manifest_allowed_roots(self) -> List[Path]:
        return [self.darvin_workspace_root, self.darvin_repo_dir]

    def _resolve_manifest_path(
        self,
        raw: Any,
        *,
        base_dir: Path,
        allowed_roots: Sequence[Path],
        expect: Optional[str] = None,
    ) -> Optional[Path]:
        if not isinstance(raw, str):
            return None
        s = raw.strip()
        if not s or _has_unsafe_path_syntax(s):
            return None
        cand = Path(s)
        if not cand.is_absolute():
            cand = base_dir / cand
        return _safe_resolve_under(cand, allowed_roots, expect=expect, allow_dot_segments=False)

    def _trusted_python_runtime_roots(self) -> Tuple[Path, ...]:
        home = Path.home()
        return (
            Path("/usr/bin"), Path("/usr/local/bin"), Path("/home/zengzhitao/miniconda3"),
            home / "miniconda3", home / "anaconda3", home / ".local/share/uv/python",
            Path("/opt"), Path("/mnt/zt/local/runtimes/python-toolchains"),
        )

    def _resolve_manifest_venv_python(self, raw: Any) -> Tuple[str, Optional[Path]]:
        """Validate venv python under allowed Darvin workspace roots (returns status: ok/missing/invalid)."""
        if not isinstance(raw, str) or not raw.strip() or _has_unsafe_path_syntax(raw.strip()):
            return "invalid", None
        s = raw.strip()
        cand = Path(s) if Path(s).is_absolute() else (self.darvin_workspace_root / s)
        if not cand.exists() and not cand.is_symlink():
            return "missing", None
        if not _PY_BASENAME_RE.match(cand.name) or cand.parent.name != "bin":
            return "invalid", None
        parts = cand.parts
        allowed_roots = self._darvin_manifest_allowed_roots()
        dot_idx = next((i for i, p in enumerate(parts) if p.startswith(".") and p not in (".", "..")), None)
        if dot_idx is not None and dot_idx > 0:
            workdir_cand = Path(*parts[:dot_idx])
            if _safe_resolve_under(workdir_cand, allowed_roots, expect="dir", allow_dot_segments=False) is None:
                return "invalid", None
            cur = workdir_cand
            for seg in parts[dot_idx:-1]:
                cur = cur / seg
                if cur.is_symlink() or not cur.is_dir():
                    return "invalid", None
            venv_dir = cand.parent.parent.resolve()
        else:
            parent_ok = _safe_resolve_under(cand.parent, allowed_roots, expect="dir", allow_dot_segments=False)
            if parent_ok is None:
                return "invalid", None
            venv_dir = parent_ok.parent.resolve()
        try:
            target_real = cand.resolve(strict=True)
        except OSError:
            return "invalid", None
        if not target_real.is_file() or not os.access(target_real, os.X_OK):
            return "invalid", None
        if target_real.is_relative_to(venv_dir):
            return ("ok", cand) if _PY_BASENAME_RE.match(target_real.name) else ("invalid", None)
        if not _PY3_BASENAME_RE.match(target_real.name):
            return "invalid", None
        for root in self._trusted_python_runtime_roots():
            try:
                r_root = root.resolve()
            except OSError:
                continue
            if root in (Path("/usr/bin"), Path("/usr/local/bin")):
                if target_real.parent == r_root:
                    return "ok", cand
            elif target_real.is_relative_to(r_root):
                return "ok", cand
        return "invalid", None

    def _resolve_manifest_dev_dir(self, raw: Any) -> Tuple[bool, Optional[Path]]:
        """Validate optional external dev_dir (rejecting traversal/escaping symlinks; allowing unmounted disk3 in tests)."""
        if raw is None or raw == "":
            return True, None
        if not isinstance(raw, str):
            return False, None
        s = raw.strip()
        if _has_unsafe_path_syntax(s):
            return False, None
        allowed = [
            self.darvin_workspace_root,
            self.darvin_repo_dir,
            self.darvin_output_root,
            Path("/mnt/disk3/zengzhitao/darvin-rsi"),
        ]
        cand = Path(s) if Path(s).is_absolute() else (self.darvin_workspace_root / s)
        if cand.exists() or cand.is_symlink():
            resolved = _safe_resolve_under(cand, allowed, expect="dir", allow_dot_segments=False)
            return (resolved is not None), resolved
        # Path does not exist on this host (e.g. unit-test fixture without /mnt/disk3): verify lexical containment
        norm_cand = Path(os.path.normpath(str(cand)))
        for root in allowed:
            try:
                norm_cand.relative_to(Path(os.path.normpath(str(root))))
                return True, norm_cand
            except ValueError:
                continue
        return False, None

    def _load_darvin_targets_manifest(self) -> List[Dict[str, Any]]:
        """Load declarative specialized Darvin target entries from launcher_targets.yaml (fail-closed per entry)."""
        manifest_path = self.darvin_targets_manifest or (self.darvin_repo_dir / "boards" / "launcher_targets.yaml")
        if manifest_path.is_symlink() or not manifest_path.is_file():
            return []
        doc = _read_yaml_safe(manifest_path)
        if not isinstance(doc, dict) or doc.get("schema_version") != _DARVIN_MANIFEST_SCHEMA_VERSION:
            return []
        entries = doc.get("targets")
        if not isinstance(entries, list):
            return []
        return [e for e in entries if isinstance(e, dict)]

    def _discover_word_sealed_champions(
        self,
        *,
        glob_pattern: str,
        required_files: Sequence[str],
    ) -> List[Dict[str, Any]]:
        """Discover sealed Word Delivery champions attested by private RUN.json + Host receipt + artifact SHA."""
        out: List[Dict[str, Any]] = []
        if not self.darvin_output_root.is_dir():
            return out
        try:
            word_runs = sorted(
                [p for p in self.darvin_output_root.glob(glob_pattern) if p.is_dir() and not p.is_symlink()],
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
        except OSError:
            return out
        seen_champ_shas: set[str] = set()
        for wr in word_runs:
            try:
                priv_run_p = _safe_resolve_under(
                    self.gen2_state_dir / wr.name / "RUN.json",
                    [self.gen2_state_dir],
                    expect="file",
                    allow_dot_segments=False,
                )
                if priv_run_p is None:
                    continue
                run_doc = _read_json_safe(priv_run_p) or {}
                if run_doc.get("phase") != "sealed" or not run_doc.get("writer_exited_at"):
                    continue
                host_rec_p = _safe_resolve_under(
                    self.gen2_state_dir / wr.name / "host" / "FINAL_SELECTION_RECEIPT.json",
                    [self.gen2_state_dir],
                    expect="file",
                    allow_dot_segments=False,
                )
                if host_rec_p is None:
                    continue
                pub_rec_p = _safe_resolve_under(wr / "FINAL_SELECTION_RECEIPT.json", [self.darvin_output_root], expect="file")
                hdoc = _read_json_safe(host_rec_p) or {}
                pdoc = (_read_json_safe(pub_rec_p) or {}) if pub_rec_p is not None else {}
                refs = hdoc.get("refs") if isinstance(hdoc.get("refs"), list) else []
                seats = hdoc.get("seats") if isinstance(hdoc.get("seats"), dict) else {}
                art_shas = hdoc.get("artifact_sha256s") if isinstance(hdoc.get("artifact_sha256s"), dict) else {}
                cid = str(refs[0]).strip() if refs else ""
                if not cid or "/" in cid or "\\" in cid or ".." in cid:
                    continue
                seat = seats.get(cid) if isinstance(seats.get(cid), dict) else {}
                exp_sha = str(seat.get("sha256") or art_shas.get(cid) or "").strip().lower()
                if not exp_sha or exp_sha in seen_champ_shas:
                    continue
                if pdoc:
                    p_refs = pdoc.get("refs") if isinstance(pdoc.get("refs"), list) else []
                    p_seats = pdoc.get("seats") if isinstance(pdoc.get("seats"), dict) else {}
                    p_art_shas = pdoc.get("artifact_sha256s") if isinstance(pdoc.get("artifact_sha256s"), dict) else {}
                    p_cid = str(p_refs[0]).strip() if p_refs else ""
                    p_seat_raw = p_seats.get(p_cid)
                    p_seat = p_seat_raw if isinstance(p_seat_raw, dict) else {}
                    p_sha = str(p_seat.get("sha256") or p_art_shas.get(p_cid) or "").strip().lower()
                    if p_cid != cid or p_sha != exp_sha:
                        continue
                resolved_prom = _safe_resolve_under(
                    self.gen2_state_dir / wr.name / "host" / "promoted" / cid,
                    [self.gen2_state_dir],
                    expect="dir",
                    allow_dot_segments=False,
                )
                if resolved_prom is None:
                    continue
                if any(
                    _safe_resolve_under(resolved_prom / rel_f, [resolved_prom], expect="file", allow_dot_segments=False) is None
                    for rel_f in required_files
                ):
                    continue
                if _compute_gen2_artifact_hash(resolved_prom) != exp_sha:
                    continue
                seen_champ_shas.add(exp_sha)
                dscore = hdoc.get("dev_score")
                deliv = hdoc.get("delivery") if isinstance(hdoc.get("delivery"), dict) else {}
                hard_p = deliv.get("cases_hard_passed")
                tot_c = deliv.get("cases_total")
                score_lbl = f"dev={float(dscore):.6f}" if isinstance(dscore, (int, float)) and not isinstance(dscore, bool) else "dev=?"
                hard_lbl = f" · {hard_p}/{tot_c} 硬通过" if (hard_p is not None and tot_c is not None) else ""
                # NEW-P1-10: Preserve original trusted receipt direction evidence (never let task defaults overwrite conflicts)
                priv_judge_doc = _read_json_safe(priv_run_p.parent / "JUDGE.json") or {}
                d_judge = priv_judge_doc.get("darvin") if isinstance(priv_judge_doc.get("darvin"), dict) else {}
                cand_dirs: List[int] = []
                for raw_d_src in (
                    hdoc.get("direction") if "direction" in hdoc else hdoc.get("metric_direction"),
                    deliv.get("direction") if "direction" in deliv else deliv.get("metric_direction"),
                    d_judge.get("direction") if "direction" in d_judge else d_judge.get("metric_direction"),
                    run_doc.get("direction") if isinstance(run_doc, dict) else None,
                ):
                    nd = normalize_trusted_direction(raw_d_src)
                    if nd is not None and nd not in cand_dirs:
                        cand_dirs.append(nd)
                champ_dir_conflict = len(cand_dirs) > 1
                champ_raw_dir = cand_dirs[0] if len(cand_dirs) == 1 else None
                out.append(
                    {
                        "id": f"word-champ:{wr.name}:{cid[:14]}",
                        "label": f"封存冠军 · {cid[:14]} ({score_lbl}{hard_lbl} · {wr.name})",
                        "kind": "darvin_sealed_champion",
                        "startpoint_kind": "history_carryover",
                        "candidate_id": cid,
                        "startpoint_path": str(resolved_prom),
                        "expected_sha256": exp_sha,
                        "receipt_path": str(host_rec_p),
                        "public_receipt_path": str(pub_rec_p) if pub_rec_p is not None else None,
                        "sealed_run_json_path": str(priv_run_p),
                        "t0_dev_score": float(dscore) if isinstance(dscore, (int, float)) and not isinstance(dscore, bool) else None,
                        "t0_entry": cid,
                        "round_id": wr.name,
                        "has_valid_seed": True,
                        "direction": champ_raw_dir,
                        "raw_direction": champ_raw_dir,
                        "direction_conflict": champ_dir_conflict,
                    }
                )
            except Exception as exc:
                _LOGGER.warning("Skipping malformed Word champion candidate %s: %s", wr.name, exc)
                continue
        return out

    @staticmethod
    def _validate_manifest_spec_types(spec: Dict[str, Any], seen_ids: set[str]) -> Optional[Tuple[str, str, str]]:
        """Validate manifest entry scalar/collection/enum types & unique id; return (tid, slug, rk) or None."""
        tid, slug, rk = spec.get("id"), spec.get("slug"), spec.get("runner_kind")
        if not (isinstance(tid, str) and tid.strip() and isinstance(slug, str) and slug.strip() and isinstance(rk, str)):
            return None
        tid, slug, rk = tid.strip(), slug.strip(), rk.strip()
        if tid in seen_ids or rk not in {"darvin_ppt322_gen2", "darvin_word_delivery_gen2"}:
            return None
        str_keys = (
            "name", "metric", "workdir", "runner_script", "fallback_workdir", "fallback_runner_script",
            "python_venv", "lock_file", "tree_path", "sealed_baselines_dir", "baseline_manifest_file",
            "default_t0_dir", "dev_dir", "fixed_worker", "resume_mode_label", "gateway_profile_key",
            "auth_mode_locked", "gpu_policy", "pack",
        )
        pack = spec.get("pack")
        if pack is not None and (not isinstance(pack, str) or not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", pack)):
            return None
        bool_keys = ("tree_locked", "vision_can_disable", "supports_greenfield", "supports_resume", "supports_dr_when_primary_workdir")
        if any(spec.get(k) is not None and not isinstance(spec.get(k), str) for k in str_keys):
            return None
        if any(spec.get(k) is not None and not isinstance(spec.get(k), bool) for k in bool_keys):
            return None
        for ik in ("subnet_id", "max_gpus", "min_free_gib_floor"):
            v = spec.get(ik)
            if v is not None and (isinstance(v, bool) or not isinstance(v, int) or (ik != "subnet_id" and v < 0)):
                return None
        if spec.get("gpu_policy") is not None and spec["gpu_policy"].strip() not in _ALLOWED_GPU_POLICIES:
            return None
        if spec.get("auth_mode_locked") is not None and spec["auth_mode_locked"].strip() not in _ALLOWED_AUTH_LOCKS:
            return None
        if spec.get("gateway_profile_key") is not None and spec["gateway_profile_key"].strip() not in _ALLOWED_GW_KEYS:
            return None
        fb_venvs = spec.get("fallback_python_venvs")
        if fb_venvs is not None and not (isinstance(fb_venvs, list) and all(isinstance(x, str) and x.strip() for x in fb_venvs)):
            return None
        if any(spec.get(dk) is not None and not isinstance(spec.get(dk), dict) for dk in ("defaults", "default_startpoint", "champion_discovery")):
            return None
        def_sp = spec.get("default_startpoint") or {}
        if "t0_dev_score" in def_sp and def_sp["t0_dev_score"] is not None:
            sc = def_sp["t0_dev_score"]
            if isinstance(sc, bool) or not isinstance(sc, (int, float)):
                return None
        if any(def_sp.get(sk) is not None and not isinstance(def_sp.get(sk), str) for sk in ("id", "label", "kind", "startpoint_kind", "candidate_id")):
            return None
        champ_cfg = spec.get("champion_discovery") or {}
        if "glob" in champ_cfg and champ_cfg["glob"] is not None:
            cg = champ_cfg["glob"]
            if not isinstance(cg, str) or not cg.strip() or any(c in cg for c in ("/", "\\", "..", "\x00")):
                return None
        if "required_files" in champ_cfg and champ_cfg["required_files"] is not None:
            rf = champ_cfg["required_files"]
            if not isinstance(rf, list) or not rf:
                return None
            for item in rf:
                if not isinstance(item, str) or not item.strip() or item.startswith("/") or "\\" in item or _has_unsafe_path_syntax(item) or any(seg.startswith(".") for seg in Path(item).parts):
                    return None
        return tid, slug, rk

    def _register_specialized_darvin_targets(
        self,
        *,
        targets: Dict[str, Dict[str, Any]],
        darvin_py: Path,
        default_darvin_gw: str,
        default_word_gw: str,
        image_receipts: Dict[str, Dict[str, Any]],
        darvin_office_img_opts: List[Dict[str, Any]],
        darvin_v012_toolbox_params: Sequence[str],
        darvin_v012_toolbox_defaults: Dict[str, Any],
        darvin_stop_sem: Dict[str, Any],
        gen2_runs: Sequence[Dict[str, Any]],
        sd_states: Dict[str, Dict[str, str]],
    ) -> None:
        """Register specialized Darvin runners declared in launcher_targets.yaml (strict per-entry isolation)."""
        allowed_roots = self._darvin_manifest_allowed_roots()
        seen_ids: set[str] = set(targets.keys())
        for idx, spec in enumerate(self._load_darvin_targets_manifest()):
            try:
                validated = self._validate_manifest_spec_types(spec, seen_ids)
                if validated is None:
                    _LOGGER.warning("Skipping invalid or duplicate Darvin manifest entry #%d (%r)", idx, spec.get("id"))
                    continue
                tid, slug, rk = validated

                raw_path_fields = [
                    spec.get(k) for k in (
                        "workdir", "runner_script", "fallback_workdir", "fallback_runner_script",
                        "python_venv", "lock_file", "tree_path", "sealed_baselines_dir",
                        "baseline_manifest_file", "default_t0_dir", "dev_dir",
                    )
                ] + list(spec.get("fallback_python_venvs") or ())
                if any(isinstance(v, str) and v.strip() and _has_unsafe_path_syntax(v.strip()) for v in raw_path_fields):
                    continue

                # Resolve primary or fallback (workdir, runner_script) strictly inside allowed_roots
                primary_workdir = self._resolve_manifest_path(spec.get("workdir"), base_dir=self.darvin_workspace_root, allowed_roots=allowed_roots, expect="dir")
                primary_script = self._resolve_manifest_path(spec.get("runner_script"), base_dir=primary_workdir, allowed_roots=allowed_roots, expect="file") if primary_workdir is not None else None
                used_primary = primary_script is not None
                workdir, script_path = primary_workdir, primary_script
                if script_path is None and spec.get("fallback_workdir"):
                    fb_workdir = self._resolve_manifest_path(spec.get("fallback_workdir"), base_dir=self.darvin_workspace_root, allowed_roots=allowed_roots, expect="dir")
                    fb_script = self._resolve_manifest_path(spec.get("fallback_runner_script") or spec.get("runner_script"), base_dir=fb_workdir, allowed_roots=allowed_roots, expect="file") if fb_workdir is not None else None
                    if fb_script is not None:
                        workdir, script_path = fb_workdir, fb_script
                if workdir is None or script_path is None:
                    continue

                # Resolve python interpreter strictly: missing falls through; invalid fails closed
                resolved_py: Optional[Path] = None
                py_rejected = False
                for cand_py in [spec.get("python_venv")] + list(spec.get("fallback_python_venvs") or ()):
                    if not cand_py:
                        continue
                    py_status, py_path = self._resolve_manifest_venv_python(cand_py)
                    if py_status == "invalid":
                        py_rejected = True
                        break
                    if py_status == "ok" and py_path is not None:
                        resolved_py = py_path
                        break
                if py_rejected:
                    _LOGGER.warning("Rejected untrusted python_venv for manifest target %s", tid)
                    continue
                target_py = resolved_py if resolved_py is not None else darvin_py

                # Lock file MUST resolve strictly under allowed_roots (fail-closed)
                lock_raw = str(spec.get("lock_file") or "gen2_thin.lock.json").strip()
                lock_file = self._resolve_manifest_path(lock_raw, base_dir=workdir, allowed_roots=allowed_roots, expect="file")
                if lock_file is None:
                    _LOGGER.warning("Rejected missing/escaping lock_file %r for target %s", lock_raw, tid)
                    continue

                dev_ok, dev_dir_resolved = self._resolve_manifest_dev_dir(spec.get("dev_dir"))
                if not dev_ok:
                    continue

                # Optional tree_path MUST resolve strictly under allowed_roots when declared (fail-closed)
                tree_path: Optional[Path] = None
                if spec.get("tree_path") is not None and str(spec["tree_path"]).strip():
                    raw_tp = str(spec["tree_path"]).strip()
                    tree_path = self._resolve_manifest_path(raw_tp, base_dir=workdir, allowed_roots=allowed_roots, expect="file")
                    if tree_path is None:
                        _LOGGER.warning("Rejected missing/escaping tree_path %r for target %s", raw_tp, tid)
                        continue

                # Discover startpoints
                startpoints: List[Dict[str, Any]] = []
                def_sp = spec.get("default_startpoint") or {}
                if rk == "darvin_ppt322_gen2":
                    sealed_dir = (
                        self._resolve_manifest_path(
                            spec.get("sealed_baselines_dir"), base_dir=workdir, allowed_roots=allowed_roots, expect="dir"
                        )
                        if spec.get("sealed_baselines_dir")
                        else None
                    )
                    manifest_fname = str(spec.get("baseline_manifest_file") or "H4_BASELINE_MANIFEST.json").strip()
                    h4_manifest = (
                        _safe_resolve_under(sealed_dir / manifest_fname, [sealed_dir], expect="file")
                        if sealed_dir is not None and manifest_fname and not _has_unsafe_path_syntax(manifest_fname)
                        else None
                    )
                    h4_doc = _read_json_safe(h4_manifest) if h4_manifest is not None else None
                    h4_valid = (
                        isinstance(h4_doc, dict)
                        and isinstance(h4_doc.get("gen2_artifact_sha256"), str)
                        and bool(str(h4_doc.get("gen2_artifact_sha256") or "").strip())
                    )
                    h4_expected_name = (
                        Path(str(h4_doc["sealed_dir"])).name
                        if (h4_valid and isinstance(h4_doc.get("sealed_dir"), str) and h4_doc["sealed_dir"].strip())
                        else None
                    )
                    if sealed_dir is not None and h4_manifest is not None and h4_valid:
                        for child in sorted(sealed_dir.iterdir()):
                            resolved_sp = _safe_resolve_under(child, [sealed_dir], expect="dir")
                            if resolved_sp is None:
                                continue
                            if h4_expected_name and resolved_sp.name != h4_expected_name:
                                continue
                            startpoints.append(
                                {
                                    "id": f"ppt-sealed:{resolved_sp.name}",
                                    "label": f"封存基线 · {resolved_sp.name[:32]}",
                                    "kind": "darvin_sealed_baseline",
                                    "startpoint_kind": "history_carryover",
                                    "startpoint_path": str(resolved_sp),
                                    "baseline_dir": str(resolved_sp),
                                    "baseline_manifest": str(h4_manifest),
                                    "t0_entry": resolved_sp.name,
                                }
                            )
                    startpoints.append(
                        {
                            "id": str(def_sp.get("id") or "ppt-default"),
                            "label": str(def_sp.get("label") or "PPT #322 默认冷启动基线 (clean_skeleton)"),
                            "kind": str(def_sp.get("kind") or "darvin_default"),
                            "startpoint_kind": str(def_sp.get("startpoint_kind") or "clean_skeleton"),
                            "startpoint_path": None,
                            "baseline_dir": "",
                            "baseline_manifest": "",
                            "t0_entry": "默认冷启动基线",
                        }
                    )
                    resumable = self._discover_resumable_runs("darvin", slug, gen2_runs=gen2_runs, sd_states=sd_states)
                    supported = list(
                        dict.fromkeys(
                            [
                                "start_mode", "startpoint_id", "resume_run_id", "dev_brief_id", "run_label",
                                "tree_enabled", "tree_writeback_enabled", "isolate_cache", "image_profile", "seconds", "seal_buffer",
                                "early_finish", "max_cost_usd", "subagent_max_cost_usd", "max_requests",
                                "score_timeout", "delivery_timeout", "worker", "gpu_enabled", "gpu_indices",
                                "min_free_gib", "cpus", "memory_gib", "shm_gib", "pids", "auth_mode",
                                "model", "thinking", "gateway_profile", "judge_preset", "judge_route_mode",
                                "subagent_enabled", "subagent_model", "subagent_route_mode", "personal_reserve_credits",
                                "subagent_gateway_profile", "subagent_thinking", "vision",
                                *darvin_v012_toolbox_params,
                                "post_run_notify",
                            ]
                        )
                    )
                else:
                    champ_cfg = spec.get("champion_discovery") or {}
                    champ_glob = str(champ_cfg.get("glob") or "darvin-word-*")
                    champ_req = tuple(
                        str(x)
                        for x in (
                            champ_cfg.get("required_files")
                            or ("DARVIN_DELIVERY.json", "VALUES.yaml", "service/Dockerfile", "service/main.py")
                        )
                    )
                    startpoints.extend(self._discover_word_sealed_champions(glob_pattern=champ_glob, required_files=champ_req))
                    default_t0 = (
                        self._resolve_manifest_path(
                            spec.get("default_t0_dir"), base_dir=self.darvin_workspace_root, allowed_roots=allowed_roots, expect="dir"
                        )
                        if spec.get("default_t0_dir")
                        else None
                    )
                    startpoints.append(
                        {
                            "id": str(def_sp.get("id") or "word-default"),
                            "label": str(def_sp.get("label") or "Word Delivery 原始 T0 基线 (word-docx-dev T0 · 0.428571)"),
                            "kind": str(def_sp.get("kind") or "darvin_default"),
                            "startpoint_kind": str(def_sp.get("startpoint_kind") or "history_carryover"),
                            "candidate_id": str(def_sp.get("candidate_id") or "word-t0"),
                            "startpoint_path": str(default_t0) if default_t0 is not None else None,
                            "t0_dev_score": float(def_sp.get("t0_dev_score", 0.428571)),
                            "t0_entry": str(def_sp.get("candidate_id") or "word-t0"),
                        }
                    )
                    resumable = []
                    supported = list(
                        dict.fromkeys(
                            [
                                "start_mode", "startpoint_id", "dev_brief_id", "isolate_cache", "run_label",
                                "image_profile", "seconds", "seal_buffer", "early_finish", "max_cost_usd",
                                "subagent_max_cost_usd", "max_requests", "score_timeout", "delivery_timeout",
                                "cpus", "memory_gib", "shm_gib", "pids", "model", "thinking",
                                "gateway_profile", "judge_preset", "judge_route_mode", "subagent_enabled",
                                "subagent_model", "subagent_route_mode", "personal_reserve_credits", "subagent_thinking",
                                "vision",
                                *darvin_v012_toolbox_params,
                                "post_run_notify",
                            ]
                        )
                    )

                supported = [key for key in supported if not key.startswith("batch_llm_")]
                for key in (
                    "subagent_gateway_profile", "tree_enabled", "tree_writeback_enabled", "tree_source_id",
                    "memory_sources", "memory_delivery_mode", "context_auto_compact",
                    "context_reset_interval_min", "context_reset_context_tokens", "post_run_save_assets",
                ):
                    if key not in supported:
                        supported.append(key)
                if astra63.declared(spec):
                    if "auth_mode" not in supported:
                        supported.append("auth_mode")
                    supported.append("quota_limit")
                spec_metric = str(spec.get("metric") or "case_mean_score")
                spec_dir = normalize_trusted_direction(
                    spec.get("direction") if "direction" in spec else spec.get("metric_direction")
                )
                spec_dir_source = "contract" if spec_dir is not None else "unknown"
                spec_dir_warn = (
                    None
                    if spec_dir is not None
                    else "Darvin 任务配置未声明可信 direction（仅在起点或同尺回执提供时可用），否则关闭自动择优"
                )
                for sp_item in startpoints:
                    sp_item.setdefault("metric", spec_metric)
                    item_dir = normalize_trusted_direction(
                        sp_item.get("raw_direction")
                        if sp_item.get("raw_direction") is not None
                        else (sp_item.get("direction") if "direction" in sp_item else sp_item.get("metric_direction"))
                    )
                    if item_dir is not None:
                        sp_item["raw_direction"] = item_dir
                    if sp_item.get("direction_conflict") is True:
                        sp_item["direction"] = None
                        sp_item["direction_source"] = "conflict"
                        sp_item["direction_warning"] = "Darvin 起点回执内部 direction 声明冲突，已关闭自动择优"
                    elif item_dir is not None and spec_dir is not None and item_dir != spec_dir:
                        sp_item["direction"] = None
                        sp_item["direction_source"] = "conflict"
                        sp_item["direction_conflict"] = True
                        sp_item["direction_warning"] = (
                            f"Darvin 起点 direction ({item_dir}) 与任务 direction ({spec_dir}) 冲突，已关闭自动择优"
                        )
                    elif item_dir is not None:
                        sp_item["direction"] = item_dir
                        sp_item["direction_source"] = "startpoint"
                        sp_item["direction_warning"] = None
                    elif spec_dir is not None:
                        sp_item["direction"] = spec_dir
                        sp_item["direction_source"] = "contract"
                        sp_item["direction_warning"] = None
                    else:
                        sp_item["direction"] = None
                        sp_item["direction_source"] = "unknown"
                        sp_item["direction_warning"] = spec_dir_warn
                    sp_item.setdefault("fixed_split", None)
                    sp_item.setdefault("competition_type", rk)
                    sp_item.setdefault("readonly_mounts", [])
                    sp_item.setdefault("stripped_carryover_mounts", [])

                spec_tree_label = _rel_tree_label(tree_path, workdir, self.darvin_workspace_root)
                briefs = self._discover_readonly_briefs(slug, gen2_runs=gen2_runs, line="darvin")
                gw_key = str(spec.get("gateway_profile_key") or ("word" if rk == "darvin_word_delivery_gen2" else "darvin"))
                gw_default = default_word_gw if gw_key == "word" else default_darvin_gw

                raw_defaults = dict(spec.get("defaults") or {})
                darvin_task_timeouts = _resolve_task_timeouts(
                    slug,
                    "darvin",
                    task_defaults=_extract_valid_task_timeout_defaults(raw_defaults) or _extract_valid_task_timeout_defaults(spec),
                )
                defaults: Dict[str, Any] = {
                    **raw_defaults,
                    **darvin_v012_toolbox_defaults,
                    "score_timeout": darvin_task_timeouts["score_timeout"],
                    "delivery_timeout": darvin_task_timeouts["delivery_timeout"],
                    "startpoint_id": startpoints[0]["id"],
                    "gateway_profile": gw_default,
                    "dev_brief_id": "none",
                    "tree_enabled": False,
                    "tree_source_id": "none",
                    "dr_allowed_providers": ["chatgpt_dr"],
                    "dr_allow_follow_up": False,
                    "tree_writeback_enabled": False,
                    "memory_sources": [],
                    "memory_delivery_mode": "manual",
                    "context_auto_compact": True,
                    "context_reset_interval_min": 0,
                    "context_reset_context_tokens": 0,
                    "post_run_save_assets": True,
                    "subagent_gateway_profile": gw_default,
                }
                defaults = {k: v for k, v in defaults.items() if not k.startswith("batch_llm_")}
                if "judge_preset" not in defaults:
                    defaults["judge_preset"] = _DEFAULT_DARVIN_JUDGE_PRESET
                if "judge_route_mode" not in defaults:
                    defaults["judge_route_mode"] = ROUTE_PERSONAL_THEN_RSI
                if "subagent_route_mode" not in defaults:
                    defaults["subagent_route_mode"] = ROUTE_PERSONAL_THEN_RSI
                if "personal_reserve_credits" not in defaults:
                    defaults["personal_reserve_credits"] = default_reserve_for_window(self._active_phanthy_window_kind())
                if rk == "darvin_ppt322_gen2":
                    defaults["resume_run_id"] = ""
                if "post_run_notify" not in defaults:
                    defaults["post_run_notify"] = True

                darvin_runner_caps = resolve_runner_capabilities(
                    script_path, workdir=workdir, line="darvin", lock_file=lock_file,
                )
                caps: Dict[str, Any] = {
                    "gpu_policy": str(spec.get("gpu_policy") or "optional"),
                    "multi_gpu": False,
                    "max_gpus": int(spec.get("max_gpus") if spec.get("max_gpus") is not None else (1 if rk == "darvin_ppt322_gen2" else 0)),
                    "min_free_gib_floor": int(spec.get("min_free_gib_floor") if spec.get("min_free_gib_floor") is not None else (4 if rk == "darvin_ppt322_gen2" else 0)),
                    "supports_dynamic_gpu_borrow": False,
                    "dynamic_gpu_borrow_reason": "Darvin 服务包使用本机专用 GPU 或 CPU",
                    "auth_mode_locked": spec.get("auth_mode_locked"),
                    "astra63": astra63.declared(spec),
                    "early_finish_locked": None,
                    "web_search_authorized": True,
                    "supports_l1_search": True,
                    "supports_fetch": True,
                    "supports_paper": True,
                    "supports_l2_egress": True,
                    "supports_l3_dr": True,
                    "supports_alt_worker": True,
                    "supports_default_skills": True,
                    "tree_locked": False,
                    "vision_can_disable": bool(spec.get("vision_can_disable", False)),
                    "supports_host_profile": True,
                    "supports_greenfield": bool(spec.get("supports_greenfield", False)),
                    "supports_resume": bool(spec.get("supports_resume", rk == "darvin_ppt322_gen2")),
                    "supports_auto_u_local": True,
                    "supports_memory_v2": darvin_runner_caps["supports_memory_v2"],
                    "supports_context_reset": darvin_runner_caps["supports_context_reset"],
                    "supports_pool_routing": darvin_runner_caps["supports_pool_routing"],
                    "capabilities_source": darvin_runner_caps["source"],
                    "preflight_mode": "host_profile",
                    "clean_startpoint_id": None,
                    "warm_startpoint_id": startpoints[0]["id"],
                    "resume_mode_label": spec.get("resume_mode_label"),
                    **darvin_stop_sem,
                }
                if spec.get("fixed_worker"):
                    caps["fixed_worker"] = str(spec["fixed_worker"])

                entry: Dict[str, Any] = {
                    "id": tid,
                    "line": "darvin",
                    "name": str(spec.get("name") or tid),
                    "slug": slug,
                    "subnet_id": spec.get("subnet_id"),
                    "metric": str(spec.get("metric") or "case_mean_score"),
                    "direction": spec_dir,
                    "direction_source": spec_dir_source,
                    "direction_warning": spec_dir_warn,
                    "online_submit_enabled": False,
                    "runner_kind": rk,
                    "pack": spec.get("pack"),
                    "python_path": target_py,
                    "script_path": script_path,
                    "workdir": workdir,
                    "lock_file": lock_file,
                    "output_root": self.darvin_output_root,
                    "image_receipts": image_receipts,
                    "image_profile_options": darvin_office_img_opts,
                    "startpoints": startpoints,
                    "briefs": briefs,
                    "trees": {entry["run_id"]: entry for entry in discover_published_trees(
                        competition=slug, output_root=self.darvin_output_root, gen2_state_dir=self.gen2_state_dir,
                        gen2_runs=gen2_runs, line="darvin", expected_metric=spec_metric, expected_target_id=tid, agent_only=True,
                    )},
                    "resumable_runs": resumable,
                    "defaults": defaults,
                    "supported_params": supported,
                    "capabilities": caps,
                }
                if dev_dir_resolved is not None:
                    entry["dev_dir"] = dev_dir_resolved
                if tree_path is not None:
                    entry["tree_path"] = tree_path
                if spec_tree_label is not None:
                    entry["tree_source_label"] = spec_tree_label
                if rk == "darvin_word_delivery_gen2":
                    entry["supports_dr"] = bool(spec.get("supports_dr_when_primary_workdir", True)) and used_primary
                entry["memory_sources_internal"] = build_target_memory_sources(
                    entry,
                    gen2_runs=gen2_runs,
                    gen2_state_dir=self.gen2_state_dir,
                    output_root=self.darvin_output_root,
                )
                targets[tid] = entry
                seen_ids.add(tid)
            except Exception as exc:
                _LOGGER.warning("Skipping malformed Darvin manifest entry #%d (%r): %s", idx, spec.get("id"), exc)
                continue


    # ── Public API: GET /api/launcher/catalog ────────────────────────────────

    def _active_phanthy_window_kind(self) -> Optional[str]:
        provider = getattr(self, "phanthy_quota_provider", None)
        if not callable(provider):
            return None
        try:
            svc = provider()
            if svc is None:
                return None
            snap = svc.get_snapshot()
            if isinstance(snap, dict) and snap.get("available"):
                wk = str(snap.get("window_kind") or "").strip().lower()
                return wk or None
        except Exception:
            return None
        return None

    def get_catalog(
        self,
        *,
        machines: Sequence[Dict[str, Any]] = (),
        cockpit_available: bool = False,
        gen2_runs: Sequence[Dict[str, Any]] = (),
        probe_dr: bool = False,
    ) -> Dict[str, Any]:
        reg = self._build_internal_registry(gen2_runs=gen2_runs)
        env_profiles = reg["env_profiles"]
        profile_list = [
            {
                "id": p["id"],
                "label": p["label"],
                "group": p["group"],
                "roles": list(p.get("roles") or ()),
                "has_model_gateway": bool(p.get("has_model_gateway")),
                "has_search_keys": bool(p.get("has_search_keys")),
                "exists": True,
            }
            for p in env_profiles.values()
        ]
        gw_profile_list = [p for p in profile_list if p["has_model_gateway"]]
        search_profile_list = [p for p in profile_list if p["has_search_keys"]]

        public_targets: List[Dict[str, Any]] = []
        for t in reg["targets"].values():
            public_targets.append(
                {
                    "id": t["id"],
                    "line": t["line"],
                    "name": t["name"],
                    "slug": t["slug"],
                    "subnet_id": t.get("subnet_id"),
                    "metric": t.get("metric"),
                    "direction": t.get("direction"),
                    "direction_source": t.get("direction_source"),
                    "direction_warning": t.get("direction_warning"),
                    "competition_type": t.get("competition_type"),
                    "competition_deadline_utc": t.get("competition_deadline_utc"),
                    "test_account": t.get("test_account"),
                    "main_account_locked": t.get("main_account_locked"),
                    "account_pool": list(t.get("account_pool") or ()),
                    "online_submit_enabled": t.get("online_submit_enabled"),
                    "runner_kind": t["runner_kind"],
                    **({"runner_script": Path(t["script_path"]).name, "pack": t.get("pack")} if t["line"] == "darvin" else {}),
                    "tree_source": t.get("tree_source") or "none",
                    "tree_source_label": t.get("tree_source_label"),
                    "tree_available": bool(t.get("tree_path") or t.get("trees")),
                    "tree_sources": [{"id": rid, "label": _published_tree_label(entry), "startpoint_ids": entry.get("startpoint_ids")}
                                     for rid, entry in t.get("trees", {}).items()],
                    "memory_sources": sanitize_public_memory_sources(t.get("memory_sources_internal") or ()),
                    "capabilities": dict(t.get("capabilities") or {}),
                    "defaults": dict(t["defaults"]),
                    "supported_params": list(t["supported_params"]),
                    "image_profile_options": list(t.get("image_profile_options") or ()),
                    "startpoints": [
                        {
                            "id": sp["id"],
                            "label": sp["label"],
                            "kind": sp["kind"],
                            "startpoint_kind": sp.get("startpoint_kind") or "history_carryover",
                            "candidate_id": sp.get("candidate_id"),
                            "expected_sha256": sp.get("expected_sha256"),
                            "t0_dev_score": sp.get("t0_dev_score"),
                            "t0_entry": sp.get("t0_entry"),
                            "metric": sp.get("metric"),
                            "direction": sp.get("direction"),
                            "direction_source": sp.get("direction_source"),
                            "direction_warning": sp.get("direction_warning"),
                            "fixed_split": sp.get("fixed_split"),
                            "competition_type": sp.get("competition_type"),
                            "readonly_mounts": list(sp.get("readonly_mounts") or ()),
                            "stripped_carryover_mounts": list(sp.get("stripped_carryover_mounts") or ()),
                            "round_id": sp.get("round_id"),
                            "auth_mode": sp.get("auth_mode"),
                            "contract_subagent": sp.get("contract_subagent"),
                            "allowed_models": sp.get("allowed_models"),
                            "model": sp.get("model"),
                            "astra63": bool(sp.get("astra63") or astra63.subscription_target(t)),
                            "min_free_gib": sp.get("min_free_gib"),
                            "online_tools": sp.get("online_tools"),
                            "submission_deadline": sp.get("submission_deadline"),
                            "carryover_mounts": sp.get("carryover_mounts") or [],
                            "asset_policy_available": bool(sp.get("asset_policy_path")),
                            "account_allowlist": sp.get("account_allowlist"),
                            "test_pool": sp.get("test_pool"),
                            "platform_submissions_disabled": bool(sp.get("platform_submissions_disabled", False)),
                            "platform_submissions_disabled_reason": sp.get("platform_submissions_disabled_reason"),
                            "snapshot": bool(sp.get("snapshot")),
                            "has_valid_seed": sp.get("has_valid_seed", True),
                        }
                        for sp in t["startpoints"]
                    ],
                    "dev_briefs": [
                        {
                            "id": b["id"],
                            "label": b["label"],
                            "kind": b["kind"],
                            "source_label": b["source_label"],
                            "size_bytes": b["size_bytes"],
                            "has_tree": b["source_label"].split("/")[0] in t.get("trees", {}),
                            "task_id": "task:" + b["handoff"]["task"] if b.get("handoff") else None,
                            "mount": (b.get("handoff") or {}).get("mount_name"),
                            "skill": Path(b["handoff"]["skill"]).name if b.get("handoff") else None,
                        }
                        for b in t.get("briefs", ())
                    ],
                    "resumable_runs": [
                        {
                            "run_id": r["run_id"],
                            "phase": r["phase"],
                            "worker": r.get("worker"),
                            "resume_kind": r.get("resume_kind"),
                            "label": r["label"],
                            "score_timeout": _extract_frozen_timeout(r.get("launch_policy"), "score_timeout"),
                            "delivery_timeout": _extract_frozen_timeout(r.get("launch_policy"), "delivery_timeout"),
                            "gpu_borrow_mode": str((r.get("launch_policy") or {}).get("gpu_borrow_mode") or "dedicated"),
                            "gpu_borrow_allow_idle_serving": bool((r.get("launch_policy") or {}).get("gpu_borrow_allow_idle_serving", False)),
                            "gpu_borrow_max_concurrent_jobs": int((r.get("launch_policy") or {}).get("gpu_borrow_max_concurrent_jobs") or 1),
                        }
                        for r in t.get("resumable_runs", ())
                    ],
                    "profiles": {
                        "models": list(_KNOWN_MODELS) + ([astra63.OPTION] if (
                            astra63.subscription_target(t) or any(sp.get("astra63") for sp in t["startpoints"])
                        ) else []),
                        "gateway_profiles": gw_profile_list,
                        "search_profiles": [{"id": "none", "label": "关闭 (默认)"}] + search_profile_list,
                    },
                }
            )

        kaggle_py_probe = self._probe_python(self.kaggle_repo_dir / ".venv/bin/python")
        darvin_py_probe = self._probe_python(self.darvin_repo_dir / ".venv/bin/python")
        if probe_dr:
            dr_health = self._dr_health_fetcher(self.dr_health_url, 2.0)
        else:
            dr_health = {
                "ok": None,
                "probed": False,
                "url": self.dr_health_url,
                "detail": "on_demand_probe_only",
            }
        systemd_health = self._probe_systemd_user()
        global_kaggle_accounts = self._discover_kaggle_accounts()
        alerts_doc = self.get_alerts()

        return {
            "generated_at": round(self._clock(), 3),
            "lines": [
                {"id": "kaggle", "label": "Kaggle 实盘", "enabled": True, "reserved": False},
                {"id": "darvin", "label": "Darvin 实盘", "enabled": True, "reserved": False},
                {
                    "id": "research",
                    "label": "RSI 研究",
                    "enabled": False,
                    "reserved": True,
                    "note": "架构已预留扩展位，本阶段先做 Kaggle + Darvin 双线实盘",
                },
            ],
            "targets": public_targets,
            "kaggle_accounts": global_kaggle_accounts,
            "l2_proxy_presets": list(_L2_PROXY_PRESETS),
            "judge_presets": list(_DARVIN_JUDGE_PRESET_OPTIONS),
            "pool_routing_catalog": export_pool_routing_catalog(window_kind=self._active_phanthy_window_kind()),
            "views": self.get_views(),
            "templates": self.get_templates().get("templates", []),
            "alerts_summary": {
                "unread_count": alerts_doc["unread_count"],
                "recent": alerts_doc["alerts"][:8],
            },
            "machines": {
                "cockpit_available": bool(cockpit_available),
                "items": list(machines),
            },
            "services": {
                "deep_research": dr_health,
                "cockpit": {"ok": bool(cockpit_available)},
                "systemd_user": systemd_health,
                "kaggle_python": kaggle_py_probe,
                "darvin_python": darvin_py_probe,
            },
            "param_groups": list(_PARAM_GROUPS),
            "param_schema": list(_PARAM_SCHEMA_LIST),
            "view_presets": {
                "essential": [p["key"] for p in _PARAM_SCHEMA_LIST if p["tier"] == "essential"],
                "standard": [p["key"] for p in _PARAM_SCHEMA_LIST if p["tier"] in ("essential", "standard")],
                "all": [p["key"] for p in _PARAM_SCHEMA_LIST],
            },
        }


    def _ensure_kaggle_clean_seed(self, competition: str, t0_entry: str) -> Optional[Path]:
        """Materialize a minimal read-only clean skeleton directory with zero historical solution code."""
        import zipfile

        base_dir = (self.plans_path.parent if self.plans_path is not None else self.jobs_path.parent) / "clean-seeds"
        slug = re.sub(r"[^a-z0-9._-]+", "-", competition.lower()).strip("-") or "kaggle"
        seed_dir = base_dir / f"kaggle-{slug}"
        entry_rel = Path(t0_entry).name or "candidate.py"
        entry_file = seed_dir / entry_rel
        if seed_dir.is_dir() and entry_file.is_file():
            return seed_dir.resolve()
        try:
            seed_dir.mkdir(parents=True, exist_ok=True)
            if seed_dir.exists():
                seed_dir.chmod(0o755)
            readme = seed_dir / "README.md"
            if not readme.exists():
                readme.write_text(
                    f"# Clean Greenfield Skeleton ({competition})\n\n"
                    f"This is an isolated clean startpoint containing zero prior-round solution code.\n"
                    f"Implement your solution from scratch and produce `{entry_rel}`.\n",
                    encoding="utf-8",
                )
            if not entry_file.exists():
                suf = entry_file.suffix.lower()
                if suf == ".ipynb":
                    nb = {
                        "cells": [],
                        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
                        "nbformat": 4,
                        "nbformat_minor": 5,
                    }
                    entry_file.write_text(json.dumps(nb, indent=2) + "\n", encoding="utf-8")
                elif suf == ".zip":
                    with zipfile.ZipFile(entry_file, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                        zf.writestr("README.txt", f"Clean greenfield skeleton placeholder for {competition}\n")
                elif suf == ".py":
                    entry_file.write_text(f"# Clean greenfield skeleton for {competition}\n", encoding="utf-8")
                else:
                    entry_file.write_text("", encoding="utf-8")
            for p in (readme, entry_file):
                if p.is_file():
                    p.chmod(0o444)
            seed_dir.chmod(0o555)
            return seed_dir.resolve()
        except OSError:
            return None
