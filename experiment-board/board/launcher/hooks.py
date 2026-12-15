"""Systemd quoting and Scheme A post-run hook script generator (U-Local + completion alerts)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

from board.tree_handoff import (
    build_u_local_launch_context,
    discover_latest_published_tree_next,
    ensure_gen_lock_file,
    populate_resume_original_tree_path,
    render_post_run_hook_script,
    resolve_effective_kaggle_tree_path,
    resolve_kaggle_tree_for_preflight,
    update_u_local_launch_status,
    verify_published_tree_next_candidate,
)


def _systemd_quote(value: str) -> str:
    return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'


class LauncherHooksMixin:
    """Post-run hook generation (U-Local v2 shared candidate/lock/launch context + completion alerts)."""

    _systemd_quote = staticmethod(_systemd_quote)

    def _build_post_run_cfg(
        self,
        *,
        run_id: str,
        run_dir: Path,
        meta_dir: Path,
        attempt_id: str,
        unit_name: str,
        line: str,
        target_id: str,
        target_name: str,
        post_run: Dict[str, Any],
        tree_path: Optional[str],
        tree_writeback_reserved: bool = False,
        python_path: str,
        target_slug: str = "",
        prior_u_local_dirs: Optional[list[str]] = None,
        prior_sources: Optional[list[Dict[str, Any]]] = None,
        explicit_prior_mode: Optional[bool] = None,
        explicit_memory_mode: Optional[bool] = None,
        frozen_memory_manifest_path: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Single canonical CFG shared identically between `u_local_launch.json` and `post_run_hook.py`."""
        output_root = self.darvin_output_root if line == "darvin" else self.kaggle_output_root
        slug_tok = target_slug or (target_id.split(":", 1)[-1] if ":" in target_id else target_id)
        auto_u = bool(post_run.get("auto_u_local", False))
        eff_explicit_prior = (
            bool(explicit_prior_mode)
            if explicit_prior_mode is not None
            else bool(explicit_memory_mode)
        )
        meta_root = run_dir.parent / f"{run_dir.name}.meta"
        gen_lock_path = meta_root / ".u-local.gen.lock"
        candidate_dir = meta_dir / "u-local-candidate"
        launch_context_path = meta_dir / "u_local_launch.json"
        exit_fact_path = meta_dir / "u_local_exit.json"
        cfg: Dict[str, Any] = {
            "run_id": run_id,
            "run_dir": str(run_dir),
            "meta_dir": str(meta_dir),
            "attempt_id": attempt_id,
            "unit_name": unit_name,
            "lane": "live",
            "line": line,
            "task": "darvin" if line == "darvin" else ("traffic" if line == "research" else "kaggle"),
            "target_id": target_id,
            "target_slug": slug_tok,
            "target_name": target_name,
            "competition_tokens": self._competition_tokens(slug_tok),
            "output_root": str(output_root),
            "state_root": str(self.gen2_state_dir),
            "alerts_path": str(self.alerts_path) if self.alerts_path is not None else "",
            "trajectory_ops_dir": str(self.trajectory_ops_dir),
            "python_path": python_path,
            "tree_path": tree_path,
            "frozen_tree_path": tree_path,
            "frozen_memory_manifest_path": frozen_memory_manifest_path,
            "prior_u_local_dirs": list(prior_u_local_dirs or ()),
            "prior_sources": list(prior_sources) if prior_sources is not None else None,
            "explicit_prior_mode": eff_explicit_prior,
            "explicit_memory_mode": eff_explicit_prior,
            "tree_writeback_reserved": bool(tree_writeback_reserved),
            "auto_u_local": auto_u,
            "save_assets": bool(post_run.get("save_assets", True)) and auto_u,
            "tech_memory_mode": "agent",
            "update_tree_if_uncontested": bool(post_run.get("update_tree_if_uncontested", False)) and bool(tree_writeback_reserved) and auto_u,
            "notify_on_complete": bool(post_run.get("notify_on_complete", True)),
            "gen_lock_path": str(gen_lock_path),
            "candidate_dir": str(candidate_dir),
            "launch_context_path": str(launch_context_path),
            "exit_fact_path": str(exit_fact_path),
        }
        return cfg

    def _build_post_run_hook_script(
        self,
        *,
        launch_cfg_digest: Optional[str] = None,
        **kwargs: Any,
    ) -> str:
        """Generate a fault-tolerant systemd ExecStopPost hook running U-Local v2 (or legacy fallback)."""
        cfg = self._build_post_run_cfg(**kwargs)
        cfg["launch_cfg_digest"] = (
            launch_cfg_digest
            if launch_cfg_digest is not None
            else build_u_local_launch_context(cfg)["launch_cfg_digest"]
        )
        return render_post_run_hook_script(cfg)
