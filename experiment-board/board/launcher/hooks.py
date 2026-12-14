"""Systemd quoting and Scheme A post-run hook script generator (U-Local + completion alerts)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

from board.tree_handoff import (
    discover_latest_published_tree_next,
    populate_resume_original_tree_path,
    render_post_run_hook_script,
    resolve_effective_kaggle_tree_path,
    resolve_kaggle_tree_for_preflight,
    verify_published_tree_next_candidate,
)


def _systemd_quote(value: str) -> str:
    return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'


class LauncherHooksMixin:
    """Post-run hook generation (Scheme A U-Local staging/publish lock + completion event alerts)."""

    _systemd_quote = staticmethod(_systemd_quote)

    def _build_post_run_hook_script(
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
        explicit_memory_mode: bool = False,
        frozen_memory_manifest_path: Optional[str] = None,
    ) -> str:
        """Generate a fault-tolerant systemd ExecStopPost hook running Item #114 Scheme A `trajectory-ops u-local`."""
        output_root = self.darvin_output_root if line == "darvin" else self.kaggle_output_root
        slug_tok = target_slug or (target_id.split(":", 1)[-1] if ":" in target_id else target_id)
        auto_u = bool(post_run.get("auto_u_local", False))
        cfg = {
            "run_id": run_id,
            "run_dir": str(run_dir),
            "meta_dir": str(meta_dir),
            "attempt_id": attempt_id,
            "unit_name": unit_name,
            "line": line,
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
            "frozen_memory_manifest_path": frozen_memory_manifest_path,
            "prior_u_local_dirs": list(prior_u_local_dirs or ()),
            "explicit_memory_mode": bool(explicit_memory_mode),
            "tree_writeback_reserved": bool(tree_writeback_reserved),
            "auto_u_local": auto_u,
            "save_assets": bool(post_run.get("save_assets", True)) and auto_u,
            "tech_memory_mode": "agent",
            "update_tree_if_uncontested": bool(post_run.get("update_tree_if_uncontested", False)) and bool(tree_writeback_reserved) and auto_u,
            "notify_on_complete": bool(post_run.get("notify_on_complete", True)),
        }
        return render_post_run_hook_script(cfg)
