#!/usr/bin/env python3
"""Lightweight CLI for listing, inspecting, and rendering 24020 launcher templates (Bot-reusable).

Safety invariants:
- Zero secret values emitted.
- Templates including main Kaggle account `zhitaoz` are explicitly flagged in RED as requiring
  explicit owner authorization, and rendered profiles NEVER auto-enable
  `allow_main_account_explicit_ack` (`false` by default).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

BOARD_ROOT = Path(__file__).resolve().parent.parent
if str(BOARD_ROOT) not in sys.path:
    sys.path.insert(0, str(BOARD_ROOT))

from board.config import BoardConfig
from board.launcher import LauncherManager, _atomic_write_json

RED_START = "\033[1;31m"
YELLOW_START = "\033[1;33m"
RESET = "\033[0m"


def _red_warn(text: str, *, use_color: bool) -> str:
    return f"{RED_START}{text}{RESET}" if use_color else text


def _build_manager(templates_path: Optional[Path] = None) -> LauncherManager:
    cfg = BoardConfig.from_env()
    return LauncherManager(
        jobs_path=cfg.launcher_jobs_path,
        plans_path=cfg.launcher_plans_path,
        views_path=cfg.launcher_views_path,
        templates_path=templates_path or cfg.launcher_templates_path,
        alerts_path=cfg.launcher_alerts_path,
        kaggle_pool_path=cfg.kaggle_pool_path,
        kaggle_repo_dir=cfg.kaggle_repo_dir,
        kaggle_tasks_dir=cfg.kaggle_tasks_dir,
        kaggle_output_root=cfg.kaggle_output_root,
        kaggle_memory_dir=cfg.competition_memory_dir or Path("/mnt/disk1/zengzhitao/rsi-lab/memory/competitions"),
        gen2_state_dir=cfg.gen2_state_dir or (Path.home() / ".local/state/gen2-host"),
        darvin_repo_dir=cfg.darvin_repo_dir or Path("/mnt/disk1/zengzhitao/darvin-rsi"),
        darvin_output_root=cfg.darvin_output_root,
        dr_health_url=cfg.dr_health_url,
    )


def _format_main_account_notice(name: str, *, use_color: bool) -> str:
    msg = (
        f"[WARNING · 主号 zhitaoz] 模板 '{name}' 包含主号 zhitaoz 提交账号："
        "必须获得老板明确授权，默认不携带 --allow-main-account-explicit-ack "
        "(submission.allow_main_account_explicit_ack=false)。"
    )
    return _red_warn(msg, use_color=use_color)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Inspect and render 24020 launcher named templates")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--list", action="store_true", help="List all saved named templates")
    group.add_argument("--show", metavar="NAME", help="Show a saved template by name or id")
    group.add_argument("--render-profile", metavar="NAME", help="Render a template to gen2-profile/v1 JSON")
    parser.add_argument("--templates-path", type=Path, default=None, help="Override launcher_templates.json path")
    parser.add_argument("--out", type=Path, default=None, help="Optional output file path (0600) for --render-profile")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output")
    parser.add_argument("--no-color", action="store_true", help="Disable ANSI color codes")
    args = parser.parse_args(argv)

    use_color = not args.no_color and os.environ.get("NO_COLOR") is None
    mgr = _build_manager(args.templates_path)

    if args.list:
        templates = mgr.get_templates().get("templates", [])
        if args.as_json:
            print(
                json.dumps(
                    {
                        "count": len(templates),
                        "templates": [
                            {
                                "id": t.get("id"),
                                "name": t.get("name"),
                                "line": t.get("line"),
                                "target_id": t.get("target_id"),
                                "mode": t.get("mode"),
                                "includes_main_account": bool(t.get("includes_main_account")),
                                "requires_owner_auth": bool(t.get("includes_main_account")),
                                "description": t.get("description") or "",
                                "updated_at": t.get("updated_at"),
                            }
                            for t in templates
                        ],
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
            return 0
        if not templates:
            print("(暂无已保存的命名发车模板)")
            return 0
        for t in templates:
            tag = (
                _red_warn(" [主号 zhitaoz · 需老板显式授权 · 不自带 --allow-main-account-explicit-ack]", use_color=use_color)
                if t.get("includes_main_account")
                else ""
            )
            desc = f" — {t.get('description')}" if t.get("description") else ""
            print(f"- {t.get('name')} ({t.get('line')} / {t.get('target_id')} / mode={t.get('mode')}){desc}{tag}")
        return 0

    if args.show:
        templates = mgr.get_templates().get("templates", [])
        found = next((t for t in templates if t.get("name") == args.show or t.get("id") == args.show), None)
        if found is None:
            sys.stderr.write(f"error: template not found: {args.show}\n")
            return 1
        if found.get("includes_main_account"):
            sys.stderr.write(_format_main_account_notice(str(found.get("name")), use_color=use_color) + "\n")
        print(json.dumps(found, ensure_ascii=False, indent=2))
        return 0

    if args.render_profile:
        rendered, err = mgr.render_template_profile(args.render_profile)
        if err or rendered is None:
            sys.stderr.write(f"error: failed to render template '{args.render_profile}': {err}\n")
            return 1
        contract_mode = str(rendered.get("preflight_mode") or "host_profile")
        if contract_mode == "wrapper_contract":
            output_doc: Dict[str, Any] = {
                "schema_version": "wrapper-contract/v1",
                "preflight_mode": "wrapper_contract",
                "line": rendered["template"].get("line"),
                "target_id": rendered["template"].get("target_id"),
                "runner_kind": rendered.get("runner_kind"),
                "purity_tag": rendered.get("purity_tag"),
                "command_preview": rendered.get("command_preview"),
                "mounted_readonly_files": rendered.get("mounted_readonly_files"),
                "resolved_policy": rendered.get("resolved_policy"),
            }
        else:
            output_doc = rendered["profile"]
            # Hard guard: CLI NEVER sets allow_main_account_explicit_ack=True automatically,
            # and Darvin templates always keep submission disabled.
            if isinstance(output_doc.get("submission"), dict):
                output_doc["submission"]["allow_main_account_explicit_ack"] = False
                if str(output_doc.get("line") or "") == "darvin":
                    output_doc["submission"]["enabled"] = False
                    output_doc["submission"]["accounts"] = []
        if rendered.get("includes_main_account"):
            sys.stderr.write(
                _format_main_account_notice(str(rendered["template"].get("name")), use_color=use_color) + "\n"
            )
        if args.out is not None:
            _atomic_write_json(args.out, output_doc, mode=0o600)
            sys.stderr.write(f"wrote {contract_mode} (0600) to {args.out}\n")
        print(json.dumps(output_doc, ensure_ascii=False, indent=2))
        return 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
