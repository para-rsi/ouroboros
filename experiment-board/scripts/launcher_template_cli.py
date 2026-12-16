#!/usr/bin/env python3
"""CLI for listing, inspecting, and rendering 24020 launcher templates."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional

BOARD_ROOT = Path(__file__).resolve().parent.parent
if str(BOARD_ROOT) not in sys.path:
    sys.path.insert(0, str(BOARD_ROOT))

from board.config import BoardConfig
from board.launcher import LauncherManager, _atomic_write_json


def _red(text: str, use_color: bool) -> str:
    return f"\033[1;31m{text}\033[0m" if use_color else text


def _main_warn(name: str, use_color: bool) -> str:
    return _red(f"[WARNING · 主号 zhitaoz] 模板 '{name}' 包含主号 zhitaoz 提交账号：必须获得老板明确授权，默认不携带 --allow-main-account-explicit-ack (submission.allow_main_account_explicit_ack=false)。", use_color)


def _build_manager(templates_path: Optional[Path] = None) -> LauncherManager:
    c = BoardConfig.from_env()
    return LauncherManager(
        jobs_path=c.launcher_jobs_path, plans_path=c.launcher_plans_path, views_path=c.launcher_views_path,
        templates_path=templates_path or c.launcher_templates_path, alerts_path=c.launcher_alerts_path,
        kaggle_pool_path=c.kaggle_pool_path, kaggle_repo_dir=c.kaggle_repo_dir, kaggle_tasks_dir=c.kaggle_tasks_dir,
        kaggle_output_root=c.kaggle_output_root,
        kaggle_memory_dir=c.competition_memory_dir or Path("/mnt/disk1/zengzhitao/rsi-lab/memory/competitions"),
        gen2_state_dir=c.gen2_state_dir or (Path.home() / ".local/state/gen2-host"),
        darvin_repo_dir=c.darvin_repo_dir or Path("/mnt/disk1/zengzhitao/darvin-rsi"),
        darvin_output_root=c.darvin_output_root, dr_health_url=c.dr_health_url,
    )


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Inspect and render 24020 launcher templates")
    g = p.add_mutually_exclusive_group(required=True)
    for flg, kw in (("--list", {"action": "store_true"}), ("--show", {"metavar": "NAME"}), ("--render-profile", {"metavar": "NAME"})):
        g.add_argument(flg, **kw)
    for flg, kw in (("--templates-path", {"type": Path, "default": None}), ("--out", {"type": Path, "default": None}), ("--json", {"action": "store_true", "dest": "as_json"}), ("--no-color", {"action": "store_true"})):
        p.add_argument(flg, **kw)
    args = p.parse_args(argv)
    color, mgr = (not args.no_color and os.environ.get("NO_COLOR") is None), _build_manager(args.templates_path)
    if args.list:
        tpls = mgr.get_templates().get("templates", [])
        if args.as_json:
            rows = [{**{k: t.get(k) for k in ("id", "name", "line", "target_id", "mode", "updated_at")}, "includes_main_account": bool(t.get("includes_main_account")), "requires_owner_auth": bool(t.get("includes_main_account")), "description": t.get("description") or ""} for t in tpls]
            print(json.dumps({"count": len(tpls), "templates": rows}, ensure_ascii=False, indent=2))
        else:
            print("(暂无已保存的命名发车模板)" if not tpls else "\n".join(f"- {t.get('name')} ({t.get('line')} / {t.get('target_id')} / mode={t.get('mode')}){' — ' + str(t['description']) if t.get('description') else ''}{_red(' [主号 zhitaoz · 需老板显式授权]', color) if t.get('includes_main_account') else ''}" for t in tpls))
        return 0
    if args.show:
        if (found := next((t for t in mgr.get_templates().get("templates", []) if args.show in (t.get("name"), t.get("id"))), None)) is None:
            sys.stderr.write(f"error: template not found: {args.show}\n")
            return 1
        if found.get("includes_main_account"):
            sys.stderr.write(_main_warn(str(found.get("name")), color) + "\n")
        print(json.dumps(found, ensure_ascii=False, indent=2))
        return 0
    rendered, err = mgr.render_template_profile(args.render_profile)
    if err or rendered is None:
        sys.stderr.write(f"error: failed to render template '{args.render_profile}': {err}\n")
        return 1
    mode = str(rendered.get("preflight_mode") or "host_profile")
    doc: Dict[str, Any] = {"schema_version": "wrapper-contract/v1", "preflight_mode": "wrapper_contract", "line": rendered["template"].get("line"), "target_id": rendered["template"].get("target_id"), **{k: rendered.get(k) for k in ("runner_kind", "purity_tag", "command_preview", "mounted_readonly_files", "resolved_policy")}} if mode == "wrapper_contract" else rendered["profile"]
    if mode != "wrapper_contract" and isinstance(doc.get("submission"), dict):
        doc["submission"]["allow_main_account_explicit_ack"] = False
        if str(doc.get("line") or "") == "darvin":
            doc["submission"]["enabled"], doc["submission"]["accounts"] = False, []
    if rendered.get("includes_main_account"):
        sys.stderr.write(_main_warn(str(rendered["template"].get("name")), color) + "\n")
    if args.out is not None:
        _atomic_write_json(args.out, doc, mode=0o600)
        sys.stderr.write(f"wrote {mode} (0600) to {args.out}\n")
    print(json.dumps(doc, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
