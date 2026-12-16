"""Focused unit tests for Item #476 24020 launcher DR provider integration (incl. M1, M2, M5)."""
from __future__ import annotations

import json
from pathlib import Path

from board.launcher import schema as S
from tests.test_launcher_and_memory import _make_launcher


def _populate_darvin_ppt322(tmp_path: Path, *, lock_doc: dict | None = None) -> None:
    drepo = tmp_path / "darvin_repo"
    (drepo / "boards").mkdir(parents=True, exist_ok=True)
    (drepo / "darvin_service_runner.py").write_text("# --profile pool_routing\n", encoding="utf-8")
    (drepo / "gen2_thin.lock.json").write_text(json.dumps(lock_doc or {"version": "0.1.7"}), encoding="utf-8")
    dpy = drepo / ".venv" / "bin" / "python"
    dpy.parent.mkdir(parents=True, exist_ok=True)
    dpy.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    dpy.chmod(0o755)
    (drepo / "boards" / "launcher_targets.yaml").write_text(
        "\n".join(
            [
                'schema_version: "darvin-launcher-targets/v1"',
                "targets:",
                '  - id: "darvin:ppt322"',
                '    slug: "ppt322"',
                '    name: "Darvin PPT Agent (#322)"',
                '    runner_kind: "darvin_ppt322_gen2"',
                '    workdir: "darvin_repo"',
                '    runner_script: "darvin_service_runner.py"',
                '    python_venv: "darvin_repo/.venv/bin/python"',
                '    lock_file: "gen2_thin.lock.json"',
                "    defaults:",
                '      image_profile: "office"',
                '      auth_mode: "gateway"',
                '      model: "phanrouter-PR-O-6.2-sol"',
            ]
        )
        + "\n",
        encoding="utf-8",
    )


def test_dr_provider_schema_includes_gpt_researcher_aliases_and_m2_help() -> None:
    opt_values = [o["value"] for o in S._DR_PROVIDER_OPTIONS]
    assert "gpt_researcher" in opt_values
    gptr_opt = next(o for o in S._DR_PROVIDER_OPTIONS if o["value"] == "gpt_researcher")
    assert "开源快深研" in gptr_opt["label"]

    schema_by_key = {p["key"]: p for p in S.build_param_schema()}
    assert "gpt_researcher" in schema_by_key["dr_allowed_providers"]["default"]
    assert "240s" in schema_by_key["dr_min_remaining"]["help"]
    assert S._coerce_param(schema_by_key["dr_default_provider"], "gptr") == "gpt_researcher"
    assert S._coerce_param(schema_by_key["dr_allowed_providers"], ["chatgpt", "gpt-researcher"]) == [
        "chatgpt_dr",
        "gpt_researcher",
    ]


def test_m1_capability_driven_dr_gating_and_m5_preflight_checks(tmp_path: Path) -> None:
    _populate_darvin_ppt322(tmp_path)
    lm = _make_launcher(tmp_path)
    cat = lm.get_catalog()
    k_target = next(t for t in cat["targets"] if t["id"] == "kaggle:enveda")
    d_target = next(t for t in cat["targets"] if t["id"] == "darvin:ppt322")

    assert "gpt_researcher" in k_target["defaults"]["dr_allowed_providers"]
    assert "gpt_researcher" in k_target["capabilities"]["supported_dr_providers"]
    assert "gpt_researcher" not in d_target["defaults"]["dr_allowed_providers"]
    assert "gpt_researcher" not in d_target["capabilities"]["supported_dr_providers"]

    # M5: GPTR-only Kaggle preflight must NOT emit web DR 18795 checks, and must run gptr_runtime check
    gptr_py = tmp_path / "gptr-venv" / "bin" / "python"
    gptr_py.parent.mkdir(parents=True, exist_ok=True)
    gptr_py.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    gptr_py.chmod(0o755)
    worker_py = tmp_path / "rsi-system-agent" / "integrations" / "ouroboros_core" / "_gptr_worker.py"
    worker_py.parent.mkdir(parents=True, exist_ok=True)
    worker_py.write_text("# worker\n", encoding="utf-8")
    (tmp_path / "secrets" / "rsi-lab-provider.env").write_text("TAVILY_API_KEY=tv_secret_do_not_leak\n", encoding="utf-8")
    gptr_key = tmp_path / "secrets" / "gptr-key"
    gptr_key.write_text("pk_secret_do_not_leak\n", encoding="utf-8")
    lm.gptr_python = gptr_py
    lm.gptr_api_key_file = gptr_key

    plan_only, err_only, st_only = lm.preflight(
        {
            "line": "kaggle",
            "target_id": "kaggle:enveda",
            "mode": "manual",
            "values": {
                "start_mode": "greenfield",
                "startpoint_id": k_target["capabilities"]["clean_startpoint_id"],
                "enable_dr": True,
                "dr_default_provider": "gpt_researcher",
                "dr_allowed_providers": ["gpt_researcher"],
            },
        }
    )
    assert st_only == 200 and err_only is None and plan_only is not None
    check_map = {c["id"]: c for c in plan_only["checks"]}
    assert "deep_research_health" not in check_map and "dr_cli_binary" not in check_map
    assert "gptr_runtime" in check_map and check_map["gptr_runtime"]["status"] == "pass"
    assert "tv_secret_do_not_leak" not in check_map["gptr_runtime"]["detail"]
    assert "pk_secret_do_not_leak" not in check_map["gptr_runtime"]["detail"]

    # Missing GPTR python triggers warn with error code
    lm.gptr_python = tmp_path / "nonexistent-python"
    plan_warn, err_w, st_w = lm.preflight(
        {
            "line": "kaggle",
            "target_id": "kaggle:enveda",
            "mode": "manual",
            "values": {
                "start_mode": "greenfield",
                "startpoint_id": k_target["capabilities"]["clean_startpoint_id"],
                "enable_dr": True,
                "dr_default_provider": "gpt_researcher",
                "dr_allowed_providers": ["chatgpt_dr", "gpt_researcher"],
            },
        }
    )
    assert st_w == 200 and err_w is None and plan_warn is not None
    cmap_w = {c["id"]: c for c in plan_warn["checks"]}
    assert "deep_research_health" in cmap_w and cmap_w["gptr_runtime"]["status"] == "warn"
    assert "missing_gptr_python" in cmap_w["gptr_runtime"]["detail"]

    # Darvin (locked v0.1.7 without declared gpt_researcher capability) rejects gpt_researcher and gemini_chat
    plan_d, err_d, st_d = lm.preflight(
        {
            "line": "darvin",
            "target_id": "darvin:ppt322",
            "mode": "manual",
            "values": {
                "enable_dr": True,
                "dr_default_provider": "gpt_researcher",
                "dr_allowed_providers": ["chatgpt_dr", "gpt_researcher"],
            },
        }
    )
    assert st_d == 400 and plan_d is None and err_d and "gpt_researcher" in err_d

    plan_g, err_g, st_g = lm.preflight(
        {
            "line": "darvin",
            "target_id": "darvin:ppt322",
            "mode": "manual",
            "values": {
                "enable_dr": True,
                "dr_default_provider": "chatgpt_dr",
                "dr_allowed_providers": ["chatgpt_dr", "gemini_chat"],
            },
        }
    )
    assert st_g == 400 and plan_g is None and err_g and "gemini_chat" in err_g

    # M1: Future Darvin lockfile declaring supported_dr_providers with gpt_researcher is allowed without hardcoding line
    _populate_darvin_ppt322(
        tmp_path,
        lock_doc={"version": "0.1.8", "capabilities": {"supported_dr_providers": ["chatgpt_dr", "gpt_researcher"], "supports_dr_follow_up": False}},
    )
    cat2 = lm.get_catalog()
    d_target2 = next(t for t in cat2["targets"] if t["id"] == "darvin:ppt322")
    assert "gpt_researcher" in d_target2["capabilities"]["supported_dr_providers"]
    plan_d2, err_d2, st_d2 = lm.preflight(
        {
            "line": "darvin",
            "target_id": "darvin:ppt322",
            "mode": "manual",
            "values": {
                "enable_dr": True,
                "dr_default_provider": "gpt_researcher",
                "dr_allowed_providers": ["chatgpt_dr", "gpt_researcher"],
            },
        }
    )
    assert st_d2 == 200 and err_d2 is None and plan_d2 is not None
