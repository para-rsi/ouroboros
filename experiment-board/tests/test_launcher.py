"""Comprehensive unit & HTTP integration tests for the hardened Kaggle + Darvin Gen 2 Launcher & Console."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pytest

from board.cache import BoardStateStore
from board.config import BoardConfig, load_operator_token
from board.gen2 import parse_gen2_run
from board.launcher import LauncherManager, _probe_python_binary
from board.lines import load_rsi_research_line
from board.server import ExperimentBoardHTTPServer


def _make_fake_venv_python(path: Path, probe_line: str = "3.12.13|1|1") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"#!/bin/sh\necho '{probe_line}'\n", encoding="utf-8")
    path.chmod(0o755)
    return path


def _build_fixture_env(
    tmp_path: Path,
    *,
    main_account_in_platform: bool = False,
    online_tools: Sequence[str] = (),
    clock_box: Optional[List[float]] = None,
) -> Dict[str, Any]:
    now_ref = clock_box if clock_box is not None else [1796660000.0]

    disk4 = tmp_path / "disk4"
    kaggle_out = disk4 / "rsi-competition-20261126"
    darvin_out = disk4 / "darvin-rsi"
    kaggle_out.mkdir(parents=True)
    darvin_out.mkdir(parents=True)

    # Fake Kaggle repo + scripts/gen2_run.py + .venv/bin/python
    kaggle_repo = tmp_path / "rsi-system-agent"
    (kaggle_repo / "scripts").mkdir(parents=True)
    (kaggle_repo / "scripts/gen2_run.py").write_text("# fake gen2_run\n", encoding="utf-8")
    kaggle_py = _make_fake_venv_python(kaggle_repo / ".venv/bin/python")

    # Fake web-research CLI binary
    web_research_bin = tmp_path / "bin/web-research"
    web_research_bin.parent.mkdir(parents=True, exist_ok=True)
    web_research_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    web_research_bin.chmod(0o755)

    # Fake Kaggle tasks dir (includes contract DEV_BRIEF.md which MUST NEVER be discovered!)
    tasks_dir = tmp_path / "gen2-tasks"
    tdir = tasks_dir / "ntl-r6e"
    tdir.mkdir(parents=True)
    selected_acct = "zhitaoz" if main_account_in_platform else "lilac1996"
    allowed_accts = ["zhitaoz"] if main_account_in_platform else ["lilac1996"]
    (tdir / "kaggle_contract.json").write_text(
        json.dumps(
            {
                "competition": "name-that-llm",
                "type": "type_c",
                "metric": "official_balanced_accuracy",
                "model": "gpt-6.2-astra",
                "auth_mode": "subscription",
                "pi_api": "openai-responses",
                "online_tools": list(online_tools),
                "seal_buffer_sec": 1800,
                "submission_deadline": "2027-01-14T23:59:00Z",
                "t0_dev_score": 0.9123,
                "account_policy": {
                    "accounts": {"zhitaoz": "main", "lilac1996": "test"},
                    "selected_account": selected_acct,
                },
                "gpu": {"min_free_gib": 24, "gpu_count": 1},
                "model_budget": {
                    "subagent_model": "phanrouter-PR-O-6.2-sol",
                    "subagent_max_cost_usd": "500",
                },
            }
        ),
        encoding="utf-8",
    )
    (tdir / "platform_config.json").write_text(
        json.dumps({"allowed_accounts": allowed_accts, "role": "test"}),
        encoding="utf-8",
    )
    (tdir / "rules.md").write_text("# Rules\n", encoding="utf-8")
    (tdir / "DEV_BRIEF.md").write_text("# Contract Brief MUST BE IGNORED\n", encoding="utf-8")

    # U-Local readonly DEV_BRIEF_NEXT.md under kaggle_output_root
    u_dir = kaggle_out / "gen2-outer-u-r15b"
    u_dir.mkdir(parents=True)
    (u_dir / "DEV_BRIEF_NEXT.md").write_text("# U-Local Next for name-that-llm\n", encoding="utf-8")

    # Kaggle TREE.md
    mem_dir = tmp_path / "memory/competitions"
    (mem_dir / "name-that-llm").mkdir(parents=True)
    (mem_dir / "name-that-llm/TREE.md").write_text("# TREE\n", encoding="utf-8")

    # Image receipts: full + office
    img_dir = disk4 / "runtimes/gen2-images"
    img_dir.mkdir(parents=True)
    (img_dir / "gen2-dev-full-bc0669ad05ca.json").write_text(
        json.dumps({"tag": "gen2-dev:full", "image_id": "sha256:full0001"}), encoding="utf-8"
    )
    office_dir = img_dir / "gen2-dev-office"
    office_dir.mkdir(parents=True)
    (office_dir / "BUILD_RECEIPT.json").write_text(
        json.dumps({"image": {"tag": "gen2-dev:office", "image_id": "sha256:office0002"}}),
        encoding="utf-8",
    )

    # Fake Darvin repo + lock + dev/truth
    darvin_repo = tmp_path / "darvin-rsi"
    darvin_repo.mkdir(parents=True)
    (darvin_repo / "darvin_service_runner.py").write_text("# fake darvin runner\n", encoding="utf-8")
    (darvin_repo / "gen2_thin.lock.json").write_text(json.dumps({"version": "0.1.0"}), encoding="utf-8")
    (darvin_repo / "memory/competitions/ppt322").mkdir(parents=True)
    (darvin_repo / "memory/competitions/ppt322/TREE.md").write_text("# Darvin Tree\n", encoding="utf-8")
    (darvin_repo / "memory/INDEX.md").write_text("# Index\n", encoding="utf-8")
    darvin_py = _make_fake_venv_python(darvin_repo / ".venv/bin/python")

    ppt_repo = tmp_path / "darvin-rsi-ppt322-office-k3ds-gen2-20261207"
    (ppt_repo / "memory").mkdir(parents=True)
    (ppt_repo / "memory/INDEX.md").write_text("# PPT Tree\n", encoding="utf-8")
    (ppt_repo / "darvin_service_runner.py").write_text("# fake PPT runner\n", encoding="utf-8")
    (ppt_repo / "gen2_thin.lock.json").write_text(json.dumps({"version": "0.1.4"}), encoding="utf-8")
    _make_fake_venv_python(ppt_repo / ".venv/bin/python")

    # Fake Darvin Word DR sibling runner
    word_dr_repo = tmp_path / "darvin-rsi-word-dr-gen2-20261207"
    word_dr_repo.mkdir(parents=True)
    (word_dr_repo / "darvin_service_runner.py").write_text("# fake word dr\n", encoding="utf-8")
    (word_dr_repo / "gen2_thin.lock.json").write_text(json.dumps({"version": "0.1.1"}), encoding="utf-8")
    _make_fake_venv_python(word_dr_repo / ".venv/bin/python")

    # Declarative specialized Darvin targets manifest (Item #140)
    (darvin_repo / "boards").mkdir(parents=True, exist_ok=True)
    (darvin_repo / "boards" / "launcher_targets.yaml").write_text(
        (
            'schema_version: "darvin-launcher-targets/v1"\n'
            "targets:\n"
            '  - id: "darvin:ppt322"\n'
            '    slug: "ppt322"\n'
            '    name: "Darvin PPT Agent (#322 · Office Gen 2)"\n'
            "    subnet_id: 322\n"
            '    metric: "case_mean_score"\n'
            '    runner_kind: "darvin_ppt322_gen2"\n'
            '    workdir: "darvin-rsi-ppt322-office-k3ds-gen2-20261207"\n'
            '    runner_script: "darvin_service_runner.py"\n'
            '    pack: "ppt322"\n'
            '    python_venv: "darvin-rsi-ppt322-office-k3ds-gen2-20261207/.venv/bin/python"\n'
            '    lock_file: "gen2_thin.lock.json"\n'
            '    tree_path: "memory/INDEX.md"\n'
            '    sealed_baselines_dir: "sealed_baselines"\n'
            '    baseline_manifest_file: "H4_BASELINE_MANIFEST.json"\n'
            '    gpu_policy: "optional"\n'
            "    max_gpus: 1\n"
            "    min_free_gib_floor: 4\n"
            "    tree_locked: true\n"
            "    vision_can_disable: false\n"
            "    supports_greenfield: false\n"
            "    supports_resume: true\n"
            '    resume_mode_label: "基于此轮新建延续目录 (New Continuation)"\n'
            '    gateway_profile_key: "darvin"\n'
            "    defaults:\n"
            '      start_mode: "warm"\n'
            '      dev_brief_id: "none"\n'
            '      run_label: ""\n'
            "      tree_enabled: true\n"
            "      isolate_cache: false\n"
            '      image_profile: "office"\n'
            "      seconds: 21600\n"
            "      seal_buffer: 1800\n"
            '      early_finish: "deny"\n'
            "      max_cost_usd: 65.0\n"
            "      subagent_max_cost_usd: 25.0\n"
            "      max_requests: 4000\n"
            "      score_timeout: 4800\n"
            "      delivery_timeout: 180\n"
            '      worker: "gpu16"\n'
            "      gpu_enabled: false\n"
            '      gpu_indices: ""\n'
            "      min_free_gib: 16\n"
            "      cpus: 4\n"
            "      memory_gib: 16\n"
            "      shm_gib: 4\n"
            "      pids: 512\n"
            '      auth_mode: "gateway"\n'
            '      model: "phanrouter-PR-O-6.2-sol"\n'
            '      thinking: "medium"\n'
            "      subagent_enabled: true\n"
            '      subagent_model: "phanrouter-deepseek-v4.1-flash-1017"\n'
            '      subagent_thinking: "medium"\n'
            '      vision: "on"\n'
            "      post_run_notify: true\n"
            '  - id: "darvin:word_delivery"\n'
            '    slug: "word_delivery"\n'
            '    name: "Darvin Word Delivery (Docx · Host DR)"\n'
            "    subnet_id: null\n"
            '    metric: "case_mean_score"\n'
            '    runner_kind: "darvin_word_delivery_gen2"\n'
            '    workdir: "darvin-rsi-word-dr-gen2-20261207"\n'
            '    runner_script: "darvin_service_runner.py"\n'
            '    pack: "word_docx"\n'
            '    fallback_workdir: "darvin-rsi-word-delivery-gen2-20261207"\n'
            '    fallback_runner_script: "darvin_service_runner.py"\n'
            '    python_venv: "darvin-rsi-word-dr-gen2-20261207/.venv/bin/python"\n'
            "    fallback_python_venvs:\n"
            '      - "darvin-rsi-word-delivery-gen2-20261207/.venv/bin/python"\n'
            '    lock_file: "gen2_thin.lock.json"\n'
            '    default_t0_dir: "darvin-rsi-word-delivery-gen2-20261207/competitions/word_docx_dev"\n'
            '    gpu_policy: "disabled"\n'
            "    max_gpus: 0\n"
            "    min_free_gib_floor: 0\n"
            '    fixed_worker: "gpu16"\n'
            '    auth_mode_locked: "gateway"\n'
            "    tree_locked: false\n"
            "    vision_can_disable: false\n"
            "    supports_dr_when_primary_workdir: true\n"
            "    supports_greenfield: false\n"
            "    supports_resume: false\n"
            '    gateway_profile_key: "word"\n'
            "    defaults:\n"
            '      start_mode: "warm"\n'
            '      dev_brief_id: "none"\n'
            "      isolate_cache: false\n"
            '      run_label: ""\n'
            '      image_profile: "office"\n'
            "      seconds: 21600\n"
            "      seal_buffer: 1800\n"
            '      early_finish: "deny"\n'
            "      max_cost_usd: 66.5\n"
            "      subagent_max_cost_usd: 22.0\n"
            "      max_requests: 3200\n"
            "      score_timeout: 3600\n"
            "      delivery_timeout: 180\n"
            "      cpus: 4\n"
            "      memory_gib: 16\n"
            "      shm_gib: 4\n"
            "      pids: 512\n"
            '      model: "phanrouter-PR-O-6.2-sol"\n'
            '      thinking: "medium"\n'
            "      subagent_enabled: true\n"
            '      subagent_model: "phanrouter-deepseek-v4.1-flash-1017"\n'
            '      subagent_thinking: "medium"\n'
            '      vision: "on"\n'
            "      post_run_notify: true\n"
        ),
        encoding="utf-8",
    )

    # The third declared target shares the Word launch contract under its own pack.
    import yaml
    manifest = darvin_repo / "boards/launcher_targets.yaml"
    registry_doc = yaml.safe_load(manifest.read_text(encoding="utf-8"))
    registry_doc["targets"].append({
        **registry_doc["targets"][1],
        "id": "darvin:word_329", "slug": "word329", "subnet_id": 329, "pack": "word_329",
    })
    manifest.write_text(yaml.safe_dump(registry_doc, sort_keys=False), encoding="utf-8")

    # Fake Secrets (must NEVER leak content!)
    secrets_dir = tmp_path / "rsi-secrets"
    secrets_dir.mkdir(parents=True)
    phanthy_key_file = secrets_dir / "phanthy-local-api-key"
    phanthy_key_file.write_text("dummy-fixture-phanthy-key\n", encoding="utf-8")
    phanthy_key_file.chmod(0o600)
    (secrets_dir / "pi-chatgpt-subscription.json").write_text('{"token":"SUPER_SECRET_SUB_TOKEN"}', encoding="utf-8")
    (secrets_dir / "rsi-lab-kaggle-provider.env").write_text(
        "RSI_MODEL_BASE_URL=https://example.invalid\nKAGGLE_PHANROUTER_API_KEY=SK_ULTRA_SECRET_KEY_9999\n",
        encoding="utf-8",
    )
    (secrets_dir / "rsi-lab-provider.env").write_text(
        "RSI_MODEL_BASE_URL=https://example.invalid\nRSI_MODEL_API_KEY=SK_DARVIN_SECRET_8888\nTAVILY_API_KEY=TVLY_FIXTURE_SECRET_7777\n",
        encoding="utf-8",
    )

    # Gen2 host state:
    # 1) External active run (writer_exited_at=None -> running, NOT resumable, NOT stoppable from board!)
    state_dir = tmp_path / "gen2-host"
    active_run_dir = kaggle_out / "gen2-ntl-r6e-gpu03-20261207-1656"
    (active_run_dir / "inbox").mkdir(parents=True)
    active_priv = state_dir / "gen2-ntl-r6e-gpu03-20261207-1656"
    active_priv.mkdir(parents=True)
    (active_priv / "RUN.json").write_text(
        json.dumps(
            {
                "run_id": "gen2-ntl-r6e-gpu03-20261207-1656",
                "run_path": str(active_run_dir),
                "host": "gpu03",
                "phase": "research",
                "session_id": "sess-active",
                "writer_exited_at": None,
            }
        ),
        encoding="utf-8",
    )
    (active_priv / "JUDGE.json").write_text(
        json.dumps({"task": "kaggle", "kaggle": {"competition": "name-that-llm"}}),
        encoding="utf-8",
    )
    (active_priv / "LAUNCH_POLICY.json").write_text(
        json.dumps({"mode": "live", "worker": "gpu03", "auth_mode": "subscription", "image_profile": "full"}),
        encoding="utf-8",
    )

    # 2) Eligible exited non-sealed resumable run
    resumable_run_dir = kaggle_out / "gen2-ntl-r6d-gpu03-20261207-1544"
    resumable_run_dir.mkdir(parents=True)
    resumable_priv = state_dir / "gen2-ntl-r6d-gpu03-20261207-1544"
    resumable_priv.mkdir(parents=True)
    (resumable_priv / "RUN.json").write_text(
        json.dumps(
            {
                "run_id": "gen2-ntl-r6d-gpu03-20261207-1544",
                "run_path": str(resumable_run_dir),
                "host": "gpu03",
                "phase": "research",
                "session_id": "sess-resumable",
                "writer_exited_at": 1796659000.0,
                "box_stopped": True,
            }
        ),
        encoding="utf-8",
    )
    (resumable_priv / "JUDGE.json").write_text(
        json.dumps({"task": "kaggle", "kaggle": {"competition": "name-that-llm"}}),
        encoding="utf-8",
    )
    (resumable_priv / "LAUNCH_POLICY.json").write_text(
        json.dumps(
            {
                "mode": "live",
                "worker": "gpu03",
                "auth_mode": "subscription",
                "image_profile": "full",
                "gpu": True,
                "gpus": 1,
                "gpu_index": 6,
            }
        ),
        encoding="utf-8",
    )

    # 3) Sealed run (must NEVER appear in resumable_runs)
    sealed_run_dir = kaggle_out / "gen2-ntl-sealed-old"
    sealed_run_dir.mkdir(parents=True)
    sealed_priv = state_dir / "gen2-ntl-sealed-old"
    sealed_priv.mkdir(parents=True)
    (sealed_priv / "RUN.json").write_text(
        json.dumps(
            {
                "run_id": "gen2-ntl-sealed-old",
                "run_path": str(sealed_run_dir),
                "host": "gpu03",
                "phase": "sealed",
                "writer_exited_at": 1796650000.0,
            }
        ),
        encoding="utf-8",
    )
    (sealed_priv / "JUDGE.json").write_text(
        json.dumps({"task": "kaggle", "kaggle": {"competition": "name-that-llm"}}),
        encoding="utf-8",
    )
    (sealed_priv / "LAUNCH_POLICY.json").write_text(json.dumps({"mode": "live"}), encoding="utf-8")

    # Recorded subprocess calls & captured note file contents
    calls: List[List[str]] = []
    captured_note_files: List[Dict[str, Any]] = []
    unit_states: Dict[str, Dict[str, str]] = {}

    def fake_runner(
        cmd: Sequence[str],
        *,
        cwd: Optional[str] = None,
        env: Optional[Dict[str, str]] = None,
        timeout: float = 15.0,
    ):
        cmd_list = [str(x) for x in cmd]
        calls.append(cmd_list)
        if "--check-resume-ruler" in cmd_list:
            return subprocess.CompletedProcess(cmd_list, 0, stdout='{"ok":true,"use_frozen_snapshot":true}', stderr="")
        if "--preflight-only" in cmd_list and "--profile" in cmd_list:
            pidx = cmd_list.index("--profile")
            pdoc = json.loads(Path(cmd_list[pidx + 1]).read_text(encoding="utf-8"))
            sp = pdoc.get("startpoint") or {}
            sub = pdoc.get("submission") or {}
            nr = pdoc.get("network_research") or {}
            l2 = nr.get("l2_egress") or {}
            errors: List[str] = []
            warnings: List[str] = []
            if sub.get("enabled") and "zhitaoz" in (sub.get("accounts") or []) and not sub.get("allow_main_account_explicit_ack"):
                errors.append("main_account_requires_explicit_ack: zhitaoz requires allow_main_account_explicit_ack=true")
            if l2.get("enabled") and not l2.get("allow_public") and not (l2.get("allowed_domains") or []):
                errors.append("l2_egress.enabled=true requires non-empty allowed_domains")
            mode = sp.get("mode", "warm")
            has_tree = bool(sp.get("tree_enabled") or sp.get("tree_path"))
            has_brief = bool(sp.get("dev_brief_next_path"))
            has_hist_sp = bool(sp.get("startpoint_id") and sp.get("startpoint_kind") != "clean_skeleton")
            isolated = bool(sp.get("isolate_cache"))
            if mode == "resume":
                ptag = "resume"
            elif mode == "greenfield":
                if not has_tree and not has_brief and not has_hist_sp and isolated:
                    ptag = "greenfield_pure"
                else:
                    ptag = "custom_hybrid"
                    warnings.append("greenfield downgraded to custom_hybrid")
            else:
                ptag = "warm_stripped_clean" if (not has_tree and not has_brief and not has_hist_sp and isolated) else "warm_carryover"
            mounted = [
                {"container_path": "/inputs/gen2/OPENING.md", "host_path": "<generated>", "kind": "opening"},
                {"container_path": "/inputs/gen2/inbox", "host_path": "<run>/inbox", "kind": "inbox"},
            ]
            if has_tree and sp.get("tree_path"):
                mounted.append({"container_path": "/inputs/gen2/TREE.md", "host_path": str(sp["tree_path"]), "kind": "tree"})
            if has_brief and sp.get("dev_brief_next_path"):
                mounted.append({"container_path": "/inputs/gen2/DEV_BRIEF.md", "host_path": str(sp["dev_brief_next_path"]), "kind": "dev_brief_next"})
            if pdoc.get("target", {}).get("competition_or_board") == "word_delivery":
                mounted.append({"container_path": "/inputs/dev", "host_path": str(pdoc.get("target", {}).get("dev_dir") or "/dev"), "kind": "dev"})
                if not any(m["container_path"] == "/inputs/gen2/DEV_BRIEF.md" for m in mounted):
                    mounted.append({"container_path": "/inputs/gen2/DEV_BRIEF.md", "host_path": "<generated>", "kind": "dev_brief"})
                if (nr.get("l3_dr") or {}).get("enabled"):
                    mounted.append({"container_path": "/inputs/gen2/dr", "host_path": "<run>/dr", "kind": "dr"})
            opening_md = (
                f"# OPENING ({pdoc.get('line')})\n"
                f"target={pdoc.get('target', {}).get('competition_or_board')}\n"
                f"purity_tag={ptag}\n"
                f"tree={'mounted' if has_tree else 'none'} writeback={sp.get('tree_writeback_enabled')}\n"
                f"l1={nr.get('l1_search', {}).get('enabled')} l2={l2.get('enabled')} l3={nr.get('l3_dr', {}).get('enabled')}\n"
            )
            out = {
                "ok": len(errors) == 0,
                "errors": errors,
                "warnings": warnings,
                "schema_version": "gen2-profile/v1",
                "line": pdoc.get("line"),
                "purity_tag": ptag,
                "resolved_policy": {
                    "schema_version": "gen2-profile/v1",
                    "purity_tag": ptag,
                    "startpoint": sp,
                    "submission": sub,
                    "network_research": nr,
                    "post_run": pdoc.get("post_run"),
                },
                "mounted_readonly_files": mounted,
                "opening_md_preview": opening_md,
            }
            return subprocess.CompletedProcess(cmd_list, 0 if out["ok"] else 1, stdout=json.dumps(out), stderr="")
        if len(cmd_list) >= 3 and cmd_list[1] == "-c" and "file_digest" in cmd_list[2]:
            return subprocess.CompletedProcess(cmd_list, 0, stdout="3.12.13|1|1\n", stderr="")
        if cmd_list[:3] == ["systemctl", "--user", "is-system-running"]:
            return subprocess.CompletedProcess(cmd_list, 0, stdout="running\n", stderr="")
        if cmd_list[:3] == ["systemctl", "--user", "show"]:
            # Support batch `systemctl --user show u1 u2 ... -p ...`
            units = []
            for tok in cmd_list[3:]:
                if tok == "-p":
                    break
                units.append(tok)
            blocks = []
            for u in units:
                st = unit_states.get(
                    u,
                    {
                        "ActiveState": "active",
                        "SubState": "running",
                        "MainPID": "43210",
                        "KillSignal": "15",
                        "Result": "success",
                        "ExecMainStatus": "0",
                        "ExecMainCode": "",
                    },
                )
                blocks.append(
                    "\n".join(
                        [
                            f"Id={u}",
                            f"ActiveState={st['ActiveState']}",
                            f"SubState={st['SubState']}",
                            f"MainPID={st['MainPID']}",
                            f"KillSignal={st['KillSignal']}",
                            f"Result={st['Result']}",
                            f"ExecMainStatus={st['ExecMainStatus']}",
                            f"ExecMainCode={st['ExecMainCode']}",
                        ]
                    )
                )
            return subprocess.CompletedProcess(cmd_list, 0, stdout="\n\n".join(blocks) + "\n", stderr="")
        if cmd_list[:2] == ["systemd-run", "--user"]:
            unit_arg = next((x for x in cmd_list if x.startswith("--unit=")), "")
            uname = unit_arg.split("=", 1)[1] if "=" in unit_arg else "test.service"
            ks_arg = next((x for x in cmd_list if x.startswith("--property=KillSignal=")), "")
            ks = ks_arg.split("=", 2)[-1] if ks_arg else "SIGTERM"
            unit_states[uname] = {
                "ActiveState": "active",
                "SubState": "running",
                "MainPID": "54321",
                "KillSignal": "15" if ks == "SIGTERM" else "2",
                "Result": "success",
                "ExecMainStatus": "0",
                "ExecMainCode": "",
            }
            return subprocess.CompletedProcess(cmd_list, 0, stdout=f"Running as unit: {uname}\n", stderr="")
        if "--note" in cmd_list:
            nf_idx = cmd_list.index("--note-file") if "--note-file" in cmd_list else -1
            if nf_idx != -1 and nf_idx + 1 < len(cmd_list):
                nf = Path(cmd_list[nf_idx + 1])
                captured_note_files.append(
                    {
                        "path": str(nf),
                        "mode": oct(nf.stat().st_mode & 0o777),
                        "content": nf.read_text(encoding="utf-8"),
                    }
                )
            return subprocess.CompletedProcess(
                cmd_list,
                0,
                stdout=json.dumps(
                    {
                        "ok": True,
                        "note_id": "note-0001",
                        "seq": 1,
                        "ts": 1796660010.0,
                        "secret_leak_should_not_pass": "DO_NOT_ECHO_RAW",
                    }
                ),
                stderr="",
            )
        if cmd_list[:3] == ["systemctl", "--user", "stop"]:
            uname = cmd_list[-1]
            if uname in unit_states:
                unit_states[uname]["ActiveState"] = "inactive"
                unit_states[uname]["SubState"] = "dead"
            return subprocess.CompletedProcess(cmd_list, 0, stdout="", stderr="")
        return subprocess.CompletedProcess(cmd_list, 0, stdout="", stderr="")

    jobs_path = tmp_path / "cache/launcher_jobs.json"
    plans_path = tmp_path / "cache/launcher_plans.json"
    views_path = tmp_path / "cache/launcher_views.json"
    templates_path = tmp_path / "cache/launcher_templates.json"
    alerts_path = tmp_path / "cache/launcher_alerts.jsonl"
    pool_path = tmp_path / "kaggle-pool/pool.json"
    pool_path.parent.mkdir(parents=True, exist_ok=True)
    pool_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "default_reserve_final": 0,
                "accounts": [
                    {"name": "wangaodi", "owner": "aodiwang", "token_file": str(tmp_path / "w.tok"), "priority": 1, "enabled": True},
                    {"name": "maqiancheng", "owner": "maqiancheng93", "token_file": str(tmp_path / "m.tok"), "priority": 2, "enabled": True},
                    {"name": "yutong", "owner": "lilac1996", "token_file": str(tmp_path / "y.tok"), "priority": 3, "enabled": True},
                ],
            }
        ),
        encoding="utf-8",
    )
    mgr = LauncherManager(
        jobs_path=jobs_path,
        plans_path=plans_path,
        views_path=views_path,
        templates_path=templates_path,
        alerts_path=alerts_path,
        kaggle_pool_path=pool_path,
        kaggle_repo_dir=kaggle_repo,
        kaggle_tasks_dir=tasks_dir,
        kaggle_output_root=kaggle_out,
        kaggle_memory_dir=mem_dir,
        gen2_state_dir=state_dir,
        gen2_images_dir=img_dir,
        disk4_root=disk4,
        darvin_repo_dir=darvin_repo,
        darvin_workspace_root=tmp_path,
        darvin_output_root=darvin_out,
        secrets_dir=secrets_dir,
        ppt_secrets_dir=tmp_path / "ppt-darvin",
        web_research_bin=web_research_bin,
        dr_health_fetcher=lambda url, timeout=2.0: {
            "ok": True,
            "service": "mac-web-research-gateway",
            "daily_usage": {"chatgpt": {"used": 5, "limit": 50}, "gemini": {"used": 3, "limit": 50}},
            "url": url,
        },
        subprocess_runner=fake_runner,
        clock=lambda: now_ref[0],
    )
    mgr.phanthy_api_key_file = phanthy_key_file  # type: ignore[attr-defined]

    machines = [
        {
            "machine_id": "gpu03",
            "name": "GPU03",
            "status": "online",
            "gpu_total": 8,
            "gpu_busy": 2,
            "memory_used_gb": 120.0,
            "memory_total_gb": 640.0,
            "gpus": [
                {"index": 0, "name": "A100", "memory_used_mb": 78000.0, "memory_total_mb": 81920.0, "busy": True},
                {"index": 5, "name": "A100", "memory_used_mb": 100.0, "memory_total_mb": 81920.0, "busy": False},
                {"index": 6, "name": "A100", "memory_used_mb": 100.0, "memory_total_mb": 81920.0, "busy": False},
            ],
        },
        {
            "machine_id": "local",
            "name": "GPU16",
            "status": "online",
            "gpu_total": 2,
            "gpu_busy": 0,
            "memory_used_gb": 2.0,
            "memory_total_gb": 160.0,
            "gpus": [
                {"index": 0, "name": "A100", "memory_used_mb": 10.0, "memory_total_mb": 81920.0, "busy": False},
            ],
        },
    ]

    gen2_runs = [
        {
            "run_id": "gen2-ntl-r6e-gpu03-20261207-1656",
            "run_dir": str(active_run_dir),
            "line": "kaggle",
            "competition": "name-that-llm",
            "phase": "research",
            "effective_status": "running",
            "worker": "gpu03",
            "gpu_indices": [6],
            "remaining_sec": 3600,
            "updated_at": now_ref[0] - 900.0,  # 15 min stale telemetry, still running!
        },
        {
            "run_id": "gen2-ntl-r6d-gpu03-20261207-1544",
            "run_dir": str(resumable_run_dir),
            "line": "kaggle",
            "competition": "name-that-llm",
            "phase": "research",
            "effective_status": "exited",
            "worker": "gpu03",
            "writer_exited_at": 1796659000.0,
        },
        {
            "run_id": "gen2-ntl-sealed-old",
            "run_dir": str(sealed_run_dir),
            "line": "kaggle",
            "competition": "name-that-llm",
            "phase": "sealed",
            "effective_status": "completed",
            "worker": "gpu03",
            "writer_exited_at": 1796650000.0,
        },
    ]

    return {
        "mgr": mgr,
        "calls": calls,
        "captured_note_files": captured_note_files,
        "unit_states": unit_states,
        "machines": machines,
        "gen2_runs": gen2_runs,
        "jobs_path": jobs_path,
        "plans_path": plans_path,
        "views_path": views_path,
        "templates_path": templates_path,
        "alerts_path": alerts_path,
        "pool_path": pool_path,
        "phanthy_api_key_file": phanthy_key_file,
        "kaggle_py": kaggle_py,
        "darvin_py": darvin_py,
        "active_run_dir": active_run_dir,
        "resumable_run_dir": resumable_run_dir,
        "task_dir": tdir,
        "clock_box": now_ref,
        "tmp_path": tmp_path,
    }


def test_darvin_service_profile_uses_rsi_secrets_by_default(tmp_path: Path) -> None:
    secrets = tmp_path / ".config" / "rsi-secrets"
    legacy = secrets.with_name("ppt-darvin")
    secrets.mkdir(parents=True)
    legacy.mkdir()
    (secrets / "darvin-service.env").write_text("PPT_AGENT_BASE_URL=http://localhost\n", encoding="utf-8")
    (legacy / "service.env").write_text("PPT_AGENT_BASE_URL=http://localhost\n", encoding="utf-8")

    launcher = LauncherManager(jobs_path=None, secrets_dir=secrets)
    assert launcher.ppt_secrets_dir is None
    profiles = launcher._discover_env_profiles()
    assert set(profiles) == {"darvin-service"}
    assert profiles["darvin-service"]["roles"] == ["service"]

    launcher = LauncherManager(jobs_path=None, secrets_dir=secrets, ppt_secrets_dir=legacy)
    assert set(launcher._discover_env_profiles()) == {"darvin-service", "ppt-darvin-service"}


def test_catalog_enforces_dev_brief_redline_resumable_eligibility_and_image_profiles(tmp_path: Path) -> None:
    fx = _build_fixture_env(tmp_path)
    cat = fx["mgr"].get_catalog(machines=fx["machines"], cockpit_available=True, gen2_runs=fx["gen2_runs"])

    ntl = next(t for t in cat["targets"] if t["id"] == "kaggle:name-that-llm")
    # Contract DEV_BRIEF.md must NEVER be discovered or defaulted!
    assert ntl["defaults"]["dev_brief_id"] == "none"
    assert all(b["kind"] == "u_local_next" for b in ntl["dev_briefs"])
    assert not any("contract_brief" == b["kind"] or "DEV_BRIEF.md" in b["label"] for b in ntl["dev_briefs"])

    # Only exited non-sealed run is resumable (active run AND sealed run excluded!)
    assert [r["run_id"] for r in ntl["resumable_runs"]] == ["gen2-ntl-r6d-gpu03-20261207-1544"]

    # Image profile never exposes invalid 'lean'
    img_vals = [o["value"] for o in ntl["image_profile_options"]]
    assert img_vals == ["full"]
    assert "lean" not in img_vals

    # Word delivery target is fixed CPU with office image
    wd = next(t for t in cat["targets"] if t["id"] == "darvin:word_delivery")
    assert wd["capabilities"]["gpu_policy"] == "disabled"
    assert "gpu_enabled" not in wd["supported_params"]
    assert [o["value"] for o in wd["image_profile_options"]] == ["office"]

    # Zero secret leakage
    raw_json = json.dumps(cat)
    assert "SK_ULTRA_SECRET_KEY_9999" not in raw_json
    assert "SK_DARVIN_SECRET_8888" not in raw_json
    assert "SUPER_SECRET_SUB_TOKEN" not in raw_json


def test_catalog_ignores_archived_and_hidden_task_directories(tmp_path: Path) -> None:
    fx = _build_fixture_env(tmp_path)
    active_task = fx["task_dir"]
    contract = (active_task / "kaggle_contract.json").read_text(encoding="utf-8")
    for name in ("_archived", ".hidden"):
        excluded_task = active_task.parent / name
        excluded_task.mkdir()
        (excluded_task / "kaggle_contract.json").write_text(contract, encoding="utf-8")

    catalog = fx["mgr"].get_catalog(machines=fx["machines"], cockpit_available=True)
    target = next(t for t in catalog["targets"] if t["id"] == "kaggle:name-that-llm")
    task_ids = [sp["id"] for sp in target["startpoints"] if sp["kind"] == "kaggle_task_contract"]
    assert task_ids == [f"task:{active_task.name}"]


def test_strict_type_validation_gpu_consistency_and_contract_locks(tmp_path: Path) -> None:
    fx = _build_fixture_env(tmp_path)
    mgr: LauncherManager = fx["mgr"]

    # Unknown top-level field rejected
    _, err, code = mgr.preflight({"line": "kaggle", "target_id": "kaggle:name-that-llm", "extra_top": 1})
    assert code == 400 and err == "unknown_field:extra_top"

    # Bool & float rejected for integer fields
    _, err, code = mgr.preflight({"line": "kaggle", "target_id": "kaggle:name-that-llm", "overrides": {"seconds": True}})
    assert code == 400 and err == "invalid_number:seconds"
    _, err, code = mgr.preflight({"line": "kaggle", "target_id": "kaggle:name-that-llm", "overrides": {"cpus": 8.5}})
    assert code == 400 and err == "invalid_integer:cpus"

    # Unsupported param for target (GPU param on fixed-CPU Word) rejected
    _, err, code = mgr.preflight({"line": "darvin", "target_id": "darvin:word_delivery", "overrides": {"gpu_enabled": True}})
    assert code == 400 and err == "unsupported_param:gpu_enabled"

    # Kaggle cannot disable GPU
    _, err, code = mgr.preflight({"line": "kaggle", "target_id": "kaggle:name-that-llm", "overrides": {"gpu_enabled": False}})
    assert code == 400 and err == "kaggle_gpu_required"

    # Kaggle gpus=1 vs gpu_indices="5,6" bidirectional mismatch rejected!
    _, err, code = mgr.preflight(
        {
            "line": "kaggle",
            "target_id": "kaggle:name-that-llm",
            "overrides": {"worker": "gpu03", "gpus": 1, "gpu_indices": "5,6"},
        },
        machines=fx["machines"],
        cockpit_available=True,
    )
    assert code == 400 and "gpu_count_indices_mismatch" in str(err)

    # Darvin multi-GPU rejected (never silently truncated!)
    _, err, code = mgr.preflight(
        {
            "line": "darvin",
            "target_id": "darvin:ppt322",
            "overrides": {"worker": "gpu16", "gpu_enabled": True, "gpu_indices": "5,6"},
        },
        machines=fx["machines"],
        cockpit_available=True,
    )
    assert code == 400 and err == "darvin_single_gpu_only"

    # Kaggle contract locks: auth_mode mismatch, web_search unauthorized, shm > memory, min_free_gib < contract
    pf_bad, err_b, code_b = mgr.preflight(
        {
            "line": "kaggle",
            "target_id": "kaggle:name-that-llm",
            "overrides": {
                "auth_mode": "gateway",
                "search_profile": "rsi-lab-kaggle-provider",
                "memory_gib": 16,
                "shm_gib": 32,
                "min_free_gib": 12,
            },
        },
        machines=fx["machines"],
        cockpit_available=True,
    )
    assert code_b == 200 and err_b is None and pf_bad is not None
    assert pf_bad["can_start"] is False
    fail_ids = {c["id"] for c in pf_bad["checks"] if c["status"] == "fail"}
    assert "contract_auth_mode_lock" in fail_ids
    assert "web_search_contract_guard" in fail_ids
    assert "shm_vs_memory" in fail_ids
    assert "gpu_min_free_contract" in fail_ids


def test_word_runner_safe_disable_switches_and_python312_real_venv_probe(tmp_path: Path) -> None:
    fx = _build_fixture_env(tmp_path)
    mgr: LauncherManager = fx["mgr"]

    # Word runner (v0.1.2 unified --profile): subagent_enabled=False & dr_max_per_run=0 reflected in profile + argv
    pf, err, code = mgr.preflight(
        {
            "line": "darvin",
            "target_id": "darvin:word_delivery",
            "overrides": {"subagent_enabled": False, "dr_max_per_run": 0},
        },
        machines=fx["machines"],
        cockpit_available=True,
    )
    assert code == 200 and err is None and pf is not None
    assert pf["can_start"] is True
    assert pf["preflight_mode"] == "host_profile"
    assert pf["stop_mode"] == "graceful_seal" and pf["stop_signal"] == "SIGTERM"
    argv = pf["command_preview"]["argv"]
    assert "--profile" in argv
    assert "--expected-image-id" in argv and argv[argv.index("--expected-image-id") + 1] == "sha256:office0002"
    prof_w = pf["launch_profile_preview"]
    assert prof_w["model_routing"]["subagent_enabled"] is False
    assert prof_w["model_routing"]["subagent_model"] is None
    assert prof_w["network_research"]["l3_dr"]["enabled"] is False
    assert prof_w["network_research"]["l3_dr"]["max_per_run"] == 0

    # Python probe rejects 3.11 and rejects non-venv 3.12, accepts real 3.12 venv
    py311 = _make_fake_venv_python(tmp_path / "py311")
    r311 = _probe_python_binary(py311, lambda cmd, timeout=5.0: subprocess.CompletedProcess(cmd, 0, "3.11.15|1|1\n", ""))
    assert r311["ok"] is False and "python_below_3_12" in str(r311["error"])

    r_novenv = _probe_python_binary(py311, lambda cmd, timeout=5.0: subprocess.CompletedProcess(cmd, 0, "3.12.5|1|0\n", ""))
    assert r_novenv["ok"] is False and "not_in_venv" in str(r_novenv["error"])

    r_ok = _probe_python_binary(py311, lambda cmd, timeout=5.0: subprocess.CompletedProcess(cmd, 0, "3.12.13|1|1\n", ""))
    assert r_ok["ok"] is True


def test_plan_id_cross_second_launch_replay_drift_and_per_attempt_meta(tmp_path: Path) -> None:
    clock_box = [1796660000.0]
    fx = _build_fixture_env(tmp_path, clock_box=clock_box)
    mgr: LauncherManager = fx["mgr"]

    # Preflight Kaggle at t=0
    pf, err, code = mgr.preflight(
        {
            "line": "kaggle",
            "target_id": "kaggle:name-that-llm",
            "overrides": {"worker": "gpu03", "gpu_indices": "6", "run_label": "crosssec"},
            "visible_keys": ["worker", "gpu_indices", "seconds"],
        },
        machines=fx["machines"],
        cockpit_available=True,
        gen2_runs=[],
    )
    assert code == 200 and err is None and pf is not None
    assert pf["can_start"] is True
    assert pf["stop_mode"] == "graceful_seal"
    assert pf["stop_signal"] == "SIGTERM"
    plan_id = pf["plan_id"]
    assert plan_id.startswith("lplan-")

    # Missing plan_id -> 400
    _, e_miss, c_miss = mgr.start_run({"allow_warnings": True})
    assert c_miss == 400 and e_miss == "missing_plan_id"

    # Advance clock by 25 seconds (cross-second!) -> MUST succeed without 409!
    clock_box[0] += 25.0
    job, err_s, code_s = mgr.start_run(
        {"plan_id": plan_id, "plan_hash": pf["plan_hash"], "allow_warnings": True}
    )
    assert code_s == 200 and err_s is None and job is not None
    assert job["status"] == "launched"
    assert job["stop_mode"] == "graceful_seal"
    assert job["attempt_id"] in job["meta_dir"]
    assert Path(job["manifest_path"]).is_file()
    assert not Path(job["run_dir"]).exists()

    sd_calls = [c for c in fx["calls"] if c[:2] == ["systemd-run", "--user"]]
    assert len(sd_calls) == 1
    assert "--property=KillSignal=SIGTERM" in sd_calls[0]
    assert "--property=KillMode=mixed" in sd_calls[0]
    assert "--property=TimeoutStopSec=360" in sd_calls[0]

    # Replaying consumed plan_id -> 409 plan_already_consumed
    _, e_rep, c_rep = mgr.start_run({"plan_id": plan_id, "allow_warnings": True})
    assert c_rep == 409 and e_rep == "plan_already_consumed"

    # Input drift invalidates plan before start
    pf2, _, _ = mgr.preflight(
        {"line": "kaggle", "target_id": "kaggle:name-that-llm", "overrides": {"worker": "gpu03", "gpu_indices": "5"}},
        machines=fx["machines"],
        cockpit_available=True,
        gen2_runs=[],
    )
    assert pf2 is not None
    (fx["task_dir"] / "rules.md").write_text("# Mutated rules!\n", encoding="utf-8")
    _, e_dr, c_dr = mgr.start_run({"plan_id": pf2["plan_id"], "allow_warnings": True})
    assert c_dr == 409 and str(e_dr).startswith("plan_inputs_drifted:")

    # Expired plan (>900s) -> 409 plan_expired
    pf3, _, _ = mgr.preflight(
        {"line": "darvin", "target_id": "darvin:word_delivery"},
        machines=fx["machines"],
        cockpit_available=True,
        gen2_runs=[],
    )
    assert pf3 is not None
    assert pf3["stop_mode"] == "graceful_seal" and pf3["stop_signal"] == "SIGTERM"
    clock_box[0] += 1000.0
    _, e_exp, c_exp = mgr.start_run({"plan_id": pf3["plan_id"], "allow_warnings": True})
    assert c_exp == 409 and e_exp == "plan_expired"


def test_note_injection_blocked_exact_stop_binding_and_heartbeat_separation(tmp_path: Path) -> None:
    fx = _build_fixture_env(tmp_path)
    mgr: LauncherManager = fx["mgr"]

    # 1. External active run with 15-min stale heartbeat MUST still be running (never marked dead/resumable!)
    jobs_view = mgr.get_jobs(gen2_runs=fx["gen2_runs"])
    ext_run = next(r for r in jobs_view["runs"] if r["run_id"] == "gen2-ntl-r6e-gpu03-20261207-1656")
    assert ext_run["effective_status"] == "running"
    assert ext_run["telemetry_freshness"] == "stale"
    assert ext_run["telemetry_note"]
    assert ext_run["can_resume"] is False
    assert ext_run["can_stop"] is False
    assert "非面板托管" in str(ext_run["stop_disabled_reason"])

    # 2. Stopping external run MUST fail with 409 external_run_stop_unsupported
    _, st_err, st_code = mgr.stop_run(
        run_id="gen2-ntl-r6e-gpu03-20261207-1656",
        confirm=True,
        gen2_runs=fx["gen2_runs"],
    )
    assert st_code == 409 and st_err == "external_run_stop_unsupported"
    assert not any(c[:3] == ["systemctl", "--user", "list-units"] for c in fx["calls"])

    # 3. Note option injection payload (`--note-file=/etc/passwd`) passed safely via 0600 temp file, sender forced to owner
    malicious_text = "--note-file=/etc/passwd\n--state-root /tmp/evil"
    nres, nerr, ncode = mgr.send_note(
        run_id="gen2-ntl-r6e-gpu03-20261207-1656",
        text=malicious_text,
        sender="spoofed_attacker",
        gen2_runs=fx["gen2_runs"],
    )
    assert ncode == 200 and nerr is None and nres is not None
    assert "secret_leak_should_not_pass" not in json.dumps(nres)
    assert nres["chars"] == len(malicious_text)
    assert nres["audit"]["sender"] == "owner"

    note_cmd = [c for c in fx["calls"] if "--note" in c][-1]
    assert "--note-file" in note_cmd
    assert "--sender" in note_cmd and note_cmd[note_cmd.index("--sender") + 1] == "owner"
    assert malicious_text not in note_cmd
    assert len(fx["captured_note_files"]) == 1
    assert fx["captured_note_files"][0]["mode"] == "0o600"
    assert fx["captured_note_files"][0]["content"] == malicious_text
    # Temp file cleaned up in finally
    assert not Path(fx["captured_note_files"][0]["path"]).exists()

    # 4. Launch a board-managed run -> stop succeeds cleanly via exact `systemctl --user stop --no-block <unit>`
    pf, _, _ = mgr.preflight(
        {"line": "darvin", "target_id": "darvin:word_delivery"},
        machines=fx["machines"],
        cockpit_available=True,
        gen2_runs=[],
    )
    assert pf is not None
    job, _, code_s = mgr.start_run({"plan_id": pf["plan_id"], "allow_warnings": True})
    assert code_s == 200 and job is not None
    # Simulate run_dir created by started runner
    Path(job["run_dir"]).mkdir(parents=True, exist_ok=True)
    stop_res, stop_err, stop_code = mgr.stop_run(run_id=job["run_id"], confirm=True, reason="boss_stop")
    assert stop_code == 200 and stop_err is None and stop_res is not None
    assert stop_res["unit_name"] == job["unit_name"]
    assert stop_res["stop_mode"] == "graceful_seal"
    stop_cmds = [c for c in fx["calls"] if c[:3] == ["systemctl", "--user", "stop"]]
    assert stop_cmds == [["systemctl", "--user", "stop", "--no-block", job["unit_name"]]]

    # 5. Batch systemd query: get_jobs does NOT fan out N+1 `systemctl --user show` calls
    fx["calls"].clear()
    mgr.get_jobs(gen2_runs=fx["gen2_runs"])
    show_calls = [c for c in fx["calls"] if c[:3] == ["systemctl", "--user", "show"]]
    assert len(show_calls) <= 1


def test_real_runner_argparse_regression(tmp_path: Path) -> None:
    """Verify launcher-generated Kaggle & Darvin command previews emit matching --profile and --pack selectors offline."""
    fx = _build_fixture_env(tmp_path)
    mgr: LauncherManager = fx["mgr"]

    pf_k, err_k, code_k = mgr.preflight(
        {
            "line": "kaggle",
            "target_id": "kaggle:name-that-llm",
            "overrides": {"worker": "gpu03", "gpu_indices": "6", "seconds": 3600},
        },
        machines=fx["machines"],
        cockpit_available=True,
    )
    assert code_k == 200 and err_k is None and pf_k is not None
    assert "--profile" in pf_k["command_preview"]["argv"]
    assert pf_k["launch_profile_preview"]["resources"]["worker"] == "gpu03"
    assert pf_k["launch_profile_preview"]["resources"]["gpu_indices"] == [6]

    expected = {
        "darvin:ppt322": ("ppt322", {"gpu_enabled": True, "gpu_indices": "6", "early_finish": "allow"}),
        "darvin:word_delivery": ("word_docx", {"subagent_enabled": False, "dr_max_per_run": 0}),
        "darvin:word_329": ("word_329", {"subagent_enabled": False, "dr_max_per_run": 0}),
    }
    catalog = mgr.get_catalog()
    darvin = {t["id"]: t for t in catalog["targets"] if t["line"] == "darvin"}
    assert darvin.keys() == expected.keys()
    for target, (pack, overrides) in expected.items():
        plan, error, code = mgr.preflight(
            {"line": "darvin", "target_id": target, "overrides": overrides},
            machines=fx["machines"],
            cockpit_available=True,
        )
        assert code == 200 and error is None and plan is not None
        argv = plan["command_preview"]["argv"]
        assert Path(argv[2]).name == darvin[target]["runner_script"] == "darvin_service_runner.py"
        assert "--profile" in argv and argv.count("--pack") == 1
        assert argv[argv.index("--pack") + 1] == darvin[target]["pack"] == pack


def test_xss_sanitization_in_gen2_and_lines(tmp_path: Path) -> None:
    run_dir = tmp_path / "gen2-xss-test"
    run_dir.mkdir(parents=True)
    (run_dir / "LIVE_STATUS.json").write_text(
        json.dumps(
            {
                "schema": "gen2-thin-live-v1",
                "run_id": "gen2-xss-test",
                "phase": "research",
                "notes": {"exists": True, "lines": "<img src=x onerror=alert(1)>", "size_bytes": "<script>"},
                "eval_queue": {"scored": "<b>9</b>", "running": 1},
            }
        ),
        encoding="utf-8",
    )
    parsed = parse_gen2_run(run_dir, now=1796660000.0)
    assert parsed["notes"]["lines"] == 0
    assert parsed["notes"]["size_bytes"] == 0
    assert parsed["eval_queue"]["scored"] == 0

    res_dir = tmp_path / "rsi-research"
    camp = res_dir / "camp-xss"
    camp.mkdir(parents=True)
    (camp / "firewall_state.json").write_text(
        json.dumps({"campaign_id": "c1", "gen_runs": "<svg/onload=alert(1)>", "weekly_spend_usd": "bad"}),
        encoding="utf-8",
    )
    line_doc = load_rsi_research_line(research_dir=res_dir)
    assert line_doc["firewall"]["gen_runs"] == 0
    assert line_doc["firewall"]["weekly_spend_usd"] == 0.0


def test_http_server_auth_origin_content_type_and_e2e_flow(tmp_path: Path) -> None:
    fx = _build_fixture_env(tmp_path)

    # 1. Non-loopback (0.0.0.0) fail-closed 503 when operator token is NOT configured
    cfg_unconf = BoardConfig(
        host="0.0.0.0",
        port=0,
        roots=[str(tmp_path)],
        gen2_roots=[str(tmp_path / "disk4")],
        gen2_state_dir=tmp_path / "gen2-host",
        enable_live_kaggle=False,
        harvest_jobs_path=None,
        launcher_jobs_path=fx["jobs_path"],
        launcher_plans_path=fx["plans_path"],
        launcher_views_path=fx["views_path"],
        launcher_templates_path=fx["templates_path"],
        launcher_alerts_path=fx["alerts_path"],
        operator_token=None,
        operator_token_file=None,
    )
    store_unconf = BoardStateStore(
        cfg_unconf,
        systemd_discoverer=lambda: [],
        disk_discoverer=lambda _roots: [],
        cockpit_fetcher=lambda _url, _to: None,
        launcher_manager=fx["mgr"],
    )
    srv_unconf = ExperimentBoardHTTPServer(("0.0.0.0", 0), store_unconf, cfg_unconf.web_dir)
    t_u = threading.Thread(target=srv_unconf.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True)
    t_u.start()
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        base_u = f"http://127.0.0.1:{srv_unconf.server_address[1]}"
        with opener.open(f"{base_u}/api/launcher/auth", timeout=5) as r:
            auth_doc = json.loads(r.read().decode("utf-8"))
        assert auth_doc == {"auth_required": True, "loopback_only": False, "configured": False, "unlocked": False}

        req = urllib.request.Request(
            f"{base_u}/api/launcher/preflight",
            data=b"{}",
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc:
            opener.open(req, timeout=5)
        assert exc.value.code == 503
        assert json.loads(exc.value.read().decode("utf-8"))["error"] == "operator_auth_not_configured"
    finally:
        srv_unconf.shutdown()
        srv_unconf.server_close()
        t_u.join(timeout=3)

    # 2. Non-loopback (0.0.0.0) token file 0600 loading + full auth/Origin/Sec-Fetch-Site/Content-Type checks
    tok_val = "test-super-secret-hex-token-0123456789abcdef"
    tok_file = tmp_path / "operator.env"
    tok_file.write_text(f"RSI_BOARD_OPERATOR_TOKEN={tok_val}\n", encoding="utf-8")
    tok_file.chmod(0o644)
    assert load_operator_token(None, tok_file) is None  # rejects non-0600!
    tok_file.chmod(0o600)
    assert load_operator_token(None, tok_file) == tok_val

    cfg = BoardConfig(
        host="0.0.0.0",
        port=0,
        roots=[str(tmp_path)],
        gen2_roots=[str(tmp_path / "disk4")],
        gen2_state_dir=tmp_path / "gen2-host",
        enable_live_kaggle=False,
        harvest_jobs_path=None,
        launcher_jobs_path=fx["jobs_path"],
        launcher_plans_path=fx["plans_path"],
        launcher_views_path=fx["views_path"],
        launcher_templates_path=fx["templates_path"],
        launcher_alerts_path=fx["alerts_path"],
        operator_token_file=tok_file,
    )
    store = BoardStateStore(
        cfg,
        systemd_discoverer=lambda: [],
        disk_discoverer=lambda _roots: [],
        cockpit_fetcher=lambda _url, _to: {
            "machines": [
                {
                    "machine_id": "gpu03",
                    "name": "GPU03",
                    "last_probe": {
                        "status": "online",
                        "gpus": [{"index": 6, "name": "A100", "memory_used_mb": 100.0, "memory_total_mb": 81920.0}],
                    },
                }
            ]
        },
        launcher_manager=fx["mgr"],
    )
    server = ExperimentBoardHTTPServer(("0.0.0.0", 0), store, cfg.web_dir)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}"

    def req_raw(method: str, path: str, body: Optional[bytes] = None, headers: Optional[Dict[str, str]] = None) -> Tuple[int, Dict[str, Any]]:
        r = urllib.request.Request(f"{base}{path}", data=body, headers=headers or {}, method=method)
        try:
            with opener.open(r, timeout=5) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read().decode("utf-8"))

    try:
        # Wrong Content-Type -> 415
        st, d = req_raw("POST", "/api/launcher/preflight", b"{}", {"Content-Type": "text/plain", "X-RSI-Operator-Token": tok_val})
        assert st == 415 and d["error"] == "unsupported_media_type"

        # Wrong Origin -> 403
        st, d = req_raw(
            "POST",
            "/api/launcher/preflight",
            b"{}",
            {"Content-Type": "application/json", "Origin": "http://evil.invalid:9999", "X-RSI-Operator-Token": tok_val},
        )
        assert st == 403 and d["error"] == "origin_mismatch"

        # Cross-site Sec-Fetch-Site -> 403
        st, d = req_raw(
            "POST",
            "/api/launcher/preflight",
            b"{}",
            {"Content-Type": "application/json", "Sec-Fetch-Site": "cross-site", "X-RSI-Operator-Token": tok_val},
        )
        assert st == 403 and d["error"] == "cross_site_forbidden"

        # Missing token -> 401
        st, d = req_raw("POST", "/api/launcher/preflight", b"{}", {"Content-Type": "application/json"})
        assert st == 401 and d["error"] == "operator_auth_required"

        # Auth check & verify with valid token & same-origin
        auth_headers = {
            "Content-Type": "application/json; charset=utf-8",
            "Origin": base,
            "Sec-Fetch-Site": "same-origin",
            "X-RSI-Operator-Token": tok_val,
        }
        st, d = req_raw("GET", "/api/launcher/auth", None, {"X-RSI-Operator-Token": tok_val})
        assert st == 200 and d == {"auth_required": True, "loopback_only": False, "configured": True, "unlocked": True}
        st, d = req_raw("POST", "/api/launcher/auth/verify", b"{}", auth_headers)
        assert st == 200 and d["unlocked"] is True
        assert req_raw("GET", "/health")[0] == 200

        # Preflight + Start via plan_id
        pf_body = json.dumps(
            {
                "line": "kaggle",
                "target_id": "kaggle:name-that-llm",
                "mode": "default",
                "overrides": {"worker": "gpu03", "gpu_indices": "6"},
                "visible_keys": ["worker", "gpu_indices", "seconds"],
            }
        ).encode("utf-8")
        st_p, pf = req_raw("POST", "/api/launcher/preflight", pf_body, auth_headers)
        assert st_p == 200 and pf["can_start"] is True and pf["plan_id"].startswith("lplan-")
        assert isinstance(pf.get("opening_md_preview"), str) and "OPENING" in pf["opening_md_preview"]
        assert isinstance(pf.get("mounted_readonly_files"), list) and len(pf["mounted_readonly_files"]) >= 2
        st_plans, plans = req_raw("GET", "/api/launcher/plans", headers=auth_headers)
        assert st_plans == 200 and plans["plans"] == [
            {"plan_id": pf["plan_id"], "expires_at": pf["expires_at"], "can_start": True}
        ]

        start_body = json.dumps(
            {"plan_id": pf["plan_id"], "plan_hash": pf["plan_hash"], "allow_warnings": True}
        ).encode("utf-8")
        st_s, started = req_raw("POST", "/api/launcher/start", start_body, auth_headers)
        assert st_s == 200 and started["ok"] is True
        prof_written = Path(started["job"]["launch_profile_path"])
        assert prof_written.is_file() and oct(prof_written.stat().st_mode & 0o777) == "0o600"

        # GET /api/launcher/{catalog,jobs,views,templates,alerts} MUST require operator token when non-loopback (P1-2)
        for protected_get in (
            "/api/launcher/catalog",
            "/api/launcher/jobs",
            "/api/launcher/plans",
            "/api/launcher/views",
            "/api/launcher/templates",
            "/api/launcher/alerts",
        ):
            st_unauth, d_unauth = req_raw("GET", protected_get)
            assert st_unauth == 401 and d_unauth["error"] == "operator_auth_required"

        st_j, jobs = req_raw("GET", "/api/launcher/jobs", None, {"X-RSI-Operator-Token": tok_val})
        assert st_j == 200 and len(jobs["jobs"]) >= 1
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)


def test_phase2_start_modes_purity_l1_l2_l3_accounts_parallel_tree_and_post_run(tmp_path: Path) -> None:
    """Comprehensive Phase 2 coverage: 3 start modes, purity tags, L1/L2/L3, proxy validation, accounts/zhitaoz gate, TREE anti-dual-write, post_run hook & alerts."""
    fx = _build_fixture_env(tmp_path, online_tools=("web_search",))
    mgr: LauncherManager = fx["mgr"]

    # 1. Calibrated v0.1.2 live defaults: quota_limit=0, L1=True, L2=True (allow_public=True), L3=True (chatgpt_dr, max=10), alt_worker=True (max=10)
    cat = mgr.get_catalog(machines=fx["machines"], cockpit_available=True, gen2_runs=fx["gen2_runs"])
    ntl = next(t for t in cat["targets"] if t["id"] == "kaggle:name-that-llm")
    assert ntl["defaults"]["quota_limit"] == 0
    assert ntl["defaults"]["l1_search_enabled"] is True
    assert ntl["defaults"]["l2_egress_enabled"] is True
    assert ntl["defaults"]["l2_allow_public"] is True
    assert ntl["defaults"]["enable_dr"] is True
    assert ntl["defaults"]["dr_max_per_run"] == 10
    assert ntl["defaults"]["dr_default_provider"] == "chatgpt_dr"
    assert ntl["defaults"]["alt_worker_enabled"] is True
    assert ntl["defaults"]["alt_worker_max_calls"] == 10
    assert ntl["defaults"]["post_run_auto_u_local"] is True
    assert ntl["defaults"]["post_run_notify"] is True
    assert ntl["defaults"]["score_timeout"] == 900
    assert any(a["account"] == "zhitaoz" and a["is_main"] is True for a in ntl["account_pool"])
    assert any(a["account"] == "aodiwang" and a["is_main"] is False for a in ntl["account_pool"])

    # 2. Greenfield pure vs custom_hybrid
    pf_gf, err_gf, code_gf = mgr.preflight(
        {
            "line": "kaggle",
            "target_id": "kaggle:name-that-llm",
            "overrides": {"start_mode": "greenfield", "worker": "gpu03", "gpu_indices": "5"},
        },
        machines=fx["machines"],
        cockpit_available=True,
        gen2_runs=[],
    )
    assert code_gf == 200 and err_gf is None and pf_gf is not None
    assert pf_gf["can_start"] is True
    assert pf_gf["purity_tag"] == "greenfield_pure"
    assert pf_gf["launch_profile_preview"]["startpoint"]["tree_enabled"] is False
    assert pf_gf["launch_profile_preview"]["startpoint"]["tree_path"] is None
    assert pf_gf["launch_profile_preview"]["startpoint"]["isolate_cache"] is True

    pf_hyb, err_h, code_h = mgr.preflight(
        {
            "line": "kaggle",
            "target_id": "kaggle:name-that-llm",
            "overrides": {"start_mode": "greenfield", "isolate_cache": False, "worker": "gpu03", "gpu_indices": "5"},
        },
        machines=fx["machines"],
        cockpit_available=True,
        gen2_runs=[],
    )
    assert code_h == 200 and err_h is None and pf_hyb is not None
    assert pf_hyb["purity_tag"] == "custom_hybrid"

    # 3. L2 custom proxy URL validation (accept valid custom, reject 17890 / whitespace / creds / empty domains)
    _, err_p1, c_p1 = mgr.preflight(
        {"line": "kaggle", "target_id": "kaggle:name-that-llm", "overrides": {"l2_proxy_url": "http://127.0.0.1:17890"}}
    )
    assert c_p1 == 400 and "reserved_port_17890" in str(err_p1)
    _, err_p2, c_p2 = mgr.preflight(
        {"line": "kaggle", "target_id": "kaggle:name-that-llm", "overrides": {"l2_proxy_url": "http://user:pass@127.0.0.1:17891"}}
    )
    assert c_p2 == 400 and "credentials_forbidden" in str(err_p2)
    pf_l2_empty, _, c_l2e = mgr.preflight(
        {
            "line": "kaggle",
            "target_id": "kaggle:name-that-llm",
            "overrides": {
                "l2_egress_enabled": True,
                "l2_allow_public": False,
                "l2_proxy_url": "https://proxy.example.com:8443",
                "l2_allowed_domains": "",
            },
        },
        machines=fx["machines"],
        cockpit_available=True,
    )
    assert c_l2e == 200 and pf_l2_empty is not None and pf_l2_empty["can_start"] is False
    pf_l2_ok, _, c_l2ok = mgr.preflight(
        {
            "line": "kaggle",
            "target_id": "kaggle:name-that-llm",
            "overrides": {
                "worker": "gpu03",
                "gpu_indices": "5",
                "l2_egress_enabled": True,
                "l2_allow_public": False,
                "l2_proxy_url": "https://proxy.example.com:8443",
                "l2_allowed_domains": "pypi.org, huggingface.co",
            },
        },
        machines=fx["machines"],
        cockpit_available=True,
    )
    assert c_l2ok == 200 and pf_l2_ok is not None and pf_l2_ok["can_start"] is True
    assert pf_l2_ok["launch_profile_preview"]["network_research"]["l2_egress"]["proxy_url"] == "https://proxy.example.com:8443"
    assert pf_l2_ok["launch_profile_preview"]["network_research"]["l2_egress"]["allowed_domains"] == ["pypi.org", "huggingface.co"]

    # 4. Multi-account test pool + zhitaoz double fail-closed gate
    pf_multi, _, _ = mgr.preflight(
        {
            "line": "kaggle",
            "target_id": "kaggle:name-that-llm",
            "overrides": {"worker": "gpu03", "gpu_indices": "5", "enable_platform": True, "submission_accounts": ["aodiwang", "maqiancheng93"]},
        },
        machines=fx["machines"],
        cockpit_available=True,
    )
    assert pf_multi is not None and pf_multi["can_start"] is True
    assert pf_multi["launch_profile_preview"]["submission"]["accounts"] == ["aodiwang", "maqiancheng93"]

    pf_main_noack, _, _ = mgr.preflight(
        {
            "line": "kaggle",
            "target_id": "kaggle:name-that-llm",
            "overrides": {"worker": "gpu03", "gpu_indices": "5", "enable_platform": True, "submission_accounts": ["zhitaoz"]},
        },
        machines=fx["machines"],
        cockpit_available=True,
    )
    assert pf_main_noack is not None
    assert pf_main_noack["can_start"] is False
    assert pf_main_noack["requires_main_account_ack"] is True

    pf_main_ack, _, _ = mgr.preflight(
        {
            "line": "kaggle",
            "target_id": "kaggle:name-that-llm",
            "overrides": {
                "worker": "gpu03",
                "gpu_indices": "5",
                "enable_platform": True,
                "submission_accounts": ["zhitaoz"],
                "allow_main_account_explicit_ack": True,
            },
        },
        machines=fx["machines"],
        cockpit_available=True,
    )
    assert pf_main_ack is not None and pf_main_ack["can_start"] is True and pf_main_ack["includes_main_account"] is True
    # Start without explicit ack in start payload -> rejected fail-closed!
    _, err_sn, c_sn = mgr.start_run({"plan_id": pf_main_ack["plan_id"], "allow_warnings": True})
    assert c_sn == 400 and err_sn == "main_account_requires_explicit_ack"
    # Start with wrong confirm text -> rejected!
    _, err_sw, c_sw = mgr.start_run(
        {"plan_id": pf_main_ack["plan_id"], "allow_warnings": True, "allow_main_account_explicit_ack": True, "main_account_confirm_text": "wrong"}
    )
    assert c_sw == 400 and err_sw == "main_account_confirm_text_mismatch"
    # Start with explicit ack + exact "zhitaoz" -> succeeds!
    job_m, err_sm, c_sm = mgr.start_run(
        {"plan_id": pf_main_ack["plan_id"], "allow_warnings": True, "allow_main_account_explicit_ack": True, "main_account_confirm_text": "zhitaoz"}
    )
    assert c_sm == 200 and err_sm is None and job_m is not None
    assert job_m["includes_main_account"] is True

    # 5. Same-competition runs can each publish their own tree without importing one.
    pf_par, _, _ = mgr.preflight(
        {
            "line": "kaggle",
            "target_id": "kaggle:name-that-llm",
            "overrides": {"worker": "gpu03", "gpu_indices": "5", "tree_enabled": False, "tree_writeback_enabled": True},
        },
        machines=fx["machines"],
        cockpit_available=True,
        gen2_runs=fx["gen2_runs"],  # has active gen2-ntl-r6e-gpu03-20261207-1656!
    )
    assert pf_par is not None
    assert pf_par["tree_writeback_auto_downgraded"] is False
    assert pf_par["launch_profile_preview"]["startpoint"]["tree_enabled"] is False
    assert pf_par["launch_profile_preview"]["startpoint"]["tree_writeback_enabled"] is True
    assert "[BOARD PARALLEL GUARD]" not in (pf_par["opening_md_preview"] or "")

    # 6. Post-run ExecStopPost hook script generation, execution & alerts read flow
    hook_path = Path(job_m["post_run_hook_path"])
    assert hook_path.is_file() and oct(hook_path.stat().st_mode & 0o777) == "0o700"
    sd_call = [c for c in fx["calls"] if c[:2] == ["systemd-run", "--user"]][-1]
    assert any(arg.startswith("--property=ExecStopPost=-") and str(hook_path) in arg for arg in sd_call)

    # Execute the generated post_run_hook.py directly with simulated systemd exit env -> must exit 0 and emit alert!
    hook_env = dict(os.environ, SERVICE_RESULT="success", EXIT_CODE="exited", EXIT_STATUS="0")
    hproc = subprocess.run([sys.executable, "-B", str(hook_path)], env=hook_env, capture_output=True, text=True, timeout=15)
    assert hproc.returncode == 0
    comp_evt = Path(job_m["meta_dir"]) / "completion_event.json"
    assert comp_evt.is_file()
    alerts_before = mgr.get_alerts()
    assert alerts_before["unread_count"] == 1
    eid = alerts_before["alerts"][0]["event_id"]
    marked, err_mr, code_mr = mgr.mark_alerts_read({"event_ids": [eid]})
    assert code_mr == 200 and err_mr is None and marked is not None and marked["unread_count"] == 0


def test_server_views_templates_persistence_loopback_auth_and_bot_cli(tmp_path: Path) -> None:
    """Verify loopback exemption vs 0.0.0.0 token auth, server views (incl. empty), templates persistence, and Bot CLI."""
    fx = _build_fixture_env(tmp_path)
    cfg_lb = BoardConfig(
        host="127.0.0.1",
        port=0,
        roots=[str(tmp_path)],
        gen2_roots=[str(tmp_path / "disk4")],
        gen2_state_dir=tmp_path / "gen2-host",
        enable_live_kaggle=False,
        harvest_jobs_path=None,
        launcher_jobs_path=fx["jobs_path"],
        launcher_plans_path=fx["plans_path"],
        launcher_views_path=fx["views_path"],
        launcher_templates_path=fx["templates_path"],
        launcher_alerts_path=fx["alerts_path"],
        operator_token=None,
        operator_token_file=None,
    )
    store_lb = BoardStateStore(
        cfg_lb,
        systemd_discoverer=lambda: [],
        disk_discoverer=lambda _roots: [],
        cockpit_fetcher=lambda _url, _to: None,
        launcher_manager=fx["mgr"],
    )
    srv = ExperimentBoardHTTPServer(("127.0.0.1", 0), store_lb, cfg_lb.web_dir)
    th = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True)
    th.start()
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    base = f"http://127.0.0.1:{srv.server_address[1]}"

    def req_lb(method: str, path: str, body: Optional[Dict[str, Any]] = None, extra_headers: Optional[Dict[str, str]] = None) -> Tuple[int, Dict[str, Any]]:
        hdrs = {"Accept": "application/json", **(extra_headers or {})}
        raw = None
        if body is not None:
            raw = json.dumps(body).encode("utf-8")
            hdrs.setdefault("Content-Type", "application/json")
        r = urllib.request.Request(f"{base}{path}", data=raw, headers=hdrs, method=method)
        try:
            with opener.open(r, timeout=5) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read().decode("utf-8"))

    try:
        # 1. Pure loopback: auth_required=False, loopback_only=True, unlocked=True even without token!
        st, auth_d = req_lb("GET", "/api/launcher/auth")
        assert st == 200 and auth_d == {"auth_required": False, "loopback_only": True, "configured": False, "unlocked": True}

        # Still enforces Origin & Content-Type on loopback!
        st, bad_orig = req_lb("POST", "/api/launcher/views", {"line": "kaggle", "name": "x", "keys": []}, {"Origin": "http://evil.invalid"})
        assert st == 403 and bad_orig["error"] == "origin_mismatch"

        # 2. Save named view with EXPLICIT EMPTY keys `[]` + read back + delete
        st, sv = req_lb("POST", "/api/launcher/views", {"line": "kaggle", "name": "zero-fields", "keys": []})
        assert st == 200 and sv["ok"] is True
        st, gv = req_lb("GET", "/api/launcher/views")
        assert st == 200 and any(v["name"] == "zero-fields" and v["keys"] == [] for v in gv["by_line"]["kaggle"]["saved_views"])
        st, dv = req_lb("POST", "/api/launcher/views/delete", {"line": "kaggle", "name": "zero-fields"})
        assert st == 200 and not any(v["name"] == "zero-fields" for v in dv["by_line"]["kaggle"]["saved_views"])

        # 3. Save named template containing zhitaoz -> ack stripped to False, includes_main_account=True
        st, stpl = req_lb(
            "POST",
            "/api/launcher/templates",
            {
                "name": "ntl-main-night",
                "description": "Night main test",
                "line": "kaggle",
                "target_id": "kaggle:name-that-llm",
                "mode": "manual",
                "values": {
                    "start_mode": "greenfield",
                    "enable_platform": True,
                    "submission_accounts": ["zhitaoz"],
                    "allow_main_account_explicit_ack": True,
                    "seconds": 7200,
                },
                "overrides": {"seconds": 7200, "allow_main_account_explicit_ack": True},
            },
        )
        assert st == 200 and stpl["ok"] is True
        tpl = stpl["template"]
        assert tpl["includes_main_account"] is True
        assert "allow_main_account_explicit_ack" not in tpl["values"]
        assert "allow_main_account_explicit_ack" not in tpl["overrides"]

        # 4. Bot CLI lists & shows template with explicit RED zhitaoz warning
        cli_script = Path(__file__).resolve().parent.parent / "scripts/launcher_template_cli.py"
        p_list = subprocess.run(
            [sys.executable, str(cli_script), "--templates-path", str(fx["templates_path"]), "--list"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        assert p_list.returncode == 0 and "ntl-main-night" in p_list.stdout and "zhitaoz" in p_list.stdout

        p_show = subprocess.run(
            [sys.executable, str(cli_script), "--templates-path", str(fx["templates_path"]), "--show", "ntl-main-night"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        assert p_show.returncode == 0 and "zhitaoz" in p_show.stderr and "ntl-main-night" in p_show.stdout

        # 5. Direct render_template_profile NEVER auto-enables allow_main_account_explicit_ack
        rendered, rerr = fx["mgr"].render_template_profile("ntl-main-night")
        assert rerr is None and rendered is not None
        assert rendered["includes_main_account"] is True
        assert rendered["profile"]["submission"]["allow_main_account_explicit_ack"] is False

        # Delete template
        st, dt = req_lb("POST", "/api/launcher/templates/delete", {"name": "ntl-main-night"})
        assert st == 200 and dt["templates"] == []
    finally:
        srv.shutdown()
        srv.server_close()
        th.join(timeout=3)


def test_review_item8_legacy_snapshot_resume_and_network_alt_worker_locks(tmp_path: Path) -> None:
    """Item 8: Resuming a pre-`--profile` frozen snapshot falls back cleanly to legacy CLI `--resume`, and v0.1.2 resume locks restore network_research & alt_worker."""
    fx = _build_fixture_env(tmp_path)
    mgr: LauncherManager = fx["mgr"]

    # 1. Create a legacy resumable Kaggle run whose frozen snapshot script uses argparse WITHOUT `--profile`
    legacy_run_id = "gen2-enveda-legacy-20261201-0101"
    legacy_run_dir = mgr.kaggle_output_root / legacy_run_id
    (legacy_run_dir / "inbox").mkdir(parents=True)
    (legacy_run_dir / "public-config").mkdir(parents=True)
    (legacy_run_dir / "public-config/OPENING.md").write_text("# Legacy Enveda Opening\n", encoding="utf-8")
    snap_script = legacy_run_dir / "_host_snapshot/scripts/gen2_run.py"
    snap_script.parent.mkdir(parents=True)
    snap_script.write_text(
        "import argparse\n"
        "p = argparse.ArgumentParser()\n"
        "p.add_argument('--resume', action='store_true')\n",
        encoding="utf-8",
    )
    legacy_priv = mgr.gen2_state_dir / legacy_run_id
    legacy_priv.mkdir(parents=True)
    (legacy_priv / "RUN.json").write_text(
        json.dumps({
            "run_id": legacy_run_id,
            "run_path": str(legacy_run_dir),
            "host": "gpu03",
            "phase": "research",
            "session_id": "sess-legacy",
            "writer_exited_at": 1796000000.0,
            "box_stopped": True,
            "host_snapshot": {"snapshot_path": str(legacy_run_dir / "_host_snapshot")},
        }),
        encoding="utf-8",
    )
    (legacy_priv / "LAUNCH_POLICY.json").write_text(
        json.dumps({
            "worker": "gpu03",
            "auth_mode": "subscription",
            "image_profile": "full",
            "thinking": "high",
            "gpu": True,
            "gpus": 1,
            "gpu_indices": [5],
            "egress": {},
            "search_env_file": None,
            "platform": False,
        }),
        encoding="utf-8",
    )
    (legacy_priv / "JUDGE.json").write_text(
        json.dumps({"task": "kaggle", "kaggle": {"competition": "name-that-llm"}}),
        encoding="utf-8",
    )

    pf_leg, err_leg, code_leg = mgr.preflight(
        {
            "line": "kaggle",
            "target_id": "kaggle:name-that-llm",
            "overrides": {"start_mode": "resume", "resume_run_id": legacy_run_id},
        },
        machines=fx["machines"],
        cockpit_available=True,
    )
    assert code_leg == 200 and err_leg is None and pf_leg is not None
    assert pf_leg["preflight_mode"] == "legacy_snapshot_compat"
    assert pf_leg["can_start"] is True
    argv_leg = pf_leg["command_preview"]["argv"]
    assert str(snap_script) in argv_leg
    assert "--profile" not in argv_leg
    assert "--resume" in argv_leg
    assert "Legacy Enveda Opening" in (pf_leg.get("opening_md_preview") or "")

    # 2. v0.1.2 resumable run with structured network_research + alt_worker restores locks and flags drift
    v2_run_id = "gen2-ntl-v012-20261208-0202"
    v2_run_dir = mgr.kaggle_output_root / v2_run_id
    (v2_run_dir / "inbox").mkdir(parents=True)
    v2_priv = mgr.gen2_state_dir / v2_run_id
    v2_priv.mkdir(parents=True)
    (v2_priv / "RUN.json").write_text(
        json.dumps({
            "run_id": v2_run_id,
            "run_path": str(v2_run_dir),
            "host": "gpu03",
            "phase": "research",
            "session_id": "sess-v2",
            "writer_exited_at": 1796500000.0,
            "box_stopped": True,
        }),
        encoding="utf-8",
    )
    (v2_priv / "LAUNCH_POLICY.json").write_text(
        json.dumps({
            "worker": "gpu03",
            "auth_mode": "subscription",
            "image_profile": "full",
            "thinking": "high",
            "gpu": True,
            "gpus": 1,
            "gpu_indices": [6],
            "network_research": {
                "l1_search": {"enabled": False, "max_calls_per_run": 0, "search_env_file": None},
                "l2_egress": {"enabled": True, "allow_public": False, "proxy_url": "http://127.0.0.1:17891", "allowed_domains": ["arxiv.org"]},
                "l3_dr": {"enabled": True, "default_provider": "chatgpt", "max_per_run": 1, "max_per_day": 10, "timeout_sec": 1800, "min_remaining_sec": 300},
            },
            "alt_worker": {"enabled": True, "max_calls_per_run": 5},
        }),
        encoding="utf-8",
    )
    (v2_priv / "JUDGE.json").write_text(
        json.dumps({"task": "kaggle", "kaggle": {"competition": "name-that-llm"}}),
        encoding="utf-8",
    )
    pf_v2, err_v2, code_v2 = mgr.preflight(
        {
            "line": "kaggle",
            "target_id": "kaggle:name-that-llm",
            "overrides": {"start_mode": "resume", "resume_run_id": v2_run_id},
        },
        machines=fx["machines"],
        cockpit_available=True,
    )
    assert code_v2 == 200 and err_v2 is None and pf_v2 is not None
    prof_v2 = pf_v2["launch_profile_preview"]
    assert prof_v2["network_research"]["l1_search"]["enabled"] is False
    assert prof_v2["network_research"]["l2_egress"]["allow_public"] is False
    assert prof_v2["network_research"]["l2_egress"]["allowed_domains"] == ["arxiv.org"]
    assert prof_v2["network_research"]["l3_dr"]["max_per_run"] == 1
    assert prof_v2["alt_worker"]["enabled"] is True
    assert prof_v2["alt_worker"]["max_calls_per_run"] == 5

    # Explicit override conflicting with frozen alt_worker_max_calls triggers resume_policy_drift
    pf_drift, _, _ = mgr.preflight(
        {
            "line": "kaggle",
            "target_id": "kaggle:name-that-llm",
            "overrides": {"start_mode": "resume", "resume_run_id": v2_run_id, "alt_worker_max_calls": 2},
        },
        machines=fx["machines"],
        cockpit_available=True,
    )
    assert pf_drift is not None and pf_drift["can_start"] is False
    assert any(c["id"] == "resume_policy_drift" and c["status"] == "fail" for c in pf_drift["checks"])


def test_fetch_paper_independent_of_l1_l2_l3(tmp_path: Path) -> None:
    """L1/L2/L3 are independent of the fetch and paper adapters."""
    fx = _build_fixture_env(tmp_path)
    mgr: LauncherManager = fx["mgr"]
    pf, err, code = mgr.preflight(
        {
            "line": "kaggle",
            "target_id": "kaggle:name-that-llm",
            "overrides": {
                "worker": "gpu03",
                "gpu_indices": "6",
                "l1_search_enabled": False,
                "l2_egress_enabled": False,
                "enable_dr": False,
            },
        },
        machines=fx["machines"],
        cockpit_available=True,
    )
    assert code == 200 and err is None and pf is not None
    nr = pf["launch_profile_preview"]["network_research"]
    assert nr["l1_search"]["enabled"] is False
    assert nr["l2_egress"]["enabled"] is False
    assert nr["l3_dr"]["enabled"] is False
    assert nr["fetch"]["enabled"] is True
    assert nr["paper"]["enabled"] is True


def test_review_item15_kaggle_default_search_profile_rsi_lab_provider(tmp_path: Path) -> None:
    """Item 15: Kaggle target with web_search authorized defaults search_profile to rsi-lab-provider when present."""
    fx_auth = _build_fixture_env(tmp_path / "auth", online_tools=("web_search",))
    opts_auth = fx_auth["mgr"].get_catalog(machines=fx_auth["machines"], cockpit_available=True)
    by_id_auth = {t["id"]: t for t in opts_auth["targets"]}
    assert by_id_auth["kaggle:name-that-llm"]["defaults"]["search_profile"] == "rsi-lab-provider"
    pf, error, status = fx_auth["mgr"].preflight(
        {"line": "kaggle", "target_id": "kaggle:name-that-llm", "overrides": {"search_profile": "none"}},
        machines=fx_auth["machines"], cockpit_available=True,
    )
    assert status == 200 and pf is not None, error
    assert any(c["id"] == "l1_search_inactive" and c["status"] == "fail" for c in pf["checks"])

    # Unauthorized contract (online_tools=[]) stays 'none' so web_search_contract_guard does not false-fail
    fx_no = _build_fixture_env(tmp_path / "noauth", online_tools=())
    opts_no = fx_no["mgr"].get_catalog(machines=fx_no["machines"], cockpit_available=True)
    by_id_no = {t["id"]: t for t in opts_no["targets"]}
    assert by_id_no["kaggle:name-that-llm"]["defaults"]["search_profile"] == "none"


def test_kaggle_plan_asset_policy_and_mid_only_override(tmp_path: Path) -> None:
    fx = _build_fixture_env(tmp_path)
    mgr = fx["mgr"]
    asset_policy = mgr.kaggle_tasks_dir / "ntl-r6e" / "asset_policy.json"
    payload = {"line": "kaggle", "target_id": "kaggle:name-that-llm", "mode": "default"}

    def resolve(**overrides):
        plan, error, status = mgr._resolve_plan(
            {**payload, "overrides": {"worker": "gpu03", "gpu_indices": "6", **overrides}},
            machines=fx["machines"], cockpit_available=True,
        )
        assert status == 200, error
        return plan

    assert "asset_policy" not in resolve()["exec"]["launch_profile"]
    asset_policy.write_text('{"approved": {}}', encoding="utf-8")
    default = resolve()
    assert default["exec"]["launch_profile"]["asset_policy"] == str(asset_policy)
    assert str(asset_policy) in {fp["path"] for fp in default["exec"]["input_fingerprints"]}
    assert "asset_policy" not in resolve(asset_policy="")["exec"]["launch_profile"]

    custom = tmp_path / "other_policy.json"
    custom.write_text('{"approved": {}}', encoding="utf-8")
    plan = resolve(asset_policy=str(custom), enable_platform=True, submission_accounts=["lilac1996"], disable_test_account_final=True)
    profile = plan["exec"]["launch_profile"]
    assert profile["asset_policy"] == str(custom)
    assert profile["submission"]["enabled"] is True and profile["submission"]["allow_test_account_final"] is False
    assert plan["public_plan"]["resolved_policy"]["submission"]["allow_test_account_final"] is False

    missing = resolve(asset_policy=str(tmp_path / "missing.json"))["public_plan"]
    assert missing["can_start"] is False
    assert any(c["id"] == "asset_policy_missing" and c["status"] == "fail" for c in missing["checks"])


def test_finished_and_crashed_runs_suppress_stale_telemetry_and_starting_phase(tmp_path: Path) -> None:
    fx = _build_fixture_env(tmp_path)
    mgr: LauncherManager = fx["mgr"]
    now_ts = fx["clock_box"][0]
    state_dir = tmp_path / "gen2-host"
    darvin_out = tmp_path / "disk4" / "darvin-rsi"

    # 1) Sealed run with old updated_at (>10 min stale) suppresses stale telemetry warning
    sealed_dir = darvin_out / "darvin-word-delivery-gen2-20261208-040000-r4champ"
    sealed_dir.mkdir(parents=True)
    sealed_priv = state_dir / "darvin-word-delivery-gen2-20261208-040000-r4champ"
    sealed_priv.mkdir(parents=True)
    (sealed_priv / "RUN.json").write_text(
        json.dumps(
            {
                "run_id": "darvin-word-delivery-gen2-20261208-040000-r4champ",
                "run_path": str(sealed_dir),
                "host": "gpu16",
                "phase": "sealed",
                "writer_exited_at": now_ts - 8600.0,
            }
        ),
        encoding="utf-8",
    )

    # 2) Stopped external run whose RUN.json still has stale "starting" phase while gen2_run reports crashed/exited
    crashed_dir = darvin_out / "darvin-ppt322-office-k3ds-gen2-v011-20261207-r2"
    crashed_dir.mkdir(parents=True)
    crashed_priv = state_dir / "darvin-ppt322-office-k3ds-gen2-v011-20261207-r2"
    crashed_priv.mkdir(parents=True)
    (crashed_priv / "RUN.json").write_text(
        json.dumps(
            {
                "run_id": "darvin-ppt322-office-k3ds-gen2-v011-20261207-r2",
                "run_path": str(crashed_dir),
                "host": "gpu16",
                "phase": "starting",
                "box_stopped": False,
            }
        ),
        encoding="utf-8",
    )

    gen2_runs = list(fx["gen2_runs"]) + [
        {
            "run_id": "darvin-word-delivery-gen2-20261208-040000-r4champ",
            "run_dir": str(sealed_dir),
            "line": "darvin",
            "competition": "darvin",
            "phase": "sealed",
            "effective_status": "completed",
            "worker": "gpu16",
            "updated_at": now_ts - 8606.0,
        },
        {
            "run_id": "darvin-ppt322-office-k3ds-gen2-v011-20261207-r2",
            "run_dir": str(crashed_dir),
            "line": "darvin",
            "competition": "ppt322",
            "phase": "exited",
            "effective_status": "crashed",
            "worker": "gpu16",
            "updated_at": now_ts - 62338.0,
        },
    ]

    jobs_view = mgr.get_jobs(gen2_runs=gen2_runs)
    by_id = {r["run_id"]: r for r in jobs_view["runs"]}

    sealed_run = by_id["darvin-word-delivery-gen2-20261208-040000-r4champ"]
    assert sealed_run["is_running"] is False
    assert sealed_run["phase"] == "sealed"
    assert sealed_run["telemetry_freshness"] == "ended"
    assert sealed_run["telemetry_note"] is None

    crashed_run = by_id["darvin-ppt322-office-k3ds-gen2-v011-20261207-r2"]
    assert crashed_run["is_running"] is False
    assert crashed_run["effective_status"] == "crashed"
    assert crashed_run["phase"] == "exited"
    assert crashed_run["telemetry_freshness"] == "ended"
    assert crashed_run["telemetry_note"] is None

    # 3) Active external run with 15-min stale heartbeat still emits stale telemetry_note
    active_run = by_id["gen2-ntl-r6e-gpu03-20261207-1656"]
    assert active_run["is_running"] is True
    assert active_run["effective_status"] == "running"
    assert active_run["telemetry_freshness"] == "stale"
    assert active_run["telemetry_note"]




def test_workspace_snapshot_never_becomes_default(tmp_path: Path) -> None:
    fx = _build_fixture_env(tmp_path)
    active = fx["task_dir"]
    extra = active.parent / "restored"
    extra.mkdir()
    contract = json.loads((active / "kaggle_contract.json").read_text())
    contract["workspace_snapshot"] = "/mnt/zt/disk4/test-snapshot"
    (extra / "kaggle_contract.json").write_text(json.dumps(contract))
    cat = fx["mgr"].get_catalog(machines=fx["machines"], cockpit_available=True)
    target = next(t for t in cat["targets"] if t["id"] == "kaggle:name-that-llm")
    assert target["defaults"]["startpoint_id"] == f"task:{active.name}"
    assert any(s["id"] == "task:restored" and "快照恢复" in s["label"] for s in target["startpoints"])


def test_alt_worker_defaults_profile_and_rejects_research_agy_or_subagent_clash(tmp_path: Path) -> None:
    fx = _build_fixture_env(tmp_path)
    mgr: LauncherManager = fx["mgr"]

    pf, err, code = mgr.preflight(
        {
            "line": "kaggle",
            "target_id": "kaggle:name-that-llm",
            "overrides": {"alt_worker_enabled": True, "alt_worker_model": "claude-opus-5-5", "alt_worker_max_calls": 3},
        },
        machines=fx["machines"],
        cockpit_available=True,
    )
    assert code == 200 and err is None and pf is not None and pf["can_start"] is True
    alt = pf["launch_profile_preview"]["alt_worker"]
    assert alt["enabled"] is True and alt["model"] == "claude-opus-5-5" and alt["accepted_upstream_models"] == ["claude-opus-5-5"]
    assert alt["origin"] == "http://127.0.0.1:8789" and alt["max_calls_per_run"] == 3 and alt["key_file"] == "~/.config/phanthy-local-api/api-key"

    for research_line in ("research", "rsi-research"):
        pf_r, err_r, code_r = mgr.preflight(
            {"line": research_line, "target_id": "research:traffic", "overrides": {"alt_worker_enabled": True, "alt_worker_model": "claude-opus-5-5"}},
            machines=fx["machines"], cockpit_available=True,
        )
        assert pf_r is None and code_r == 400 and err_r == "research_line_not_enabled"

    for bad_model in ("agy-claude-opus-5-5", "agy-opus", "claude-opus-4-6"):
        pf_b, err_b, code_b = mgr.preflight(
            {"line": "kaggle", "target_id": "kaggle:name-that-llm", "overrides": {"alt_worker_enabled": True, "alt_worker_model": bad_model}},
            machines=fx["machines"], cockpit_available=True,
        )
        assert pf_b is None and code_b == 400 and err_b is not None

    pf_c, err_c, code_c = mgr.preflight(
        {
            "line": "kaggle",
            "target_id": "kaggle:name-that-llm",
            "overrides": {"subagent_enabled": True, "subagent_model": "claude-opus-5-5", "alt_worker_enabled": True, "alt_worker_model": "claude-opus-5-5"},
        },
        machines=fx["machines"], cockpit_available=True,
    )
    assert code_c == 400 and pf_c is None and err_c == "invalid_option:subagent_model"


def test_rogii2_main_only_isolation_and_data_ready_sentinel_gate(tmp_path: Path) -> None:
    tasks_dir = tmp_path / "gen2-tasks"
    tdir = tasks_dir / "rogii2-r1"
    tdir.mkdir(parents=True)
    (tdir / "accounts.json").write_text(json.dumps({"accounts": {"zhitaoz": {"role": "main"}}}), encoding="utf-8")
    (tdir / "platform_config.json").write_text(
        json.dumps({"platform_python": "/usr/bin/python3", "research_host": "/tmp/rh", "accounts_file": str(tdir / "accounts.json"), "allowed_accounts": ["zhitaoz"], "role": "main", "reserve_final": 1, "allow_test_account_final": False, "submit_timeout_sec": 300}),
        encoding="utf-8",
    )
    (tdir / "asset_policy.json").write_text(json.dumps({"denied_licenses": [], "denied": [], "approved": {}, "automatic": {"enabled": True, "allow_remote_fetch": True, "classes": {"model": {}, "dataset": {}}}}), encoding="utf-8")
    (tdir / "rules.md").write_text("# ROGII 2 Rules\nPlatform submission disabled by default.\n", encoding="utf-8")
    sentinel = tmp_path / "MIRROR_COMPLETE.json"
    contract = {
        "competition": "rogii-2-wellbore-curve-tracing", "type": "direct_zip", "metric": "Curve-PQ", "direction": "maximize",
        "validation_root": str(tdir), "fixed_split": None, "scorer_entrypoint": "score_candidate.py", "t0_mount": "t0",
        "t0_entry": "submission.csv.zip", "submission_filename": "submission.csv.zip", "env_root": "/mnt/zt/local/runtimes/ml-py311-full",
        "auth_mode": "subscription", "pi_api": "openai-responses", "research_deadline": "2026-12-20T22:30:00Z",
        "submission_deadline": "2026-12-20T23:00:00Z", "seal_buffer_sec": 1800, "round_id": "rogii2-r1",
        "platform_submissions_disabled": True, "online_submit_allowed": False, "enable_platform": False,
        "account_policy": {"accounts": {"zhitaoz": "main"}, "selected_account": "zhitaoz", "reserve_final": 1},
        "gpu": {"min_free_gib": 16, "gpu_count": 1}, "model": "gpt-6.3-astra", "context_window": 272000, "vision_input": True,
        "online_tools": ["web_search"], "readonly": {}, "direct_zip": {"delivery_entrypoint": "validate_rogii2_zip.py", "fold": "b12_holdout_415", "seed": 0},
        "model_budget": {
            "subagent_model": "phanrouter-PR-O-6.2-sol",
            "allowed_models": ["gpt-6.3-astra", "phanrouter-PR-O-6.2-sol", "gpt-6.2-sol"],
            "pricing": {"model": "gpt-6.3-astra", "context_window": 272000, "max_output_tokens": 32768, "input_per_million": "0", "output_per_million": "0", "cached_input_per_million": "0", "cache_write_per_million": "0"},
        },
        "data_ready_sentinel": str(sentinel),
    }
    (tdir / "kaggle_contract.json").write_text(json.dumps(contract), encoding="utf-8")
    pool_file = tmp_path / "pool.json"
    pool_file.write_text(json.dumps({"accounts": [{"name": "wangaodi", "owner": "aodiwang", "priority": 1, "enabled": True}]}), encoding="utf-8")
    images_dir = tmp_path / "images"
    images_dir.mkdir()
    (images_dir / "gen2-dev-full-test.json").write_text(json.dumps({"tag": "gen2-dev:full", "image_id": "sha256:" + "a" * 64}), encoding="utf-8")
    secrets_dir = tmp_path / "secrets"
    secrets_dir.mkdir()
    (secrets_dir / "pi-chatgpt-subscription.json").write_text("{}", encoding="utf-8")
    (secrets_dir / "rsi-lab-kaggle-provider.env").write_text("RSI_MODEL_BASE_URL=http://127.0.0.1:4000\nRSI_MODEL_API_KEY=dummy\n", encoding="utf-8")
    (secrets_dir / "rsi-lab-provider.env").write_text("TAVILY_API_KEY=dummy\n", encoding="utf-8")

    svc = LauncherManager(
        kaggle_tasks_dir=tasks_dir, kaggle_pool_path=pool_file, gen2_state_dir=tmp_path / "gen2-host",
        kaggle_output_root=tmp_path / "kaggle-out", darvin_output_root=tmp_path / "darvin-out",
        plans_path=tmp_path / "plans.json", jobs_path=tmp_path / "jobs.json", gen2_images_dir=images_dir, secrets_dir=secrets_dir,
    )
    t = svc._build_internal_registry()["targets"]["kaggle:rogii-2-wellbore-curve-tracing"]
    assert t["online_submit_enabled"] is False and t["test_account"] is None and t["main_account_locked"] == "zhitaoz"
    assert [a["account"] for a in t["account_pool"]] == ["zhitaoz"]
    assert all(sp["account_allowlist"] == ["zhitaoz"] and sp["platform_submissions_disabled"] is True for sp in t["startpoints"])

    svc._run_host_preflight = lambda **_kw: {"ok": True, "errors": [], "warnings": [], "purity_tag": "warm_carryover", "mounted_readonly_files": []}
    svc._script_supports_profile_flag = lambda _p: True
    payload = {"line": "kaggle", "target_id": "kaggle:rogii-2-wellbore-curve-tracing", "mode": "default", "overrides": {"worker": "gpu16"}}

    # Missing -> fail, copying -> fail, completed -> pass
    rec_miss, err, st = svc._resolve_plan(payload)
    assert st == 200 and err is None and rec_miss is not None and rec_miss["can_start"] is False
    assert any(c["id"] == "data_ready_sentinel" and c["status"] == "fail" and "data_ready_sentinel_missing" in c["detail"] for c in rec_miss["public_plan"]["checks"])

    sentinel.write_text(json.dumps({"status": "copying"}), encoding="utf-8")
    rec_copy, _, _ = svc._resolve_plan(payload)
    assert rec_copy is not None and rec_copy["can_start"] is False
    assert any(c["id"] == "data_ready_sentinel" and c["status"] == "fail" for c in rec_copy["public_plan"]["checks"])

    sentinel.write_text(json.dumps({"status": "completed"}), encoding="utf-8")
    rec_ok, _, _ = svc._resolve_plan(payload)
    assert rec_ok is not None and any(c["id"] == "data_ready_sentinel" and c["status"] == "pass" for c in rec_ok["public_plan"]["checks"])


def test_catalog_startpoint_metadata_and_word329_brief_isolation(tmp_path: Path) -> None:
    fx = _build_fixture_env(tmp_path)
    mgr = fx["mgr"]
    c_path = fx["task_dir"] / "kaggle_contract.json"
    c_doc = json.loads(c_path.read_text(encoding="utf-8"))
    c_doc.update({"t0_entry": "baseline_model.ipynb", "fixed_split": "fixed_split.json", "readonly": {"ntl-public": str(tmp_path / "ro-public"), "ntl-history": str(tmp_path / "ro-history"), "ntl-prev-round": str(tmp_path / "ro-prev-round")}})
    c_path.write_text(json.dumps(c_doc), encoding="utf-8")

    darvin_out = mgr.darvin_output_root
    for rname, content in (("darvin-word-delivery-gen2-20261208-040000-r4champ", "# Word Delivery Brief\n"), ("darvin-word329-gen2-20261209-170031-25f6", "# Word 329 Brief\n")):
        d = darvin_out / rname / "u-local"
        d.mkdir(parents=True, exist_ok=True)
        (d / "DEV_BRIEF_NEXT.md").write_text(content, encoding="utf-8")

    w329_tokens = mgr._competition_tokens("word_329")
    assert "word_delivery" not in w329_tokens and "word_329" in w329_tokens and "word329" in w329_tokens
    wd_briefs = mgr._discover_readonly_briefs("word_delivery", line="darvin")
    w329_briefs = mgr._discover_readonly_briefs("word_329", line="darvin")
    assert len(wd_briefs) == 1 and "darvin-word-delivery" in wd_briefs[0]["source_label"]
    assert len(w329_briefs) == 1 and "darvin-word329" in w329_briefs[0]["source_label"]

    cat = mgr.get_catalog(machines=fx["machines"], cockpit_available=True, gen2_runs=fx["gen2_runs"])
    ntl = next(t for t in cat["targets"] if t["id"] == "kaggle:name-that-llm")
    warm_sp = next(sp for sp in ntl["startpoints"] if sp["kind"] == "kaggle_task_contract")
    clean_sp = next(sp for sp in ntl["startpoints"] if sp["kind"] == "kaggle_clean_seed")
    assert warm_sp["readonly_mounts"] == ["ntl-history", "ntl-prev-round", "ntl-public"] and warm_sp["stripped_carryover_mounts"] == []
    assert clean_sp["readonly_mounts"] == ["ntl-public"] and clean_sp["stripped_carryover_mounts"] == ["ntl-history", "ntl-prev-round"]
