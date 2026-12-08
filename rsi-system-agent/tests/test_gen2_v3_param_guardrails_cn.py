"""Unit tests for v3 parameterized guardrails, concise Chinese OPENING.md, and truncation/compaction fixes."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
import time
from types import SimpleNamespace

import pytest

from integrations.gen2_ops.kaggle_task import KaggleTask
from integrations.gen2_thin.executor import (
    ASYNC_SUBAGENT_EXTENSION,
    DEFAULT_GOAL_TEXT,
    HEADLESS_COMPACTION_EXTENSION,
    RESUME,
    Pi,
    _compact_rules_summary,
    build_subagent_short_card,
    opening,
)
from integrations.gen2_thin.profile import DEFAULT_MAX_CONCURRENT_SUBAGENTS, load_profile, validate_resume_policy
from scripts import gen2_run


def _sample_task(**overrides) -> KaggleTask:
    base = dict(
        competition="demo-comp",
        type="csv",
        metric="auc",
        direction="maximize",
        validation_root="/tmp/val",
        fixed_split="fold0",
        scorer_entrypoint="score.py",
        t0_mount="/tmp/t0",
        t0_entry="run.py",
        env_root="/tmp/env",
        auth_mode="gateway",
        research_deadline="2026-12-10T00:00:00+00:00",
        submission_deadline="2026-12-10T02:00:00+00:00",
        seal_buffer_sec=600,
        account_policy={"accounts": {"zhitaoz": "main", "aodiwang": "test"}, "selected_account": "aodiwang", "reserve_final": 1},
        gpu={"min_free_gib": 16},
        model="gpt-6.2-astra",
        model_budget={"max_cost_usd": "10"},
        round_id="r1",
    )
    base.update(overrides)
    return KaggleTask(**base)


def test_platform_submission_json_switches_take_priority_with_legacy_fallback(tmp_path):
    # 1. Contract JSON boolean switches (KaggleTask and raw dict)
    assert gen2_run._contract_forbids_platform_submission(_sample_task(platform_submissions_disabled=True))
    assert gen2_run._contract_forbids_platform_submission(_sample_task(online_submit_allowed=False))
    assert gen2_run._contract_forbids_platform_submission(_sample_task(enable_platform=False))
    assert gen2_run._contract_forbids_platform_submission({"enable_platform": False})
    assert gen2_run._contract_forbids_platform_submission({"submission": {"platform_submissions_disabled": True}})

    # 2. Profile JSON switches
    assert gen2_run._contract_forbids_platform_submission(
        None, profile={"submission": {"platform_submissions_disabled": True, "platform_submissions_disabled_reason": "offline only"}}
    ) == "offline only"
    assert gen2_run._contract_forbids_platform_submission(None, profile={"submission": {"enable_platform": False}})

    # 3. Clean Chinese rules without write-ban phrase does NOT trigger ban when JSON switches allow
    cn_rules = "# 赛题规则\n- 仅限本地评测或获准账号提交。\n"
    assert gen2_run._contract_forbids_platform_submission(_sample_task(), rules_text=cn_rules) is None

    # 4. Read-only legacy fallback for older packages with English or Chinese rules.md phrases
    legacy_en = tmp_path / "legacy_en.md"
    legacy_en.write_text("# Rules\n- Platform submission disabled for this round.\n", encoding="utf-8")
    assert gen2_run._contract_forbids_platform_submission(None, rules_path=legacy_en) is not None

    legacy_cn = tmp_path / "legacy_cn.md"
    legacy_cn.write_text("# 规则\n- 本轮禁止线上提交。\n", encoding="utf-8")
    assert gen2_run._contract_forbids_platform_submission(None, rules_path=legacy_cn) is not None

    # 5. When has_platform=False, OPENING.md never prints `rsi submit`
    p_no_plat = opening(
        rules="# 规则", deadline=1800000000.0, has_tree=False, has_platform=False,
        artifact="candidate", entry="run.py",
    )
    assert "rsi submit" not in p_no_plat


def test_dynamic_chinese_opening_contract_rendering_and_skeleton_size():
    quantum_rules = (
        "# Competition Rules — Google Quantum AI\n"
        "- **Competition**: `google-verifiable-quantum-circuit-compilation` (Deadline: `2027-01-20 23:59:00 UTC`).\n"
        "- **Verification Validity**: All three tracks must return `status == \"PASS\"` with zero phase errors.\n"
    )
    q_open = opening(
        rules=quantum_rules,
        deadline=1796737616.0,
        has_tree=True,
        has_platform=True,
        artifact="candidate",
        entry="submission.zip",
        subagent_info=("sol-worker", "phanrouter-PR-O-6.2-sol"),
        has_async_runtime=True,
        early_finish="deny",
        has_search=True,
        has_fetch=True,
        has_paper=True,
        has_assets=True,
        has_prior_art=True,
        has_dr=True,
        dr_providers=("chatgpt",),
        has_egress=True,
        egress_allow_public=True,
        goal_text="# GOAL\n\n争取最大真实评分提升。",
        alt_worker_info=("alt-worker", "claude-fable-5-2", 3),
        has_gpu_borrow=False,
        gpu_borrow_mode="dedicated",
        eval_needs_oof=False,
        eval_needs_test_pred=False,
    )
    # Heading normalized from # GOAL -> # 目标
    assert q_open.startswith("# 目标\n")
    assert DEFAULT_GOAL_TEXT.startswith("# 目标\n")
    # early_finish=deny hides rsi finish and strips outer-loop route steering & 429 lecture
    assert "rsi finish" not in q_open
    assert "structural or architectural hypothesis" not in q_open
    assert "429 budget_in_flight" not in q_open
    # Quantum omits --oof / --test-pred
    assert "rsi eval submit --artifact candidate --entry submission.zip [--note" in q_open
    assert "--oof" not in q_open and "--test-pred" not in q_open
    # DR lists only supported chatgpt provider, never fake gemini|both
    assert "[--provider chatgpt]" in q_open
    assert "gemini" not in q_open and "both" not in q_open
    # alt-worker appears only once in OPENING.md (in CLI tool list)
    assert q_open.count('subagent_start(agent="alt-worker"') == 1
    assert "agents/alt-worker.md" in q_open
    # Language convention present
    assert "请用中文撰写 `/work/NOTES.md`、`/work/FALSIFIED.md`、候选 `--note`、实验总结与求助说明" in q_open
    # Skeleton strictly < 2 KB
    skeleton = "## 会话契约\n" + q_open.split("\n\n## 会话契约\n", 1)[1]
    assert len(skeleton.encode("utf-8")) < 2048

    # NTL / Enveda require --oof and --test-pred (mandatory, no square brackets)
    ntl_open = opening(
        rules="# NTL Rules",
        deadline=1796737616.0,
        has_tree=False,
        has_platform=False,
        artifact="candidate",
        entry="predict.py",
        has_gpu_borrow=True,
        gpu_borrow_mode="cpu_dynamic_borrow",
        gpu_borrow_allow_idle_serving=True,
        eval_needs_oof=True,
        eval_needs_test_pred=True,
    )
    assert "rsi eval submit --artifact candidate --entry predict.py --oof <path> --test-pred <path> [--note" in ntl_open
    assert "[--oof" not in ntl_open and "[--test-pred" not in ntl_open
    # cpu_dynamic_borrow hides rsi gpu --switch
    assert "--switch" not in ntl_open
    assert "rsi gpu probe" in ntl_open and "rsi gpu run --mem-gib <N> -- <cmd>" in ntl_open
    # RESUME is concise Chinese
    assert "继续当前已保存会话" in RESUME and "/work/NOTES.md" in RESUME


def test_agent_profiles_cn_headers_and_no_gm_memo(tmp_path):
    pi = Pi(
        model="gpt-6.2-astra",
        api="openai-responses",
        context_window=272000,
        max_output_tokens=16384,
        subagent_model="phanrouter-PR-O-6.2-sol",
        alt_worker_model="claude-fable-5-2",
        alt_worker_api="anthropic-messages",
        alt_worker_max_calls=3,
    )
    pub = tmp_path / "pub"
    pub.mkdir()
    pi.configure(pub, "# Opening\n", write_gm_memo=True, goal_text=DEFAULT_GOAL_TEXT, rules_summary="Zero NIST.")
    assert not (pub / "GM_MEMO.md").exists()
    sol_md = (pub / "agents/sol-worker.md").read_text(encoding="utf-8")
    alt_md = (pub / "agents/alt-worker.md").read_text(encoding="utf-8")
    assert "description: 通用编码、EDA 与实验执行子代理" in sol_md
    assert "工作区：`/work`、`/scratch`、`/inputs`、`/development`（Host CLI：`rsi`）。" in sol_md
    assert "Workspace:" not in sol_md
    assert "description: Director 专属异构专家顾问" in alt_md
    assert "工作区：`/work`、`/scratch`、`/inputs`、`/development`（只读）。" in alt_md


def test_compact_rules_summary_preserves_redlines_without_midword_truncation():
    enveda = (
        "# Enveda CASMI 2026\n"
        "- **Competition**: `enveda-CASMI26-molecule-id-mass-spectra` (Deadline: `2026-12-31 UTC`).\n"
        "- **Offline Execution**: Kaggle executes the submitted notebook offline (`enable_internet: false`).\n"
        "- **Zero NIST**: Any NIST spectra, NIST-derived weights, or GNPS-NIST14-MATCHES are STRICTLY FORBIDDEN.\n"
    )
    e_sum = _compact_rules_summary(enveda)
    assert "Zero NIST" in e_sum
    assert "STRICTLY FORBIDDEN" in e_sum
    assert not e_sum.startswith("Competition:")

    quantum = (
        "# Competition Rules — Google Quantum AI\n"
        "- **Competition**: `google-verifiable-quantum-circuit-compilation` (Deadline: `2027-01-20 23:59:00 UTC`).\n"
        "- **Verification Validity**: All three tracks must return `status == \"PASS\"` with finite positive cost, "
        "zero phase errors, and exact tolerance compliance across all verification salts (do not rely on hash-derived salt noise).\n"
        "- **Reproducibility**: Keep clean reproducible Python circuit generator scripts.\n"
    )
    q_sum = _compact_rules_summary(quantum)
    assert "zero phase errors" in q_sum
    assert "google-verifiable-quantum-circuit-compilation" not in q_sum

    # Word-boundary check: never cut an ASCII word in half
    long_rule = "- Strictly forbidden to use external_unapproved_dataset_alpha_beta_gamma_delta during evaluation."
    trimmed = _compact_rules_summary(long_rule, max_chars=52)
    assert len(trimmed) <= 52
    assert trimmed.endswith("…")
    assert "external_unapproved_" not in trimmed  # dropped whole long token cleanly instead of half-word


def test_max_concurrent_subagents_profile_cli_and_resume_compat(tmp_path):
    _, args_default = gen2_run.parse_and_validate_args(["--task", "traffic", "--mode", "replay"])
    assert args_default.max_concurrent_subagents == DEFAULT_MAX_CONCURRENT_SUBAGENTS == 6

    _, args_custom = gen2_run.parse_and_validate_args([
        "--task", "traffic", "--mode", "replay", "--max-concurrent-subagents", "4",
    ])
    assert args_custom.max_concurrent_subagents == 4
    pol = gen2_run.build_launch_policy(args_custom, resolved_vision=False)
    assert pol["max_concurrent_subagents"] == 4

    # Legacy frozen LAUNCH_POLICY.json without max_concurrent_subagents matches default=6 cleanly
    pol_default = gen2_run.build_launch_policy(args_default, resolved_vision=False)
    legacy_frozen = {k: v for k, v in pol_default.items() if k != "max_concurrent_subagents"}
    validate_resume_policy(legacy_frozen, pol_default)

    # Drifted max_concurrent_subagents (4 vs 6) is detected on resume
    with pytest.raises(ValueError, match="max_concurrent_subagents"):
        validate_resume_policy(legacy_frozen, pol)


def test_async_subagent_and_headless_compaction_ts_contracts_and_cn_char_truncation(tmp_path):
    sub_src = Path(ASYNC_SUBAGENT_EXTENSION).read_text(encoding="utf-8")
    assert "DEFAULT_MAX_CONCURRENT_SUBAGENTS = 6" in sub_src
    assert "GEN2_MAX_CONCURRENT_SUBAGENTS" in sub_src
    assert '"rate_limited_retryable"' in sub_src
    assert "retryable: true" in sub_src
    assert "max_concurrent_subagents_reached" in sub_src
    assert "isRateLimitedRetryableError" in sub_src
    assert "TERMINAL_BUDGET_RE" in sub_src

    hc_src = Path(HEADLESS_COMPACTION_EXTENSION).read_text(encoding="utf-8")
    assert "MAX_NOTES_CHARS = 6144" in hc_src
    assert "MAX_FALSIFIED_CHARS = 4096" in hc_src
    assert "readTailChars" in hc_src
    assert "Array.from(raw)" in hc_src

    # Real Node.js execution test for readTailChars on multi-byte Chinese text & emoji
    if shutil.which("node"):
        cn_5000 = tmp_path / "cn_5000.md"
        cn_5000.write_text("汉" * 5000, encoding="utf-8")  # 15,000 UTF-8 bytes, 5,000 chars (< 6144)
        cn_7000 = tmp_path / "cn_7000.md"
        cn_7000.write_text(("实测🚀" * 2000), encoding="utf-8")  # 6,000+ chars with 4-byte emoji

        script = r"""
const fs = require("node:fs");
function readTailChars(filePath, maxChars) {
  const raw = fs.readFileSync(filePath, "utf-8").trim();
  const chars = Array.from(raw);
  if (chars.length <= maxChars) return raw;
  return "...(truncated head)...\n" + chars.slice(chars.length - maxChars).join("").trim();
}
const out5000 = readTailChars(process.argv[1], 6144);
const out7000 = readTailChars(process.argv[2], 4096);
console.log(JSON.stringify({
  len5000: Array.from(out5000).length,
  trunc5000: out5000.startsWith("...(truncated head)..."),
  hasFffd5000: out5000.includes("\uFFFD"),
  trunc7000: out7000.startsWith("...(truncated head)..."),
  tailLen7000: Array.from(out7000.split("\n", 2)[1]).length,
  hasFffd7000: out7000.includes("\uFFFD"),
}));
"""
        res = subprocess.run(
            ["node", "-e", script, str(cn_5000), str(cn_7000)],
            capture_output=True, text=True, check=True, timeout=10,
        )
        data = json.loads(res.stdout)
        assert data["len5000"] == 5000 and data["trunc5000"] is False and data["hasFffd5000"] is False
        assert data["trunc7000"] is True and data["tailLen7000"] == 4096 and data["hasFffd7000"] is False
