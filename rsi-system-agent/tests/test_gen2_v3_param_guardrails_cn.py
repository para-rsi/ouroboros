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
    # 1. Canonical contract top-level JSON boolean switches (accepted by KaggleTask)
    assert gen2_run._contract_forbids_platform_submission(_sample_task(platform_submissions_disabled=True))
    assert gen2_run._contract_forbids_platform_submission(_sample_task(online_submit_allowed=False))
    assert gen2_run._contract_forbids_platform_submission(_sample_task(enable_platform=False))
    assert gen2_run._contract_forbids_platform_submission({"enable_platform": False})
    # G1: Non-canonical nested contract["submission"] is NOT accepted by KaggleTask and NOT silently probed
    assert gen2_run._contract_forbids_platform_submission({"submission": {"platform_submissions_disabled": True}}) is None

    # 2. Canonical profile["submission"] JSON switches (accepted by profile.py)
    assert gen2_run._contract_forbids_platform_submission(
        None, profile={"submission": {"platform_submissions_disabled": True, "platform_submissions_disabled_reason": "offline only"}}
    ) == "offline only"
    assert gen2_run._contract_forbids_platform_submission(None, profile={"submission": {"enable_platform": False}})
    # G1: Non-canonical top-level profile["enable_platform"] or submission["online_submit_allowed"] are NOT silently probed
    assert gen2_run._contract_forbids_platform_submission(None, profile={"enable_platform": False}) is None
    assert gen2_run._contract_forbids_platform_submission(None, profile={"submission": {"online_submit_allowed": False}}) is None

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

    # 5. G2: When has_platform=False, OPENING.md strips online `rsi submit` instructions from rules body too
    p_no_plat = opening(
        rules=(
            "# 规则\n"
            "- Keep `oof.csv` clean.\n"
            "- Before `rsi eval submit` / `rsi submit`, verify GPU memory.\n"
            "- Request live Kaggle Public LB feedback via `rsi submit --candidate <eval_id> --kind mid`.\n"
        ),
        deadline=1800000000.0, has_tree=False, has_platform=False,
        artifact="candidate", entry="run.py",
    )
    assert "rsi submit" not in p_no_plat
    assert "Keep `oof.csv` clean." in p_no_plat
    assert "verify GPU memory" in p_no_plat
    assert "本场禁止线上平台提交" in p_no_plat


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
        dr_providers=("chatgpt_dr",),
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
    assert "[--provider auto|chatgpt_dr]" in q_open
    assert "gemini" not in q_open and "both" not in q_open
    # alt-worker appears only once in OPENING.md (in CLI tool list)
    assert q_open.count('subagent_start(agent="alt-worker"') == 1
    assert "agents/alt-worker.md" in q_open
    # Language convention present
    assert "请用中文撰写 `/work/NOTES.md`、`/work/FALSIFIED.md`、候选 `--note`、实验总结与求助说明" in q_open
    # A0-1 MID authorization & platform_wait CLI listed when platform enabled
    assert "MID 已授权" in q_open
    assert "rsi wait-platform" in q_open
    # Skeleton strictly < 2.5 KB (including A0-1 authorization & platform_wait CLI)
    skeleton = "## 会话契约\n" + q_open.split("\n\n## 会话契约\n", 1)[1]
    assert len(skeleton.encode("utf-8")) < 2560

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
    assert "默认基于 `/work/NOTES.md`、`/work/FALSIFIED.md`、数据与日志给出可证伪的高杠杆判断" in alt_md
    assert "若主控明确发起盲问，则仅基于题面、数据与评测口径独立推导，不依赖现役方案。" in alt_md


def test_compact_rules_summary_preserves_complete_redlines():
    enveda = (
        "# Enveda CASMI 2026\n"
        "- **Competition**: `enveda-CASMI26-molecule-id-mass-spectra` (Deadline: `2026-12-31 UTC`).\n"
        "- **Offline Execution**: Kaggle executes the submitted notebook offline (`enable_internet: false`).\n"
        "- **Zero NIST**: Any NIST spectra, NIST-derived weights, or GNPS-NIST14-MATCHES are STRICTLY FORBIDDEN.\n"
    )
    e_sum = _compact_rules_summary(enveda)
    assert "Zero NIST" in e_sum
    assert "禁止使用 NIST 或其衍生谱图、标签及权重。" in e_sum
    assert not e_sum.startswith("Competition:")

    quantum = (
        "# Competition Rules — Google Quantum AI\n"
        "- **Competition**: `google-verifiable-quantum-circuit-compilation` (Deadline: `2027-01-20 23:59:00 UTC`).\n"
        "- **Verification Validity**: All three tracks must return `status == \"PASS\"` with finite positive cost, "
        "zero phase errors, and exact tolerance compliance across all verification salts (do not rely on hash-derived salt noise).\n"
        "- **Reproducibility**: Keep clean reproducible Python circuit generator scripts.\n"
    )
    q_sum = _compact_rules_summary(quantum)
    assert "相位误差为零。" in q_sum
    assert "google-verifiable-quantum-circuit-compilation" not in q_sum

    bounded = _compact_rules_summary(enveda, max_chars=52)
    assert len(bounded) <= 52
    assert "隐藏真值" in bounded
    assert all(line.endswith("。") for line in bounded.splitlines())


@pytest.mark.parametrize("has_platform", [False, True])
def test_ntl_locked_rules_render_clean_opening_and_worker_card(tmp_path, has_platform):
    legacy_rules = (
        "# Competition Rules — Name That LLM\n"
        "- Pure single-doc OOT predictions with zero leakage.\n"
        "- Offline Kaggle notebook, producing /kaggle/working/submission.parquet.\n"
        "- Live Kaggle submissions use legacy-account only. Main account zhitaoz, "
        "/home/zengzhitao/.local/state, and kaggle-pool credentials are strictly forbidden.\n"
        "- Online Submission Default: enable_platform=false.\n"
    )
    text = gen2_run.render_run_opening(
        rules=legacy_rules, deadline=1799999999.875, started_at=1799996434,
        has_tree=False, has_platform=has_platform, artifact="candidate", entry="run.ipynb",
        has_dr=True, task_round_id="ntl-oot15-v2.1", type_c={"max_kernel_source_bytes": 1_040_000},
        platform_policy=gen2_run._build_platform_policy(has_platform=has_platform, account_order=["approved"]),
    )
    assert "研究截止于 2027-01-15 08:00:00 UTC（研究时长 59 分 26 秒，Unix `1800000000`" in text
    assert "逐篇独立推理" in text
    assert "1,040,000" in text and "RSI_MID_ASSET_ROOT" in text
    assert "`chatgpt_dr` / `gemini_dr` 联网深度调研" in text
    assert "`chatgpt_pro` / `gemini_chat` 零上下文纯长思考盲问" in text
    assert "勿附旧方案" in text
    assert "--keep-open" in text and "both" not in text and "instant" not in text
    assert ("MID 已授权" in text) is has_platform
    assert ("账号 `approved`" in text) is has_platform
    assert ("本场禁止线上平台提交" in text) is not has_platform
    assert ("rsi submit --candidate" in text) is has_platform
    for stale in ("合成验收", "1 GiB", "90 秒", "enable_platform", "legacy-account", "Competition Rules"):
        assert stale not in text

    pi = Pi("gpt-6.2-astra", "openai-responses", 272000, 16384, subagent_model="gpt-6.2-sol")
    pi.configure(tmp_path, text, goal_text="读取 /home/zengzhitao/.local/state 后运行。", rules_summary=legacy_rules)
    sol = (tmp_path / "agents/sol-worker.md").read_text(encoding="utf-8")
    for private in ("zhitaoz", "/home/zengzhitao/.local/state", "kaggle-pool"):
        assert private not in text and private not in sol
    for fragment in ("…", "...", "producing", "Live Kaggle submissions use"):
        assert fragment not in sol
    assert "隐藏真值" in sol and "逐篇独立推理" in sol and "禁止在评测样本上训练" in sol
    card = sol.split("---", 2)[2].split("\n\n工作区")[0].strip()
    assert len(card) <= 400


def test_max_concurrent_subagents_profile_cli_and_resume_compat(tmp_path):
    _, args_default = gen2_run.parse_and_validate_args(["--task", "kaggle", "--mode", "replay"])
    assert args_default.max_concurrent_subagents == DEFAULT_MAX_CONCURRENT_SUBAGENTS == 6

    _, args_custom = gen2_run.parse_and_validate_args([
        "--task", "kaggle", "--mode", "replay", "--max-concurrent-subagents", "4",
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
    assert "PERMANENT_NON_RETRYABLE_RE" in sub_src
    assert "slotHeld" in sub_src
    assert "roundToolCalls" in sub_src

    hc_src = Path(HEADLESS_COMPACTION_EXTENSION).read_text(encoding="utf-8")
    assert "MAX_SNAPSHOT_CHARS = 2000" in hc_src
    assert "MAX_COMBINED_SUMMARY_CHARS = 8000" in hc_src
    assert "MAX_EXCERPT_BYTES = 1200" in hc_src
    assert "computeCompactionBudget" in hc_src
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


# ---------------------------------------------------------------------------
# S1: Never mutate published TREE_NEXT.md from current-round platform receipts
# ---------------------------------------------------------------------------

def test_s1_tree_next_is_strictly_readonly_mount_never_written_back(tmp_path):
    from integrations.gen2_thin.board import write_late_scores
    from integrations.gen2_thin.platform import Submissions

    tree_next = tmp_path / "TREE_NEXT.md"
    original_bytes = "# 历史技术记忆\n\n- 上轮已封箱发布树。\n".encode("utf-8")
    tree_next.write_bytes(original_bytes)

    # 1. Direct write_late_scores must be a strict no-op on TREE_NEXT.md
    written = write_late_scores(
        tree_next,
        "run-1",
        {"e1": {"public_lb_verified": {"ref": "r1", "score": 0.912}}},
        "auc",
    )
    assert written == 0
    assert tree_next.read_bytes() == original_bytes

    # 2. Submissions.tick() must not mutate TREE_NEXT.md even when a submission completes
    private_dir = tmp_path / "run-1"
    private_dir.mkdir()
    class _FakeBridge:
        task = SimpleNamespace(metric="auc")
        write_blocked = None
        def tick(self, readonly=False):
            return None
        def submission_status(self):
            return {"items": [{"id": "s1", "status": "complete", "public_score": 0.915}]}
        def public_results(self):
            return {"e1": {"public_lb_verified": {"ref": "r1", "score": 0.915}}}

    subs = Submissions(
        private_dir,
        SimpleNamespace(),
        time.time() + 1800,
        time.time() + 3600,
        bridge=_FakeBridge(),
        tree=tree_next,
    )
    subs.tick()
    assert tree_next.read_bytes() == original_bytes

    # 3. resolve_launch_controls disables effective_tree_writeback for TREE_NEXT.md
    args = SimpleNamespace(
        tree=str(tree_next),
        tree_writeback=str(tree_next),
        no_tree_writeback=False,
        resume=False,
        run_dir=None,
        dev_brief=None,
        mode="live",
        enable_platform=False,
        search_env=None,
        max_web_searches=0,
        l2_enabled=False,
        l3_enabled=False,
        submit_accounts=[],
        allow_main_account_explicit_ack=False,
    )
    controls = gen2_run.resolve_launch_controls(args)
    assert controls["startpoint"]["tree_path"] == str(tree_next.resolve())
    assert controls["effective_tree_writeback"] is None


# ---------------------------------------------------------------------------
# S5: Legacy JUDGE.json without enable_platform resumes cleanly when default None
# ---------------------------------------------------------------------------

def test_s5_legacy_judge_json_resume_compat_for_enable_platform_none():
    cur_none = {"task": "kaggle", "kaggle": {"competition": "q", "enable_platform": None, "metric": "m"}}
    legacy_missing = {"task": "kaggle", "kaggle": {"competition": "q", "metric": "m"}}
    assert gen2_run._normalize_judge_config_for_resume(cur_none) == gen2_run._normalize_judge_config_for_resume(legacy_missing)

    # Explicit False / True are preserved and never collapsed to None/missing
    explicit_false = {"task": "kaggle", "kaggle": {"competition": "q", "enable_platform": False, "metric": "m"}}
    explicit_true = {"task": "kaggle", "kaggle": {"competition": "q", "enable_platform": True, "metric": "m"}}
    assert gen2_run._normalize_judge_config_for_resume(explicit_false) != gen2_run._normalize_judge_config_for_resume(legacy_missing)
    assert gen2_run._normalize_judge_config_for_resume(explicit_false) != gen2_run._normalize_judge_config_for_resume(explicit_true)


# ---------------------------------------------------------------------------
# S10 & G2 & G6: Real frozen packages redlines, disabled-platform scrub, dynamic alt_max_calls
# ---------------------------------------------------------------------------

def test_s10_g2_real_frozen_rules_redlines_and_disabled_platform_scrub():
    cn_enveda = (
        "# 规则\n"
        "- 一般要求：不要在工作目录中存放超大临时缓存文件，也不要把临时中间产物打包进最终交付压缩包里，"
        "保持脚本可复现且在单卡显存和时限内稳定完成全部推理步骤，不要依赖外网下载额外权重。\n"
        "- 严格遵守 Zero NIST 红线，禁止使用任何 NIST 数据集或衍生表。\n"
        "- 也禁止使用 零 NIST 之外的未授权闭源库。\n"
    )
    cn_card = build_subagent_short_card(goal_text="优化 Enveda 分子识别。", rules_summary=cn_enveda)
    assert len(cn_card) <= 400
    assert "Zero NIST" in cn_card and "禁止使用 NIST" in cn_card

    tasks_root = Path("/home/zengzhitao/.local/state/gen2-tasks")
    ntl_rules_file = tasks_root / "ntl-sota730-r1" / "rules.md"
    enveda_rules_file = tasks_root / "enveda-mqc-10p-v2" / "rules.md"
    quantum_rules_file = tasks_root / "quantum-r17" / "rules.md"

    if ntl_rules_file.is_file():
        ntl_rules = ntl_rules_file.read_text(encoding="utf-8")
        ntl_card = build_subagent_short_card(goal_text=ntl_rules, rules_summary=ntl_rules)
        assert len(ntl_card) <= 400
        assert "评测隔离" in ntl_card
        assert "逐篇独立推理" in ntl_card
        assert "隐藏真值" in ntl_card
        ntl_open = opening(
            rules=ntl_rules, deadline=1800000000.0, has_tree=True, has_platform=False,
            artifact="candidate", entry="run.ipynb", eval_needs_oof=True, eval_needs_test_pred=True,
        )
        assert "rsi submit" not in ntl_open
        assert "本场禁止线上平台提交" in ntl_open

    if enveda_rules_file.is_file():
        env_rules = enveda_rules_file.read_text(encoding="utf-8")
        env_card = build_subagent_short_card(goal_text=env_rules, rules_summary=env_rules)
        assert len(env_card) <= 400
        assert "Zero NIST" in env_card
        assert "隐藏真值" in env_card

    if quantum_rules_file.is_file():
        q_rules = quantum_rules_file.read_text(encoding="utf-8")
        q_card = build_subagent_short_card(goal_text=q_rules, rules_summary=q_rules)
        assert len(q_card) <= 400
        assert "PASS" in q_card and "相位误差为零" in q_card
        q_open = opening(
            rules=q_rules, deadline=1800000000.0, has_tree=True, has_platform=False,
            artifact="candidate", entry="submission.zip", eval_needs_oof=False, eval_needs_test_pred=False,
        )
        assert "rsi submit" not in q_open
        assert "本场禁止线上平台提交" in q_open


def test_g6_alt_worker_max_calls_rendered_dynamically(tmp_path):
    op = opening(
        rules="# 规则", deadline=1800000000.0, has_tree=False, has_platform=False,
        artifact="candidate", entry="run.py",
        alt_worker_info=("alt-worker", "claude-fable-5-2", 5),
    )
    assert "限 5 次" in op and "限 3 次" not in op

    pi = Pi(
        model="gpt-6.2-astra", api="openai-responses", context_window=272000, max_output_tokens=16384,
        subagent_model="phanrouter-PR-O-6.2-sol",
        alt_worker_model="claude-fable-5-2", alt_worker_api="anthropic-messages", alt_worker_max_calls=5,
    )
    pub = tmp_path / "pub"
    pub.mkdir()
    pi.configure(pub, op, goal_text=DEFAULT_GOAL_TEXT, rules_summary="Zero NIST.")
    alt_md = (pub / "agents/alt-worker.md").read_text(encoding="utf-8")
    assert "单场硬上限 5 次" in alt_md and "单场硬上限 3 次" not in alt_md


# ---------------------------------------------------------------------------
# S6, S7, G3: Real Pi 1.8.0 jiti execution tests (async-subagent & headless-compaction)
# ---------------------------------------------------------------------------

_PI_NODE_24 = Path("/mnt/zt/disk4/runtimes/node-v24.21.0/bin/node")
_PI_ROOT = Path("/mnt/zt/disk4/runtimes/pi-1.8.0")


@pytest.mark.skipif(not (_PI_NODE_24.is_file() and (_PI_ROOT / "node_modules/jiti").is_dir()), reason="Pi 1.8.0 runtime not installed")
def test_s6_s7_real_jiti_async_subagent_slot_lifecycle_and_error_classification(tmp_path):
    scenario_file = tmp_path / "scenario.txt"
    pid_log = tmp_path / "pids.jsonl"

    # Set up minimal Pi agent/work dirs
    agent_dir = tmp_path / "agent"
    (agent_dir / "agents").mkdir(parents=True)
    (agent_dir / "agents" / "sol-worker.md").write_text(
        "---\nname: sol-worker\ndescription: worker\nmodel: sol-model\n---\nWork.\n",
        encoding="utf-8",
    )
    valid_models = json.dumps({
        "providers": {
            "gen2": {
                "baseUrl": "http://127.0.0.1:1/v1",
                "apiKey": "k",
                "models": [{"id": "sol-model", "api": "openai-responses"}],
            }
        }
    })
    (agent_dir / "models.json").write_text(valid_models, encoding="utf-8")
    work_dir = tmp_path / "work"
    work_dir.mkdir()

    # Single self-contained driver: when invoked by async-subagent.ts via process.argv[1] with `--mode`,
    # acts as the controlled fake Pi child process; otherwise runs the parent extension assertions.
    driver = tmp_path / "driver.cjs"
    driver.write_text(
        f"""
const fs = require("node:fs");
if (process.argv.includes("--mode")) {{
  const scenario = fs.readFileSync({json.dumps(str(scenario_file))}, "utf-8").trim();
  fs.appendFileSync({json.dumps(str(pid_log))}, JSON.stringify({{ pid: process.pid, scenario, event: "start", ts: Date.now() }}) + "\\n");
  if (scenario === "slow_grace") {{
    process.on("SIGTERM", () => {{
      setTimeout(() => {{
        fs.appendFileSync({json.dumps(str(pid_log))}, JSON.stringify({{ pid: process.pid, scenario, event: "exit_after_term", ts: Date.now() }}) + "\\n");
        process.exit(143);
      }}, 350);
    }});
    setInterval(() => {{}}, 1000);
  }} else if (scenario === "ok_one_tool") {{
    console.log(JSON.stringify({{ type: "tool_execution_start", toolName: "bash" }}));
    console.log(JSON.stringify({{ type: "message_end", message: {{ role: "assistant", content: [{{ type: "text", text: "round 1 done" }}] }} }}));
    process.exit(0);
  }} else if (scenario === "syntax_line_429") {{
    console.error("SyntaxError: invalid syntax at train.py line 429");
    process.exit(1);
  }} else if (scenario === "alt_cap_reached") {{
    console.error("HTTP 429 alt_worker_call_cap_reached: permanent cap exceeded");
    process.exit(1);
  }} else if (scenario === "budget_in_flight_after_tool") {{
    console.log(JSON.stringify({{ type: "tool_execution_start", toolName: "bash" }}));
    console.error("HTTP 429 budget_in_flight: retry later");
    process.exit(1);
  }} else if (scenario === "alt_concurrency_limit") {{
    console.error("HTTP 429 alt_worker_concurrency_limit: busy");
    process.exit(1);
  }} else if (scenario === "upstream_http_429_zero_tools") {{
    console.error("HTTP 429 Too Many Requests: upstream rate limit");
    process.exit(1);
  }} else {{
    console.log(JSON.stringify({{ type: "message_end", message: {{ role: "assistant", content: [{{ type: "text", text: "ok" }}] }} }}));
    process.exit(0);
  }}
  return;
}}

const {{ createJiti }} = require({json.dumps(str(_PI_ROOT / "node_modules/jiti"))});
const jiti = createJiti({json.dumps(str(_PI_ROOT / "package.json"))}, {{
  interopDefault: true,
  alias: {{
    "@earendil-works/pi-coding-agent": {json.dumps(str(_PI_ROOT / "node_modules/@earendil-works/pi-coding-agent/dist/index.js"))},
    "@earendil-works/pi-ai": {json.dumps(str(_PI_ROOT / "node_modules/@earendil-works/pi-ai/dist/index.js"))},
    "typebox": {json.dumps(str(_PI_ROOT / "node_modules/typebox/build/index.mjs"))},
  }},
}});

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
async function waitTerminal(statusTool, jobId, ctx, maxMs = 4000) {{
  const deadline = Date.now() + maxMs;
  while (Date.now() < deadline) {{
    const res = await statusTool.execute("s", {{ job_id: jobId }}, null, null, ctx);
    const d = res.details;
    if (!d.slot_held && d.status !== "running" && !d.terminating) return d;
    await sleep(30);
  }}
  throw new Error("Timed out waiting for job " + jobId);
}}

(async () => {{
  const mod = await jiti.import({json.dumps(str(ASYNC_SUBAGENT_EXTENSION))});
  const fn = mod.default || mod;
  const tools = {{}};
  const api = {{
    registerTool: (t) => {{ tools[t.name] = t; }},
    on: () => {{}},
    events: {{ on: () => {{}}, emit: () => {{}} }},
    sendMessage: () => {{}},
  }};
  fn(api);
  const ctx = {{ cwd: {json.dumps(str(work_dir))} }};
  const setScenario = (s) => fs.writeFileSync({json.dumps(str(scenario_file))}, s, "utf-8");

  // 1a. S6: stop while child is in SIGTERM grace period -> slot MUST remain held until child closes
  setScenario("slow_grace");
  const r1 = await tools.subagent_start.execute("c1", {{ agent: "sol-worker", task: "hold" }}, null, null, ctx);
  const j1 = r1.details.job_id;
  await sleep(120);
  const stopRes = await tools.subagent_stop.execute("c2", {{ job_id: j1 }}, null, null, ctx);
  const overlapRes = await tools.subagent_start.execute("c3", {{ agent: "sol-worker", task: "overlap" }}, null, null, ctx);
  const j1Final = await waitTerminal(tools.subagent_status, j1, ctx);
  setScenario("ok");
  const afterCloseRes = await tools.subagent_start.execute("c4", {{ agent: "sol-worker", task: "after" }}, null, null, ctx);
  const jAfter = await waitTerminal(tools.subagent_status, afterCloseRes.details.job_id, ctx);

  // 1b. S6: timeout while child is in SIGTERM grace period -> slot MUST remain held until child closes
  setScenario("slow_grace");
  const rTo = await tools.subagent_start.execute("c4b", {{ agent: "sol-worker", task: "to", timeout_sec: 0.25 }}, null, null, ctx);
  await sleep(320); // timer fired, child still inside 350ms grace window
  const toOverlap = await tools.subagent_start.execute("c4c", {{ agent: "sol-worker", task: "to-overlap" }}, null, null, ctx);
  const jToFinal = await waitTerminal(tools.subagent_status, rTo.details.job_id, ctx);

  // 2. S6: sync launch failure (corrupted models.json) must roll back slotHeld=false
  fs.writeFileSync({json.dumps(str(agent_dir / "models.json"))}, "{{bad json", "utf-8");
  const badRes = await tools.subagent_start.execute("c5", {{ agent: "sol-worker", task: "bad" }}, null, null, ctx);
  fs.writeFileSync({json.dumps(str(agent_dir / "models.json"))}, {json.dumps(valid_models)}, "utf-8");
  setScenario("ok");
  const afterBadRes = await tools.subagent_start.execute("c6", {{ agent: "sol-worker", task: "recover" }}, null, null, ctx);
  const jRecover = await waitTerminal(tools.subagent_status, afterBadRes.details.job_id, ctx);

  // 3. S7: SyntaxError line 429 -> failed (NOT rate_limited_retryable)
  setScenario("syntax_line_429");
  const s429 = await tools.subagent_start.execute("c7", {{ agent: "sol-worker", task: "s429" }}, null, null, ctx);
  const d429 = await waitTerminal(tools.subagent_status, s429.details.job_id, ctx);

  // 4. S7: alt_worker_call_cap_reached -> failed (NOT rate_limited_retryable)
  setScenario("alt_cap_reached");
  const capStart = await tools.subagent_start.execute("c8", {{ agent: "sol-worker", task: "cap" }}, null, null, ctx);
  const dCap = await waitTerminal(tools.subagent_status, capStart.details.job_id, ctx);

  // 5. S7: budget_in_flight (even after tool calls) & alt_worker_concurrency_limit -> rate_limited_retryable
  setScenario("budget_in_flight_after_tool");
  const bifStart = await tools.subagent_start.execute("c9", {{ agent: "sol-worker", task: "bif" }}, null, null, ctx);
  const dBif = await waitTerminal(tools.subagent_status, bifStart.details.job_id, ctx);

  setScenario("alt_concurrency_limit");
  const aclStart = await tools.subagent_start.execute("c10", {{ agent: "sol-worker", task: "acl" }}, null, null, ctx);
  const dAcl = await waitTerminal(tools.subagent_status, aclStart.details.job_id, ctx);

  // 6. S7: Multi-round resume resets round_tool_calls=0 while preserving cumulative tool_calls=1
  setScenario("ok_one_tool");
  const mr1 = await tools.subagent_start.execute("c11", {{ agent: "sol-worker", task: "r1" }}, null, null, ctx);
  const dMr1 = await waitTerminal(tools.subagent_status, mr1.details.job_id, ctx);
  setScenario("upstream_http_429_zero_tools");
  const mr2 = await tools.subagent_send.execute("c12", {{ job_id: mr1.details.job_id, message: "r2" }}, null, null, ctx);
  const dMr2 = await waitTerminal(tools.subagent_status, mr1.details.job_id, ctx);

  console.log(JSON.stringify({{
    stopSlotHeld: stopRes.details.slot_held,
    stopTerminating: stopRes.details.terminating,
    overlapStatus: overlapRes.details.status,
    overlapErrorCode: overlapRes.details.error_code,
    j1FinalStatus: j1Final.status,
    afterCloseStatus: jAfter.status,
    toOverlapStatus: toOverlap.details.status,
    jToFinalStatus: jToFinal.status,
    badStatus: badRes.details.status,
    badSlotHeld: badRes.details.slot_held,
    afterBadStatus: jRecover.status,
    d429Status: d429.status,
    dCapStatus: dCap.status,
    dBifStatus: dBif.status,
    dAclStatus: dAcl.status,
    dMr1ToolCalls: dMr1.tool_calls,
    dMr2Status: dMr2.status,
    dMr2ToolCalls: dMr2.tool_calls,
    dMr2RoundToolCalls: dMr2.round_tool_calls,
  }}));
}})().catch((e) => {{ console.error(e); process.exit(1); }});
""",
        encoding="utf-8",
    )

    env = {
        "PATH": "/usr/bin:/bin",
        "PI_CODING_AGENT_DIR": str(agent_dir),
        "GEN2_SUBAGENT_STATE_DIR": str(tmp_path / "sub_state"),
        "GEN2_MAX_CONCURRENT_SUBAGENTS": "1",
    }
    res = subprocess.run([str(_PI_NODE_24), str(driver)], env=env, capture_output=True, text=True, check=True, timeout=20)
    out = json.loads(res.stdout)
    assert out["stopSlotHeld"] is True
    assert out["stopTerminating"] is True
    assert out["overlapStatus"] == "rate_limited_retryable"
    assert out["overlapErrorCode"] == "max_concurrent_subagents_reached"
    assert out["j1FinalStatus"] == "stopped"
    assert out["afterCloseStatus"] == "completed"
    assert out["toOverlapStatus"] == "rate_limited_retryable"
    assert out["jToFinalStatus"] == "timeout"
    assert out["badStatus"] == "failed" and out["badSlotHeld"] is False
    assert out["afterBadStatus"] == "completed"
    assert out["d429Status"] == "failed"
    assert out["dCapStatus"] == "failed"
    assert out["dBifStatus"] == "rate_limited_retryable"
    assert out["dAclStatus"] == "rate_limited_retryable"
    assert out["dMr1ToolCalls"] == 1
    assert out["dMr2Status"] == "rate_limited_retryable"
    assert out["dMr2ToolCalls"] == 1
    assert out["dMr2RoundToolCalls"] == 0


@pytest.mark.skipif(not (_PI_NODE_24.is_file() and (_PI_ROOT / "node_modules/jiti").is_dir()), reason="Pi 1.8.0 runtime not installed")
def test_g3_real_jiti_headless_compaction_scales_for_low_context_window(tmp_path):
    agent_dir = tmp_path / "agent"
    agent_dir.mkdir()
    (agent_dir / "settings.json").write_text(
        json.dumps({"compaction": {"enabled": True, "reserveTokens": 1024, "keepRecentTokens": 1024}}),
        encoding="utf-8",
    )
    work_dir = tmp_path / "work"
    work_dir.mkdir()
    (work_dir / "NOTES.md").write_text(("实验记录🚀测试内容" * 1200), encoding="utf-8")
    (work_dir / "FALSIFIED.md").write_text(("已证伪方向❌复测失败" * 900), encoding="utf-8")

    driver = tmp_path / "hc_driver.cjs"
    driver.write_text(
        f"""
const {{ createJiti }} = require({json.dumps(str(_PI_ROOT / "node_modules/jiti"))});
const jiti = createJiti({json.dumps(str(_PI_ROOT / "package.json"))}, {{
  interopDefault: true,
  alias: {{
    "@earendil-works/pi-coding-agent": {json.dumps(str(_PI_ROOT / "node_modules/@earendil-works/pi-coding-agent/dist/index.js"))},
    "@earendil-works/pi-ai": {json.dumps(str(_PI_ROOT / "node_modules/@earendil-works/pi-ai/dist/index.js"))},
    "typebox": {json.dumps(str(_PI_ROOT / "node_modules/typebox/build/index.mjs"))},
  }},
}});

(async () => {{
  const mod = await jiti.import({json.dumps(str(HEADLESS_COMPACTION_EXTENSION))});
  const fn = mod.default || mod;
  let handler = null;
  const api = {{
    on: (ev, cb) => {{ if (ev === "session_before_compact") handler = cb; }},
  }};
  fn(api);
  const event = {{
    preparation: {{
      firstKeptEntryId: "entry-1",
      tokensBefore: 3500,
      messagesToSummarize: [{{ role: "user", content: "hello" }}],
      turnPrefixMessages: [],
      fileOps: {{ read: new Set(), written: new Set(), edited: new Set() }},
    }},
    signal: new AbortController().signal,
  }};
  const mkCtx = (contextWindow) => ({{
    cwd: {json.dumps(str(work_dir))},
    model: {{ id: "test-m", contextWindow, maxTokens: 4096 }},
    modelRegistry: {{ getApiKeyAndHeaders: async () => ({{ ok: false }}) }},
  }});
  const lowRes = await handler(event, mkCtx(4096));
  const highRes = await handler(event, mkCtx(272000));
  const lowText = lowRes.compaction.summary;
  const highText = highRes.compaction.summary;
  const hasLoneSurrogate = (s) => /[\\uD800-\\uDBFF](?![\\uDC00-\\uDFFF])|(?:^|[^\\uD800-\\uDBFF])[\\uDC00-\\uDFFF]/.test(s);
  console.log(JSON.stringify({{
    lowChars: Array.from(lowText).length,
    lowBytes: Buffer.byteLength(lowText, "utf-8"),
    lowEstTokens: Math.ceil(lowText.length / 4),
    lowFffd: lowText.includes("\\uFFFD"),
    lowLoneSurrogate: hasLoneSurrogate(lowText),
    highChars: Array.from(highText).length,
    highFffd: highText.includes("\\uFFFD"),
    highLoneSurrogate: hasLoneSurrogate(highText),
  }}));
}})().catch((e) => {{ console.error(e); process.exit(1); }});
""",
        encoding="utf-8",
    )

    env = {"PI_CODING_AGENT_DIR": str(agent_dir), "GEN2_WORK_DIR": str(work_dir)}
    res = subprocess.run([str(_PI_NODE_24), str(driver)], env=env, capture_output=True, text=True, check=True, timeout=15)
    out = json.loads(res.stdout)
    # Available budget on 4096 window with reserve=1024, keepRecent=1024 is 2048 tokens; snapshot must stay well inside it!
    assert out["lowEstTokens"] <= 1600
    assert out["lowChars"] < 2600
    assert out["lowFffd"] is False and out["lowLoneSurrogate"] is False
    # 272k window stays strictly capped at compact MAX_SNAPSHOT_CHARS (<=2000) without corrupting CJK/emoji
    assert out["lowChars"] < out["highChars"] <= 2000
    assert out["highFffd"] is False and out["highLoneSurrogate"] is False
