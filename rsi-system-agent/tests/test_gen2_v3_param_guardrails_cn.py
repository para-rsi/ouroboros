"""Unit tests for v3 parameterized guardrails, concise Chinese OPENING.md, and truncation/compaction fixes."""

from __future__ import annotations

import json
from pathlib import Path
import time
from types import SimpleNamespace

import pytest

from integrations.gen2_ops.kaggle_task import KaggleTask
from integrations.gen2_thin.executor import (
    DEFAULT_GOAL_TEXT,
    HEADLESS_COMPACTION_EXTENSION,
    RESUME,
    Pi,
    build_subagent_short_card,
    opening,
)
from integrations.gen2_thin.profile import DEFAULT_MAX_CONCURRENT_SUBAGENTS, load_profile, validate_resume_policy
from scripts import gen2_run
from tests._gen2_test_helpers import HAS_PI_JITI, jiti_bootstrap_js, run_node_driver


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
    pi.configure(pub, "# Opening\n", write_gm_memo=True, goal_text=DEFAULT_GOAL_TEXT)
    assert not (pub / "GM_MEMO.md").exists()
    sol_md = (pub / "agents/sol-worker.md").read_text(encoding="utf-8")
    alt_md = (pub / "agents/alt-worker.md").read_text(encoding="utf-8")
    assert "description: 通用编码、EDA 与实验执行子代理" in sol_md
    assert "工作区：`/work`、`/scratch`、`/inputs`、`/development`（Host CLI：`rsi`）。" in sol_md
    assert "Workspace:" not in sol_md
    assert "description: Director 专属只读异构子代理" in alt_md
    assert "工作区：`/work`、`/scratch`、`/inputs`、`/development`（只读）。" in alt_md
    assert "选方向、破局构想或关键挑刺" not in alt_md
    assert "盲问" not in alt_md


def test_subagent_short_card_never_injects_single_task_hints():
    # Subagent short card no longer accepts or regex-parses task rules; task rules live verbatim in /inputs/gen2/OPENING.md.
    card = build_subagent_short_card(goal_text="优化通用表格基准。")
    assert len(card) <= 400
    assert "隐藏真值" in card
    assert "/inputs/gen2/OPENING.md" in card
    for single_task_hint in ("Zero NIST", "谱库", "量子交付", "相位误差", "单篇评测", "离线交付"):
        assert single_task_hint not in card

    bounded = build_subagent_short_card(goal_text="优化通用表格基准。", max_chars=80)
    assert len(bounded) <= 80


@pytest.mark.parametrize("has_platform", [False, True])
def test_ntl_locked_rules_render_clean_opening_and_worker_card(tmp_path, has_platform):
    from integrations.gen2_thin.boundary import STATE

    legacy_rules = (
        "# Competition Rules — Name That LLM\n"
        "- Pure single-doc OOT predictions with zero leakage.\n"
        "- Offline Kaggle notebook, producing /kaggle/working/submission.parquet.\n"
        f"- Live Kaggle submissions use approved account only. Main account `zhitaoz`, "
        f"{STATE.parent}, and kaggle-pool credentials are strictly forbidden.\n"
        "- Request live Kaggle submission via `rsi submit --candidate <eval_id>`.\n"
    )
    text = gen2_run.render_run_opening(
        rules=legacy_rules, deadline=1799999999.875, started_at=1799996434,
        has_tree=False, has_platform=has_platform, artifact="candidate", entry="run.ipynb",
        has_dr=True, type_c={"max_kernel_source_bytes": 1_040_000},
        platform_policy=gen2_run._build_platform_policy(has_platform=has_platform, account_order=["approved"]),
    )
    assert "研究截止于 2027-01-15 08:00:00 UTC（研究时长 59 分 26 秒，Unix `1800000000`" in text
    # Original task rules are preserved verbatim (no hardcoded NTL overwrite), with Type C path/account scrub.
    assert "# Competition Rules — Name That LLM" in text
    assert "Pure single-doc OOT predictions with zero leakage." in text
    assert "the private Host state directory" in text
    assert "1,040,000" in text and "RSI_MID_ASSET_ROOT" in text
    assert "`chatgpt_dr` / `gemini_dr` 联网深度调研" in text
    assert "`chatgpt_pro` / `gemini_chat` 独立长思考通道（无历史上下文）。" in text
    assert "勿附旧方案" not in text
    assert "--keep-open" in text and "both" not in text and "instant" not in text
    assert ("MID 已授权" in text) is has_platform
    assert ("账号 `approved`" in text) is has_platform
    assert ("本场禁止线上平台提交" in text) is not has_platform
    assert ("rsi submit --candidate" in text) is has_platform
    assert str(STATE.parent) not in text
    assert "`zhitaoz`" not in text

    pi = Pi("gpt-6.2-astra", "openai-responses", 272000, 16384, subagent_model="gpt-6.2-sol")
    pi.configure(tmp_path, text, goal_text="读取 /home/zengzhitao/.local/state 后运行。")
    sol = (tmp_path / "agents/sol-worker.md").read_text(encoding="utf-8")
    for private in ("zhitaoz", "/home/zengzhitao/.local/state", "kaggle-pool"):
        assert private not in sol
    for fragment in ("…", "...", "producing", "Live Kaggle submissions use", "单篇评测", "Zero NIST", "量子交付"):
        assert fragment not in sol
    assert "隐藏真值" in sol and "/inputs/gen2/OPENING.md" in sol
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
    cn_card = build_subagent_short_card(goal_text="优化 Enveda 分子识别。")
    assert len(cn_card) <= 400
    assert "隐藏真值" in cn_card and "/inputs/gen2/OPENING.md" in cn_card
    assert "Zero NIST" not in cn_card and "禁止使用 NIST" not in cn_card

    synthetic_disabled_rules = (
        "# 规则\n"
        "- 评测隔离：逐篇独立推理，严禁接触隐藏真值。\n"
        "- 可通过 `rsi eval submit` / `rsi submit` 跟踪进度。\n"
        "- Request live Kaggle submission via `rsi submit --candidate <eval_id>`.\n"
    )
    disabled_open = opening(
        rules=synthetic_disabled_rules, deadline=1800000000.0, has_tree=True, has_platform=False,
        artifact="candidate", entry="run.ipynb", eval_needs_oof=True, eval_needs_test_pred=True,
    )
    assert "rsi submit" not in disabled_open
    assert "本场禁止线上平台提交" in disabled_open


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
    pi.configure(pub, op, goal_text=DEFAULT_GOAL_TEXT)
    alt_md = (pub / "agents/alt-worker.md").read_text(encoding="utf-8")
    assert "单场硬上限 5 次" in alt_md and "单场硬上限 3 次" not in alt_md


# ---------------------------------------------------------------------------
# G3: Real Pi 1.8.0 jiti execution test (headless-compaction low context scaling)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not HAS_PI_JITI, reason="Pi 1.8.0 runtime not installed")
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

    source = f"""
{jiti_bootstrap_js()}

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
"""

    out = run_node_driver(
        tmp_path,
        "hc_driver.cjs",
        source,
        extra_env={"PI_CODING_AGENT_DIR": str(agent_dir), "GEN2_WORK_DIR": str(work_dir)},
        timeout=15,
    )
    # Available budget on 4096 window with reserve=1024, keepRecent=1024 is 2048 tokens; snapshot must stay well inside it!
    assert out["lowEstTokens"] <= 1600
    assert out["lowChars"] < 2600
    assert out["lowFffd"] is False and out["lowLoneSurrogate"] is False
    # 272k window stays strictly capped at compact MAX_SNAPSHOT_CHARS (<=2000) without corrupting CJK/emoji
    assert out["lowChars"] < out["highChars"] <= 2000
    assert out["highFffd"] is False and out["highLoneSurrogate"] is False
