"""Unit tests for v3 Chinese note parsing robustness, G5 additions, and U-Local Chinese/dedup output."""

from __future__ import annotations

import json
from pathlib import Path

from trajectory_ops.note_synthesizer import (
    _contains_g5_strategy,
    _extract_pipe_kv_parts,
    _match_all_eval_ids_in_text,
)
from trajectory_ops.u_local import run_u_local
from tests.test_skills2_v012_compat import _add_eval_row, _make_kaggle_run


def test_eval_id_binding_adjacent_to_hanzi_and_fullwidth_pipe_parsing() -> None:
    eid_a = "e-" + "a" * 64
    eid_b = "e-" + "1234567890abcdef" + "0" * 48
    rows = {eid_a: {"eval_id": eid_a}, eid_b: {"eval_id": eid_b}}

    # Hanzi immediately before & after full and short eval IDs must still bind cleanly
    text = f"候选{eid_a}提升明显，且短编号{eid_b[:14]}复测通过，不误匹配pre-{eid_a}。"
    matched = _match_all_eval_ids_in_text(text, rows)
    assert eid_a in matched and eid_b in matched

    # Fullwidth pipe `｜` splits bullet KV identically to ASCII `|`
    kv = _extract_pipe_kv_parts("- [等待复测] 多尺度残差融合 ｜ 适用条件：全量训练 ｜ 证据：本地 429 budget_in_flight 零工具早退")
    assert kv["status"] == "等待复测"
    assert "多尺度残差融合" in kv["hypothesis"]
    assert "全量训练" in kv["conditions"]
    assert "429 budget_in_flight" in kv["evidence"]


def test_g5_blocks_second_choice_and_cn_shouxuan_colon() -> None:
    assert _contains_g5_strategy("Second choice: train a deeper MLP backbone.")
    assert _contains_g5_strategy("首选：先尝试特征交叉分支。")
    assert _contains_g5_strategy("首选: 切换至图神经网络。")
    assert _contains_g5_strategy("次选：回退到基线参数。")
    # Objective factual Chinese without directive remains clean
    assert _contains_g5_strategy("已评测特征交叉分支并在同口径验证集记录了客观偏差。") == []


def test_pending_429_infra_fullwidth_table_cn_champion_and_ulocal_dedup_cn(tmp_path: Path) -> None:
    sr, rid, _t0_eid, best_eid = _make_kaggle_run(tmp_path / "run", "gen2-v3-cn-r1")
    falsified_eid = _add_eval_row(sr, rid, sha_hex="8" * 64, state="scored", dev_score=0.50, delivery_ready=True)
    run_dir = tmp_path / "run/runs" / rid
    work_dir = run_dir / "work"
    work_dir.mkdir(parents=True, exist_ok=True)

    # NOTES.md with Chinese `## 冠军` protected heading + Hanzi-adjacent eval ID + 429/infra notes
    (work_dir / "NOTES.md").write_text(
        f"# 实验记录\n\n"
        f"## 冠军\n"
        f"- 当前最佳候选{best_eid}已通过宿主评测；先前子方案曾退化但不影响当前冠军。\n\n"
        f"## 并行子代理实验\n"
        f"- 方案A触发本地 429 budget_in_flight 零工具早退，属于基础设施故障，等待复测。\n"
        f"- 候选{falsified_eid}在同口径评测下分数回退。\n",
        encoding="utf-8",
    )

    # FALSIFIED.md with fullwidth pipe table + 等待复测 + 429 budget_in_flight + 基础设施故障 + true falsified entry
    (work_dir / "FALSIFIED.md").write_text(
        "# 已证伪与待测账本\n\n"
        "｜ 假设 ｜ 状态 ｜ 适用条件 ｜ 证据 ｜\n"
        "｜ --- ｜ --- ｜ --- ｜ --- ｜\n"
        "｜ 图注意力残差块 ｜ 等待复测 ｜ 单卡训练 ｜ 子代理触发 429 budget_in_flight 零工具早退 ｜\n"
        "｜ 多分辨率卷积头 ｜ 基础设施故障 ｜ 跨机借卡 ｜ 节点网络抖动导致中断未出分 ｜\n"
        f"｜ 线性截断校准 ｜ 已证伪 ｜ 标准五折 ｜ 候选{falsified_eid}分数低于基线 ｜\n",
        encoding="utf-8",
    )

    out_dir = tmp_path / "out_v3"
    rep = run_u_local(rid, output_dir=out_dir, state_root=sr, tech_memory_mode="deterministic")
    assert rep["status"] == "ok"
    assert rep["g5_verification"]["ok"] is True
    assert rep["g5_verification"]["strategy_hit_count"] == 0
    assert rep["g5_verification"]["unverified_number_count"] == 0
    assert rep["tree_g5_verification"]["ok"] is True

    tm = json.loads((out_dir / "TECH_MEMORY.json").read_text(encoding="utf-8"))
    de_hyps = [d["hypothesis_tried"] for d in tm["falsified_dead_ends"]]
    uh_hyps = [u["hypothesis"] for u in tm["unverified_hypotheses"]]

    # 1. `等待复测` / `429 budget_in_flight` / `基础设施故障` MUST land in pending_test (unverified_hypotheses), NEVER falsified!
    assert any("图注意力残差块" in h for h in uh_hyps)
    assert any("多分辨率卷积头" in h for h in uh_hyps)
    assert not any("图注意力残差块" in h for h in de_hyps)
    assert not any("多分辨率卷积头" in h for h in de_hyps)

    # 2. Chinese `## 冠军` protected heading prevents best_eid from entering falsified_dead_ends
    assert not any(best_eid in d["hypothesis_tried"] or best_eid in d["objective_failure_reason"] for d in tm["falsified_dead_ends"])
    assert not any(d["evidence_ref"] == f"ev:eval/{best_eid}" for d in tm["falsified_dead_ends"])

    # 3. True falsified entry with Hanzi-adjacent eval ID bound cleanly to falsified_eid
    assert any(d["evidence_ref"] == f"ev:eval/{falsified_eid}" for d in tm["falsified_dead_ends"])

    # 4. TREE_NEXT.md & DEV_BRIEF_NEXT.md rendered in concise objective Chinese WITHOUT duplicating tech memory
    tree_txt = (out_dir / "TREE_NEXT.md").read_text(encoding="utf-8")
    brief_txt = (out_dir / "DEV_BRIEF_NEXT.md").read_text(encoding="utf-8")

    assert "# TREE_NEXT（" in tree_txt
    assert "## 已验证节点" in tree_txt
    assert "## 客观技术改动" in tree_txt
    assert "## 累计已证伪死路" in tree_txt
    assert "## 待测 / 未验证假设（无序客观清单）" in tree_txt

    assert "# DEV_BRIEF_NEXT（宿主客观事实简报）" in brief_txt
    assert "## 锚点与标尺身份" in brief_txt
    assert "## 技术记忆索引" in brief_txt
    # Technical memory sections MUST NOT be duplicated into DEV_BRIEF_NEXT.md
    assert "## 客观技术改动" not in brief_txt
    assert "## 累计已证伪死路" not in brief_txt
    assert "## 待测 / 未验证假设（无序客观清单）" not in brief_txt
    # ASCII keys & table headers remain intact
    assert "| eval_id | state | dev_score | delta_vs_t0 | delivery_ready | provenance_run_id |" in brief_txt
    assert "t0_dev_score:" in brief_txt
