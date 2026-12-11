"""Unit tests for v3 Chinese note parsing robustness, G5 additions, and U-Local Chinese/dedup output."""

from __future__ import annotations

import json
from pathlib import Path

from trajectory_ops.note_synthesizer import (
    _clean_deterministic_prose,
    _contains_g5_strategy,
    _extract_pipe_kv_parts,
    _match_all_eval_ids_in_text,
)
from trajectory_ops.rulers import compute_semantic_ruler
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


def test_s9_g5_blocks_ranking_directives_and_preserves_objective_field_mentions() -> None:
    # Must block explicit leading / colon-prefixed and predicate ranking directives (both space and hyphen!)
    assert _contains_g5_strategy("Second choice: train a deeper MLP backbone.")
    assert _contains_g5_strategy("Second-choice: train another model.")
    assert _contains_g5_strategy("Model B is our second-choice option.")
    assert _contains_g5_strategy("首选：先尝试特征交叉分支。")
    assert _contains_g5_strategy("首选: 切换至图神经网络。")
    assert _contains_g5_strategy("- 次选：回退到基线参数。")
    # Must NOT falsely block objective factual field-name references!
    assert _contains_g5_strategy("The input field Second choice is missing.") == []
    assert _contains_g5_strategy("原始日志字段‘首选：’在导入时为空") == []
    assert _contains_g5_strategy("已评测特征交叉分支并在同口径验证集记录了客观偏差。") == []


def test_s5_kaggle_ruler_id_normalizes_enable_platform_none_to_missing() -> None:
    base_judge = {
        "task": "kaggle",
        "kaggle": {
            "competition": "quantum-demo",
            "type": "direct_zip",
            "metric": "cost",
            "direct_zip": {"fold": "all", "seed": 42},
        },
    }
    with_none = {
        "task": "kaggle",
        "kaggle": {**base_judge["kaggle"], "enable_platform": None},
    }
    with_false = {
        "task": "kaggle",
        "kaggle": {**base_judge["kaggle"], "enable_platform": False},
    }
    with_true = {
        "task": "kaggle",
        "kaggle": {**base_judge["kaggle"], "enable_platform": True},
    }
    r_base = compute_semantic_ruler(base_judge)
    r_none = compute_semantic_ruler(with_none)
    r_false = compute_semantic_ruler(with_false)
    r_true = compute_semantic_ruler(with_true)
    assert r_base["ruler_id"] == r_none["ruler_id"]
    assert r_false["ruler_id"] != r_base["ruler_id"]
    assert r_true["ruler_id"] != r_false["ruler_id"]


def test_s8_s9_g4_hanzi_429_boundary_precedence_mixed_heading_and_mount_path(tmp_path: Path) -> None:
    # Prose cleaner MUST NOT mangle `1429 row cases` into `1rate_limited_retryable row cases`
    cleaned_num = _clean_deterministic_prose("Observed 1429 row cases in validation split.")
    assert "rate_limited_retryable" not in cleaned_num
    assert "1rate_limited_retryable" not in cleaned_num

    sr, rid, _t0_eid, best_eid = _make_kaggle_run(tmp_path / "run", "gen2-v3-s8s9-r1")
    falsified_eid = _add_eval_row(sr, rid, sha_hex="7" * 64, state="scored", dev_score=0.48, delivery_ready=True)
    falsified_eid2 = _add_eval_row(sr, rid, sha_hex="6" * 64, state="scored", dev_score=0.45, delivery_ready=True)
    run_dir = tmp_path / "run/runs" / rid
    work_dir = run_dir / "work"
    work_dir.mkdir(parents=True, exist_ok=True)

    (work_dir / "NOTES.md").write_text(
        f"# 实验记录\n\n"
        f"## 冠军\n"
        f"- 当前最佳候选{best_eid}已通过宿主评测。\n",
        encoding="utf-8",
    )
    (work_dir / "FALSIFIED.md").write_text(
        "# 已证伪与待测账本\n\n"
        "## 实验台账\n\n"
        "| 假设 | 状态 | 适用条件 | 证据 |\n"
        "| --- | --- | --- | --- |\n"
        "| 跨层注意力剪枝 | 中断 | 单卡训练 | 触发429 budget_in_flight后退出 |\n"
        f"| 谱归一化正则 | 已证伪 | 全量五折 | 候选{falsified_eid}复测仍回退，此前基础设施故障已修复 |\n"
        "| 缺失字段核查 | 已证伪 | 数据清洗 | The input field Second choice is missing. |\n"
        "| 日志空值核查 | 已证伪 | 导入阶段 | 原始日志字段‘首选：’在导入时为空 |\n"
        "| 非法连字符策略 | 已证伪 | 调度 | Second-choice: train another model. |\n\n"
        "## 已证伪与待测账本\n\n"
        "| 假设 | 状态 | 适用条件 | 证据 |\n"
        "| --- | --- | --- | --- |\n"
        f"| 残差缩放系数 | 已证伪 | 标准五折 | 候选{falsified_eid2}复测仍回退 |\n",
        encoding="utf-8",
    )

    out_dir = tmp_path / "out_s8s9"
    rep = run_u_local(rid, output_dir=out_dir, state_root=sr, tech_memory_mode="deterministic")
    assert rep["status"] == "ok"
    assert rep["g5_verification"]["ok"] is True
    assert rep["tree_g5_verification"]["ok"] is True

    tm = json.loads((out_dir / "TECH_MEMORY.json").read_text(encoding="utf-8"))
    de_hyps = [d["hypothesis_tried"] for d in tm["falsified_dead_ends"]]
    uh_hyps = [u["hypothesis"] for u in tm["unverified_hypotheses"]]
    de_evs = {d["evidence_ref"] for d in tm["falsified_dead_ends"]}
    uh_evs = {u["evidence_ref"] for u in tm["unverified_hypotheses"]}

    # S8.1: Hanzi-touching `触发429 budget_in_flight后退出` MUST land in pending_test, NOT falsified!
    assert any("跨层注意力剪枝" in h for h in uh_hyps)
    assert not any("跨层注意力剪枝" in h for h in de_hyps)

    # S8.2: Host-scored falsified candidate mentioning "此前基础设施故障已修复" MUST stay ONLY in falsified, NEVER also pending!
    assert f"ev:eval/{falsified_eid}" in de_evs
    assert f"ev:eval/{falsified_eid}" not in uh_evs

    # S8.3: Mixed heading `## 已证伪与待测账本` MUST NOT demote explicitly falsified entry into pending!
    assert f"ev:eval/{falsified_eid2}" in de_evs
    assert f"ev:eval/{falsified_eid2}" not in uh_evs

    # S9: Hyphenated `Second-choice:` blocked; objective field-name facts preserved!
    tree_txt = (out_dir / "TREE_NEXT.md").read_text(encoding="utf-8")
    assert "Second-choice" not in tree_txt
    assert not any("非法连字符策略" in h for h in de_hyps + uh_hyps)
    assert any("缺失字段核查" in h for h in de_hyps)
    assert any("日志空值核查" in h for h in de_hyps)

    # G4: Kaggle DEV_BRIEF_NEXT.md references container mount `/inputs/gen2/TREE.md` (not host `TREE_NEXT.md`)
    brief_txt = (out_dir / "DEV_BRIEF_NEXT.md").read_text(encoding="utf-8")
    assert "/inputs/gen2/TREE.md" in brief_txt
    assert "`TREE_NEXT.md`" not in brief_txt


def test_g4_darvin_dev_brief_retains_tech_memory_sections(tmp_path: Path) -> None:
    from trajectory_ops.common import sha256_file
    from trajectory_ops.receipts import recompute_host_artifact_hash
    from trajectory_ops.rulers import canonical_judge_digest, recompute_eval_id

    sr = tmp_path / "state"
    rid = "darvin-obstacle270-g4-test"
    run_dir = tmp_path / "runs" / rid
    work_dir = run_dir / "work"
    work_dir.mkdir(parents=True)
    host_dir = sr / rid / "host"
    host_dir.mkdir(parents=True)

    judge_doc = {
        "task": "darvin",
        "darvin": {
            "slug": "obstacle270",
            "metric": "score",
            "direction": "maximize",
            "is_lower_better": False,
        },
    }
    (sr / rid / "JUDGE.json").write_text(json.dumps(judge_doc), encoding="utf-8")
    jdig = canonical_judge_digest(judge_doc)

    def _emit_cand(name: str, body: bytes, score: float, *, is_t0: bool = False) -> str:
        f = work_dir / name
        f.write_bytes(body)
        ident = {"kind": "file", "entry": name, "sha256": recompute_host_artifact_hash(f), "entry_sha256": sha256_file(f)}
        eid = recompute_eval_id(ident, {}, jdig)
        prom = host_dir / "promoted" / eid / name
        prom.parent.mkdir(parents=True, exist_ok=True)
        prom.write_bytes(body)
        ev = {
            "id": eid, "identity": ident, "prediction_sha": {}, "state": "scored",
            "dev_score": score, "metric": "score", "delivery": {"delivery_ready": True},
        }
        if is_t0:
            ev["is_t0"] = True
        (host_dir / "eval").mkdir(parents=True, exist_ok=True)
        (host_dir / "eval" / f"{eid}.json").write_text(json.dumps(ev), encoding="utf-8")
        return eid

    t0_eid = _emit_cand("t0.py", b"x = 1\n", 0.60, is_t0=True)
    best_eid = _emit_cand("best.py", b"x = 2\n", 0.72)
    bad_eid = _emit_cand("bad.py", b"x = 0\n", 0.52)

    seal_doc = {"sealed_at": 1796800000.0, "refs": [best_eid], "t0_eval_id": t0_eid, "best_eval_id": best_eid}
    res_doc = {"schema": "darvin-result-v1", "seal": seal_doc, "best_eval_id": best_eid}
    for fname, doc in (("SEAL.json", seal_doc), ("RESULT.json", res_doc)):
        (host_dir / fname).write_text(json.dumps(doc), encoding="utf-8")
        (run_dir / fname).write_text(json.dumps(doc), encoding="utf-8")
    (sr / rid / "RUN.json").write_text(
        json.dumps({
            "run_id": rid, "run_path": str(run_dir), "phase": "sealed",
            "writer_exited_at": 1796800000.0, "box_stopped": True, "direction": 1,
            "t0": {"id": t0_eid, "dev_score": 0.60, "identity": {}},
        }),
        encoding="utf-8",
    )
    (work_dir / "FALSIFIED.md").write_text(
        f"# 已证伪\n\n| 假设 | 状态 | 适用条件 | 证据 |\n| --- | --- | --- | --- |\n| 固定阈值滤波 | 已证伪 | 离线评测 | 候选{bad_eid}分数下降 |\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / "out_darvin"
    rep = run_u_local(rid, output_dir=out_dir, state_root=sr, tech_memory_mode="deterministic")
    assert rep["status"] in ("ok", "degraded"), rep
    brief_txt = (out_dir / "DEV_BRIEF_NEXT.md").read_text(encoding="utf-8")
    assert "## 累计已证伪死路" in brief_txt
    assert "固定阈值滤波" in brief_txt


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

    assert brief_txt.startswith("# 上轮宿主机权威结算单\n\n附加交接事实，不覆盖任务包 `DEV_BRIEF.md`。")
    assert "## 锚点与标尺身份" in brief_txt
    assert "## 技术记忆索引" in brief_txt
    # Technical memory sections MUST NOT be duplicated into DEV_BRIEF_NEXT.md
    assert "## 客观技术改动" not in brief_txt
    assert "## 累计已证伪死路" not in brief_txt
    assert "## 待测 / 未验证假设（无序客观清单）" not in brief_txt
    # ASCII keys & table headers remain intact
    assert "| eval_id | state | dev_score | delta_vs_t0 | delivery_ready | provenance_run_id |" in brief_txt
    assert "t0_dev_score:" in brief_txt
