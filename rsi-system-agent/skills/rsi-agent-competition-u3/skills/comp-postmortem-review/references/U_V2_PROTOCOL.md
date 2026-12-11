# U v2 复盘与科学自进化操作协议（Protocol & Templates）

本协议将业界四项实证原则落地到我们的多赛题 RSI 复盘流程：
1. **DGM / SICA / METR 职责分离**：写手（`U` Agent）在 L1/L2 隔离分支内享有高自主动手权；当轮及历史裁判与门禁（`tcb_gate.py`、当前/历史 `score_dev.py`、`delivery_validate.py`）永远外置在不可变 L3 冻结主干（严禁原地修改）；面向**下一轮**的本地评分尺度升级以独立新路径提案（`score_dev_vNext.py` + `EVAL_UPGRADE_SPEC.md`）走 L2/L4 人工审阅晋升。
2. **AlphaEvolve / ShinkaEvolve / GEPA 多生态位（QD）档案**：跨轮交接不只传递标量第 1 名，而是保留 2–3 个机理正交、误差互补的踏脚石种子，并用新颖性拒绝避免重复刷同质微调。
3. **竞争解释与可证伪实验**。进入下一轮的重点假说需有可观测预测、替代解释和最小完整实验。探针时长按实际加载、编译、训练与验证成本估算，廉价前提检查后再安排有判别力的完整实验。
4. **ACE 增量 Playbook + ExpeL 单层反思上限**：记忆按 `ADD / REFINE / DEPRECATE` 卡片增量维护，严禁整篇重写导致 Context Collapse；反思深度封顶 1 层，并记录带适用边界的负结果。

---

## 一、运行中轻量巡检（Online Watchdog，零 LLM）

```bash
python3 /mnt/disk1/zengzhitao/rsi-lab/rsi-system-agent/integrations/kaggle-auto/u_sys.py watch \
  --runs <run_dir_1> <run_dir_2> ... \
  --sched-files <shared-gpu16-sched.json> <shared-gpu03-sched.json> ... \
  --out-dir <out_dir>
```

触发 **RED** 告警立刻介入（不等 6 小时结束）：
- GPU 调度异常（`FileExistsError`、`queued_workspace_busy`、`queued_no_card`、僵死 `active: true` 租约）；
- 远端 GPU 静默秒退（`remote-gpu.jsonl` 在 `<5s` 内变为 `ActiveState=inactive` + 空 stdout/stderr）；
- 分配了 GPU 预算但运行 >25 分钟仍 `gpu_used == 0s`；
- `director.stderr.log > 0 B` 或 `status in (failed, error)`。

---

## 二、赛后 5 步波次复盘编排（Multi-Competition Wave）

### Step 1：生成波次压缩证据包（零 LLM）
```bash
python3 /mnt/disk1/zengzhitao/rsi-lab/rsi-system-agent/integrations/kaggle-auto/u_sys.py wave-pack \
  --runs <run_dir_1> ... <run_dir_N> \
  --sched-files <sched_1> ... \
  --update-record /mnt/disk1/zengzhitao/rsi-lab/rsi-system-agent/skills/rsi-agent-competition-u2/UPDATE_RECORD.json \
  --out-dir <wave_postmortem_dir>
```
产出物：
- `WAVE_BRIEF.md`（每赛 1 页全景摘要）
- `DIAGNOSIS.json` / `DIAGNOSIS.md`（`F-01..F-19` 系统根因）
- `CV_LB_CALIBRATION.json` / `CV_LB_CALIBRATION.md`（CV↔真 LB 对照与方向反转标记）
- `ACCOUNT_SYNC_TODO.md`（小号超越主号/基线的待补交清单）
- `U2_AUDIT.json` / `U2_AUDIT.md`（前轮规则达成率 + `prior-art`/`deep_research` 投入产出比）

### Step 2：并行只读分赛深挖子 Agent（CaMeL 读写分离）
- 每个重点赛题派 1 个**只读子 Agent**（`EnableWriteTools: false` 或严格限仅写单赛诊断卡），输入 `WAVE_BRIEF.md` 中对应赛题片段 + 该赛 `run/` 目录；
- **必做 3 件事**：
  1. **核对实际基线和运行链**。读取 `CONFIG`、`STATE`、Host 回执、原始产物及关键源码，确认基线实际启用的机制、依赖与数据范围。区分公开分数标记、同协议基线回放、当前候选成绩和最终交付身份，记录实际代码父本。新版公开方案的收益注明来源。
  2. **用残差区分原因**。在同协议下比较强基线和候选的赢、输、共同失败切片。将观察、原因解释、尚未执行的方案分别写清。优先检查会改变资源投入的原因，包括信息或召回损失、表示/搜索空间限制、验证失真、实现未生效和执行/交付阻塞。需要公开资料时围绕当前未决原因定向读取。
  3. **复查研究线的命运**。核查每条重要负结论所绑定的版本、表示、搜索邻域、数据和预算。检查有价值的中间产物是否得到后续实验，及最后的收益来自哪项已实施改动。对未完成、混杂和证据不足的结果保留不确定性；数学上界写明证明范围。
- **只读输出与双层限长**。完整诊断卡写到本次复盘目录（保留精确文件、行号、候选身份与全部证据链接），原 run 严禁修改；进入下一轮 Director / `GOAL.md` 上下文的交接摘要每赛压至 **`≤2 KB`**，避免长诊断卡撑爆上下文。

### Step 3：主 `U` Agent 科学综合、红蓝证伪与四轨落盘
主 `U` Agent 消费 Step 1 证据包 + Step 2 全部单赛解剖卡，在 L1（及按需 L2）隔离 worktree 内完成：

1. **形成能改变下一步的瓶颈判断**。
   - 指出最关键的观测及源码依据，说明它限制的是哪个切片或哪一步，并核查基线是否已经包含拟议机制。
   - 写出仍成立的竞争解释，说明最小完整实验会产生哪些不同观测。记录实际成本依据和实验结束条件。
   - 只有在测试覆盖范围内得到反例或完备证明时关闭相应假说。把旧经验中的时间门槛、统计阈值和禁区同本次证据对照，必要时提出带条件的修订。
   - 新假说写成待检验预测。通过审阅后仍记录其未验证范围。
2. **轨 A（工程 PR）**：针对 `F-01..F-19` 中高优先级根因，在隔离 worktree 直接修代码 + 补回归单测（必须证明修前失败、修后通过）。
3. **轨 B（每赛 `Next-Round Brief`）**：
   - 保留当前可交付基线，并为有切片优势、互补错误、新信息、可测机制响应或明确可修复阻塞的路线保留源码、缓存、checkpoint 和已有对照。
   - 每条优先路线给出续投理由、可复用产物路径、下一次完整实验、时间/算力估算依据和复查点。复查时根据目标切片、机制是否生效、运行成本和可交付净增益决定继续、转向或停止。
   - 暂时落后的原型依据上述中间证据决定投入。只有方法名称新颖而缺少可测信号的路线，先给能改变判断的有限探针；已有完整反例且前提未变的路线可以结束。
   - 配对置信区间和显著性反映不确定性。区间跨零时记录收益待确认，探索性校准可在授权额度内按信息价值安排。最终选版继续遵循真实评价和交付合同。
   - 负结果写出适用范围、已消耗成本以及什么新证据允许重开。单赛经验保留在单赛交接包，跨赛规则按下面的准入条件提炼。
4. **轨 C（跨赛 `P` / `M` 增量演化）**：
   - 仅当同一机理/问题重塑规律在 **≥2 个不同模态赛题**（且尽量有跨模态 Holdout 支撑）复现时才准入；
   - 对 `memory/competition/INDEX.md` 执行 ACE 增量操作（`ADD` / `REFINE` / `DEPRECATE` 卡片），附带 `condition`、`evidence_runs`、`retire_if`，总长 `< 15 KB`；
   - 若修改 `P`（`< 3 KB`），必须连同 `UPDATE_RECORD.json`（含 `target_metrics` 与回滚阈值）与 Reject List 一并落盘。
5. **轨 D（每轮默认必做 · 本地评分尺度校准 `Eval Calibration Gate`）**：
   - 针对本波次全部非精确 Type A（即 Type B/C）赛题，逐赛对照 `CV_LB_CALIBRATION.md`、最新 `DISCUSSIONS_BRIEF.md`（主办方对测试集分布/切分/泄漏/指标细节的澄清）以及历史实榜回执，必须输出显式裁决之一：
     - **`KEEP`**：本地 CV 与真 LB 方向一致且误差/偏移可控，保留当前 `score_dev.py`；
     - **`CALIBRATE_FIRST`**：本轮尚无有效真 LB 对照点，下一轮须优先完成早期 MID 校准或针对讨论区线索先查切分泄漏；
     - **`UPGRADE_EVAL`**：实测出现 CV↔LB 方向反转、本地涨而真 LB 跌/持平、明显域偏移（跨受试者/跨站点/跨时间/跨分布）或指标实现失配。
   - 凡判为 **`UPGRADE_EVAL`** 的赛题，严禁原地覆盖当前/历史 `score_dev.py`，必须在独立新路径产出 **`score_dev_vNext.py` + `EVAL_UPGRADE_SPEC.md`**（写清改动依据、数据/切分对齐方式、泄漏防护），并用本轮已出真实公榜分的候选完成**新旧双尺离线排序对比**与正/负冒烟验证；经 L4 人工审阅后，下一轮先用新尺子重评 `T0` 建立同尺新基线再启用（新旧尺子分数严禁直接相减）。

### Step 4：外部不可变 L3 门禁与历史决策点盲测回放
工程实现变更执行下面的 `tcb_gate.py verify`。仅修改 U 文本时，检查结构和引用，并按新版协议复盘真实案例。若产出轨 C 的 `P` / `M` 增量更新，必须额外用 `u_sys.py replay-decision-case` 在冻结历史转折点基准（无文件系统访问的纯 Prompt 盲测）上做同上下文 A/B 回放，核验 `skeleton_identical=true`、`leakage_free=true` 以及在未见转折点上的行为改善。

```bash
python3 /mnt/disk1/zengzhitao/rsi-lab/rsi-system-agent/integrations/kaggle-auto/u_sys.py replay-decision-case \
  --case-dir <decision_case_dir> \
  --cand-p <candidate_P_path> \
  --cand-m <candidate_M_path> \
  --out-dir <replay_out_dir>
```

此次复盘对两项能力的判断直接落到具体结果：

- 瓶颈诊断是否纠正了错误前提、找到了可区分的原因，并改变了下一步实验。
- 潜力路线是否有具体证据、可复用产物和完整续投窗口，同时具备可执行的停止条件。
- 用原摘要和一手证据逐项核对修正内容，保留尚未解决的项。回顾性复盘的改进记为诊断与交接改进；决策点盲测回放验证策略传导；后继比赛的分数和成本继续提供研究效果证据。

**永远使用冻结主干的 `tcb_gate.py`，禁止调用候选分支内的门禁脚本：**
```bash
python3 <trusted_frozen_agent>/integrations/kaggle-auto/tcb_gate.py verify \
  --worktree <candidate_worktree> \
  --base-ref <base_commit> \
  --venv-python /mnt/disk1/zengzhitao/rsi-lab/rsi-system-agent/.venv/bin/python \
  --scope agent_l1 \
  --out-dir <verify_out_dir>
```
Host 运维补丁必须走单独 worktree 并显式传 `--scope host_ops_l2`。

### Step 5：人类终审与晋升（L4）
人审阅 `PR_REVIEW_BUNDLE.md`、`ACCOUNT_SYNC_TODO.md` 与 `Next-Round Brief`，确认无误后手动执行 `tcb_gate.py promote --apply`（L2 补丁须额外附 `--confirm-l2-review`）。
