# U v2 复盘与科学自进化操作协议（Protocol & Templates）

本协议将业界四项实证原则落地到我们的多赛题 RSI 复盘流程：
1. **DGM / SICA / METR 职责分离**：写手（`U` Agent）在 L1/L2 隔离分支内享有高自主动手权；裁判与门禁（`tcb_gate.py`、`score_dev.py`、`delivery_validate.py`）永远外置在不可变 L3 冻结主干。
2. **AlphaEvolve / ShinkaEvolve / GEPA 多生态位（QD）档案**：跨轮交接不只传递标量第 1 名，而是保留 2–3 个机理正交、误差互补的踏脚石种子，并用新颖性拒绝避免重复刷同质微调。
3. **Google AI Co-Scientist 红蓝对抗证伪**：任何进入下一轮的科学假说与跨赛规则必须先过反方审讯（可证伪预测 + ≤10 分钟低成本否证探针 + 替代解释排查）。
4. **ACE 增量 Playbook + ExpeL 单层反思上限**：记忆按 `ADD / REFINE / DEPRECATE` 卡片增量维护，严禁整篇重写导致 Context Collapse；反思深度封顶 1 层，并记录带适用边界的负结果。

---

## 一、运行中轻量巡检（Online Watchdog，零 LLM）

```bash
python3 /mnt/disk1/zengzhitao/rsi-lab/rsi-u-v2-20261128/agent/integrations/kaggle-auto/u_sys.py watch \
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
python3 /mnt/disk1/zengzhitao/rsi-lab/rsi-u-v2-20261128/agent/integrations/kaggle-auto/u_sys.py wave-pack \
  --runs <run_dir_1> ... <run_dir_N> \
  --sched-files <sched_1> ... \
  --update-record /mnt/disk1/zengzhitao/rsi-lab/rsi-paradigm-break-20261128/agent/skills/rsi-agent-competition-u2/UPDATE_RECORD.json \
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
  1. **样本级误差切片解剖**：写只读分析脚本对比本轮 Best 与 `T0` 的样本级残差，输出：① 赢在哪类样本；② 输在哪类样本；③ 所有模型共同答错的顽固切片（判断噪声天花板 vs 表征瓶颈）。
  2. **对症侦察**：只读查询该赛最新 Kaggle 公榜变化、开源新 SOTA 与针对上述误差病灶的 2–3 篇对症文献。
  3. **单因子归因核查**：若本轮胜出候选一次性改了多个模块，明确标出“未单因子消融项”。
- **只读输出**：每赛不超过 1.5 KB 的结构化单赛解剖卡（绝不直接修改任何仓库或触发外网写动作）。

### Step 3：主 `U` Agent 科学综合、红蓝证伪与三轨落盘
主 `U` Agent 消费 Step 1 证据包 + Step 2 全部单赛解剖卡，在 L1（及按需 L2）隔离 worktree 内完成：

1. **红蓝证伪核查表（每条拟进入下轮的科学假说/跨赛规则必答）**：
   - `falsifiable_prediction`：若成立，哪一类误差切片/指标必须先改善？
   - `cheapest_refutation_probe`：≤10 分钟能推翻它的最小对照实验是什么？
   - `alternative_explanations`：是否可能由随机噪声、CV-LB 漂移、数据泄漏或混杂改动解释？
   - `verdict`：`KEEP` / `DOWNGRADE_TO_PROBE` / `REJECT`（单层审查即可，禁止多层套娃反思）。
2. **轨 A（工程 PR）**：针对 `F-01..F-19` 中高优先级根因，在隔离 worktree 直接修代码 + 补回归单测（必须证明修前失败、修后通过）。
3. **轨 B（每赛 `Next-Round Brief`）**：
   - **QD 多生态位种子池**：推荐 `T0` 主锚 + 1–2 个机理正交的 `zoo` 踏脚石种子；
   - **新颖性禁区**：明确标出已榨干的同质化微调方向；
   - **Top 2–3 已过证伪的下轮假说** + **带适用边界的负结果** + **主号补交核对项**。
4. **轨 C（跨赛 `P` / `M` 增量演化）**：
   - 仅当同一机理/问题重塑规律在 **≥2 个不同模态赛题**（且尽量有跨模态 Holdout 支撑）复现时才准入；
   - 对 `memory/competition/INDEX.md` 执行 ACE 增量操作（`ADD` / `REFINE` / `DEPRECATE` 卡片），附带 `condition`、`evidence_runs`、`retire_if`，总长 `< 15 KB`；
   - 若修改 `P`（`< 3 KB`），必须连同 `UPDATE_RECORD.json`（含 `target_metrics` 与回滚阈值）与 Reject List 一并落盘。

### Step 4：外部不可变 L3 门禁校验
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
