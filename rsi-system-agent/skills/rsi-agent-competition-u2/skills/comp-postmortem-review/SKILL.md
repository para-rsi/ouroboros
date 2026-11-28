---
name: comp-postmortem-review
description: End-of-round postmortem / U v2 guide: deterministic wave telemetry & CV-LB calibration, parallel read-only error-slice + literature audit, L1/L2 isolated PR delivery under immutable L3 TCB gate, QD multi-seed handoff, red-blue falsification, and ACE delta memory.
---

# 竞赛复盘与跨轮演化卡（U v2）

遵循 `skills/rsi-agent/references/learning.md` 与 `references/U_V2_PROTOCOL.md`：轮内冻结、轮末更新、**写手与裁判物理分离**。

## 权限边界（L1–L4 硬分工）
- **L1（沙箱全自动）**：在独立隔离 worktree 内直接修改 `director*.py`、`plugins/`（除 `mid_publisher.py`）、`tool_plugins/`、`harnesses/`、`host_tools/`（除 `policy.py`）、`u_sys.py`（探针）、`competition_*_role.md`、`skills/`、`memory/`、`scripts/launch_competition_rsi.py`、`tests/`，并跑单测与历史 run 回测。
- **L2（运维隔离 PR · 必人工审查）**：Host 运维调度（`gpu_sched.py`、`gpu52_job.py`、`search_worker.py`）与 `mid_publisher.py` 走独立 `--scope host_ops_l2` 隔离分支，必须人工逐行 diff 审阅与实机冒烟。
- **L3（不可变 TCB · 任何时候禁止触碰）**：`tcb_gate.py`、`score_dev.py`、`delivery_validate.py`、`check_experiment_launch.py`、`director_budget.py`、`host_tools/policy.py`、`namespace.py`、`PAIRED_REPOS.json`、`CURRENT_PM_REGISTRY.json`、`MID_LEDGER/QUOTA.json`、`.env`。**门禁验证与晋升永远从冻结主干调用 `tcb_gate.py`。**
- **L4（人类专属）**：启停线上服务、操作在跑 worktree `HEAD`、合并 `main`、Kaggle 提交、`promote --apply`。

## 5 步复盘闭环（工程修复 + 科学探索双引擎）
1. **Step 1｜零 LLM 确定性事实底座**：先跑 `python3 integrations/kaggle-auto/u_sys.py wave-pack --runs <run_dirs...> --out-dir <out> [--update-record <json>] [--sched-files <json...>]`，一次性拿到：系统故障（`F-01..F-19`）、`CV_LB_CALIBRATION`（CV↔真 LB 校准与方向反转）、`ACCOUNT_SYNC_TODO`（小号超主号补交清单）、`U2_AUDIT`（规则达成率 + `prior-art`/`deep_research` ROI）。
2. **Step 2｜并行分赛深挖（只读子 Agent · CaMeL 读写分离）**：每赛派 1 个只读子 Agent 消费压缩证据包，完成：
   - **样本级误差切片解剖**（对比 Best vs `T0`：赢在哪类样本、输在哪类样本、共同盲区）；
   - **对症文献/公榜侦察**（带着具体误差病灶只读查最新 Kaggle 公榜/讨论/2–3 篇对症论文，禁止任何写操作）。
3. **Step 3｜三轨分流产出（严禁串轨污染）**：
   - **轨 A（工程底座 PR）**：在 L1/L2 隔离 worktree 直接修代码并补回归单测（修完必须能打通历史故障回测）；
   - **轨 B（单赛科学交接包 `Next-Round Brief`）**：按 **QD / MAP-Elites** 原则保留 **2–3 个机理正交种子**（不只留单冠军）；列出经过**红蓝证伪审讯**的 Top 2–3 下轮假说（每条必须写明：① 预期哪个误差切片先下降、② ≤10 分钟最便宜证伪探针、③ 替代解释/单因子消融检查）；附**带失效边界的负结果**与主号补交清单；
   - **轨 C（跨赛 `P/M` 增量演进）**：只提炼在 **≥2 个不同模态赛题**复现的元规律（优先**问题重塑**类规律）；采用 **ACE 结构化增量操作（ADD/REFINE/DEPRECATE）**，严禁整篇重写；死守 `P < 3 KB`、`M < 15 KB`，反思封顶 **1 层**（防过度反思退化），附可否证 `UPDATE_RECORD.json` 与 Reject List。
4. **Step 4｜独立不可变门禁**：由冻结基线执行 `python3 <frozen>/tcb_gate.py verify --worktree <wt> ...`，100% 通过 Gate 0/1/A/B。
5. **Step 5｜人类终审拍板**：呈报 `PR_REVIEW_BUNDLE.md`、`ACCOUNT_SYNC_TODO.md` 与下轮假说排序，由人一键执行 `promote --apply` 或触发主号补交。
