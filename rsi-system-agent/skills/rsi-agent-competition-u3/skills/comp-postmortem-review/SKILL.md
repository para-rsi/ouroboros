---
name: comp-postmortem-review
description: Review competition runs to diagnose bottlenecks from actual baseline code and measured residuals, decide which research lines merit bounded continuation, and carry evidence-backed changes into the next round.
---

# 竞赛复盘与跨轮演化卡（U v2）

遵循主仓 `skills/rsi-agent/references/learning.md`。执行复盘前读取[证据与续投协议](references/U_V2_PROTOCOL.md)，以轮内冻结、轮末更新和独立验证为边界。

每赛交付两个具体判断。第一，当前最限制分数的瓶颈是什么，哪些源码、误差切片与对照支持它，什么观察会推翻它。第二，哪些路线值得接着做，已有何种机制信号，下一次完整实验如何利用已有产物，何时继续或停止。保留判断适用的版本、数据范围与不确定性。

## 权限边界（L1–L4 硬分工）
- **L1（沙箱全自动）**：在独立隔离 worktree 内直接修改 `director*.py`、`plugins/`（除 `mid_publisher.py`）、`tool_plugins/`、`harnesses/`、`host_tools/`（除 `policy.py`）、`u_sys.py`（探针）、`competition_*_role.md`、`skills/`、`memory/`、`scripts/launch_competition_rsi.py`、`tests/`，并跑单测与历史 run 回测。
- **L2（运维隔离 PR 与跨轮新版评分器提案 · 必人工审查）**：Host 运维调度（`gpu_sched.py`、`gpu52_job.py`、`search_worker.py`）、`mid_publisher.py` 走独立 `--scope host_ops_l2` 隔离分支；面向**下一轮**的新版评分器提案（独立新路径 `score_dev_vNext.py` + `EVAL_UPGRADE_SPEC.md`，严禁原地修改当前/历史 `score_dev.py`）须附新旧双尺离线回放对照与正/负冒烟，必须人工逐行 diff 审阅。
- **L3（不可变 TCB · 任何时候禁止原地触碰）**：`tcb_gate.py`、当前轮及历史轮 `score_dev.py`、`delivery_validate.py`、`check_experiment_launch.py`、`director_budget.py`、`host_tools/policy.py`、`namespace.py`、`PAIRED_REPOS.json`、`CURRENT_PM_REGISTRY.json`、`MID_LEDGER/QUOTA.json`、`.env`。**门禁验证与晋升永远从冻结主干调用 `tcb_gate.py`。**
- **L4（人类专属）**：启停线上服务、操作在跑 worktree `HEAD`、合并 `main`、Kaggle 提交、`promote --apply`。

## 5 步复盘闭环（工程修复 + 科学探索双引擎）
1. **Step 1｜零 LLM 确定性事实底座**：先跑 `python3 integrations/kaggle-auto/u_sys.py wave-pack --runs <run_dirs...> --out-dir <out> [--update-record <json>] [--sched-files <json...>]`，一次性拿到：系统故障（`F-01..F-19`）、`CV_LB_CALIBRATION`（CV↔真 LB 校准与方向反转）、`ACCOUNT_SYNC_TODO`（小号超主号补交清单）、`U2_AUDIT`（规则达成率 + `prior-art`/`deep_research` ROI）。
2. **Step 2｜并行分赛深挖（只读子 Agent · CaMeL 读写分离）**：每赛派 1 个只读子 Agent 消费压缩证据包，完成：
   - **基线与残差核验**。读取实际执行的基线源码、候选及 Host 回执，确认拟改机制是否已经存在，按同协议对比最强可复现基线与实际父本，检查优势、退化和共同盲区；
   - **竞争解释与路线复查**。核查旧负结论的搜索范围、实现完整度和资源故障，按需查能改变下一步决定的公开资料；为有中间证据的路线给出完整续投实验。
3. **Step 3｜四轨分流产出（严禁串轨污染）**：
   - **轨 A（工程底座 PR）**：在 L1/L2 隔离 worktree 直接修代码并补回归单测（修完必须能打通历史故障回测）；
   - **轨 B（单赛科学交接包 `Next-Round Brief`）**。保留可复现基线与有互补证据的种子。每条重点路线写明机制信号、可复用产物、最小完整实验、按实测估算的时间/算力，以及继续、转向、停止所依据的观察。先检查廉价前提，再给完整实验所需窗口。初版总分落后、置信区间跨零和实现故障各自记录其含义；探索性校准依据预期信息和实际成本分配。附带有作用域的负结果与主号补交清单；**完整诊断卡保留全量一手证据归档，进入下轮 Director/GOAL 交接上下文时每赛压至 `≤2 KB` 摘要以防上下文膨胀**；
   - **轨 C（跨赛 `P/M` 增量演进）**：只提炼在 **≥2 个不同模态赛题**复现的元规律（优先**问题重塑**类规律）；采用 **ACE 结构化增量操作（ADD/REFINE/DEPRECATE）**，严禁整篇重写；死守 `P < 3 KB`、`M < 15 KB`，反思封顶 **1 层**（防过度反思退化），附可否证 `UPDATE_RECORD.json` 与 Reject List；
   - **轨 D（每轮默认必做 · 本地评分尺度校准 `Eval Calibration Gate`）**：对每个非精确 Type A 赛题，强制结合 `CV_LB_CALIBRATION.md`（真实 MID/主号公榜回执）与 `DISCUSSIONS_BRIEF.md`（主办方/社区关于测试集切分、域偏移与泄漏线索），逐赛输出显式裁决 **`KEEP` / `UPGRADE_EVAL` / `CALIBRATE_FIRST`**。凡出现 CV↔LB 方向反转、显著域偏移或切分失配（`UPGRADE_EVAL`），必须在不修改旧裁判的前提下，于独立新路径起草 **`score_dev_vNext.py` + `EVAL_UPGRADE_SPEC.md`**，并用本轮已有真实公榜分的候选做**新旧双尺离线排序回放**与正/负冒烟验证，交人工审阅后供下一轮重评 `T0` 切换。
4. **Step 4｜验证实际改动**。工程变更使用冻结主干的 `tcb_gate.py verify`。方法文本检查结构、引用并在真实案例中复核瓶颈依据与续投决策；**若产出轨 C 的 `P/M` 变更，必须用 `u_sys.py replay-decision-case` 在冻结历史转折点上做零泄漏同上下文 A/B 盲测回放**（确认 `skeleton_identical=true`、`leakage_free=true` 且产生预期的决策改变）。对用户要求的复盘改进，直接报告本次纠正了哪些判断、仍缺哪些证据。
5. **Step 5｜交接与采用**。交付复盘和下轮行动。生产晋级与平台补交按当前授权执行；研究收益由后继运行的实际结果确认。
