---
name: comp-postmortem-review
description: End-of-round postmortem / U guide: run u_sys process telemetry first, audit raw data & CV premises, and produce traceable P/M/tool/routing updates per learning.md.
---

# 竞赛复盘与跨轮演化卡（U）

遵循 `skills/rsi-agent/references/learning.md`：保留轮内冻结、轮末更新，所有改动必须可追溯到一手证据与下一轮真实入口。

## Step 1：先跑过程遥测，再看分数
- 运行 `python3 integrations/kaggle-auto/u_sys.py diagnose --runs <run_dirs...> --out-dir <out>`，核对：
  1. `output_length` / `allocation_deadline` 占比（截断归类为底座配置/工具故障，非算法失败）；
  2. 单线返回深度与墙钟中位数、`[NO-OP]` 重复率、`tiers_collapsed`（标准/前沿是否实质分流）；
  3. 上游依赖挂载失败或交付文件与 MID 得分文件不一致等工程故障。
- 若存在上一轮的 `UPDATE_RECORD.json`，运行 `u_sys.py audit-update` 核验：**规则是否加载、决策是否改变、成绩是否受益**。

## Step 2：一手取证与前提审讯
- 直接查原始输入、误差切片与代表性失败样本，区分规则边界、实现受限与模型瓶颈。
- 本地 CV 与真实 LB 出现反转时先查结构原因，不凭 1–2 次反转废掉整套 CV，也不单凭预测分布比例裁决候选优劣。

## Step 3：按对象定向更新并留痕（`< 15 KB`）
- 区分更新对象：**工具/配置**走 `U_sys` 隔离分支验证；**有条件经验/本地代理**入 `M`（`< 15 KB`）；**研究决策原则**产出保留父版的候选 `P` 目录并附 `UPDATE_RECORD.json`（父版/候选 SHA-256、替代条款、证据路径、预期决策变化与回退条件），下一轮通过 `--p-path` 绑定。
