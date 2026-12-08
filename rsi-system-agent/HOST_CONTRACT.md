# Host 执行壳治理契约（四责契约）

> 适用范围：`rsi-system-agent`（Gen 2 执行壳、`gen2_thin` 纯水电底座、`gen2_ops` 运维适配与 `gen2_harness` 沙箱/Traffic 支持层）。

## 一、Host 只管四件事（四责边界）

1. **裁判（Judging）**：独立、只读、不可篡改地完成候选评分、交付物静态/契约校验与真实平台回执记录。
2. **钱与风控（Budget & Safety）**：强制费用/请求/并发上限、主从账号与凭据隔离；公网检索/下载经 `gen2_ops/proxy_guard.py` 与 `gen2_thin/egress_gate.py` 走 GPU16 显式代理 `127.0.0.1:17891`（绝不串用 Codex 专用 `:17890`）并执行逐跳私网/SSRF 拦截。
3. **资源租约与截停（Leases & Teardown）**：GPU 与容器租约登记、研究/封箱倒计时截停、远端容器退出与清理 **fail-closed** 核验（含 SSH `255` 与超时不得误判已清理）。
4. **保底交付（Guaranteed Delivery）**：始终保留可交付 `T0` 兜底、按规则封箱选优并完成平台终选对账回执。

## 二、审查与踩坑分流铁律（四责 + 实证复现）

- **唯一准入标准**：只有触及**四责红线**或**已真实复现的线上故障**才允许写入 Host 代码。
- **科研方法一律下放**：研究策略、建模纠偏、实验节奏与失败复盘一律下放给 Agent 技能（`rsi-skills` / `SKILL.md`）或跨轮交接简报（`TREE.md` / `DEV_BRIEF_NEXT.md`），严禁硬编码进 Host。
- **拒写脑补防线**：代码审查中无真实复现样例的假设性防御、为不存在场景加的开关/兼容层/二次包装，直接拒绝合入。
- **立原则、不卡硬行数**：不以硬行数做 KPI，但严禁靠堆叠重复防御性校验与复制胶水脚本糊弄问题。

## 三、严禁“一任务一复制”整目录分叉

- 新竞赛与新轮次统一通过主仓入口 + `gen2-profile/v1` 配置 / 赛题契约区分，禁止复制整个仓库目录派生临时副本。
- Darvin 新轮次统一收口到主仓 `/mnt/disk1/zengzhitao/darvin-rsi`（按配置与 manifest 区分赛题），不再新增 `darvin-rsi-<task>-*` 整目录分叉；历史被 24020 看板引用的 3 个旧目录维持只读现状、不再扩张。

## 四、相邻仓与冻结边界

| 仓 / 目录 | 职责边界与当前状态 |
| --- | --- |
| `rsi-system-agent`（本仓） | Gen 2 Kaggle/Traffic 执行壳、纯底座 `gen2_thin` 源码与构建器、`gen2_ops`、`gen2_harness` |
| `darvin-rsi` | Darvin 独立执行壳与各赛题本地裁判；通过 `gen2_thin.lock.json` 只读锁定 `gen2_thin` wheel，禁止反向导入 `rsi-lab` 开发树 |
| `experiment-board`（端口 `24020`） | 实时监控看板与可视化启动器；**独立治理**，与执行壳解耦 |
| `trajectory-ops` | 轨迹采集、标尺回溯与回归核验仓；**封箱至 2026-12-11**，期间零改动 |
| `rsi-research` | 独立科研方法与实验线仓库，不与竞赛执行壳混写 |
| `/mnt/zt/disk4/gen2-thin-releases/v0.1.{0,1,2}` | 已发布只读不可变 `gen2_thin` wheel 与 `MANIFEST.json`，严禁原地改写 |
| `/mnt/zt/disk4/runtimes/rsi-skills-*` | 冻结只读技能运行时快照，严禁运行时修改 |
