# Ouroboros 系统生效面地图

纯客观架构索引：列出实盘运行中实际生效的 6 层源码与提示词位置、职责及 `guard.py` 边界分级。

## 1. 顶层目标与通用技能
- `/mnt/zt/disk4/runtimes/rsi-skills-2.0.4/`（当前默认；历史冻结版含 `2.0.0/`–`2.0.3/`）：`GOAL.md`、`skills/{rsi-breakthrough,rsi-public-research,rsi-verify-deliver}/SKILL.md`、`tools/prior-art/`（顶层目标、通用方法论技能与离线先例索引）。
- 开场提示 `OPENING.md` 由 `rsi-system-agent/integrations/ouroboros_ops/run_policy.py` 渲染注入。
- `guard.py` 边界：`rsi-skills-2.0.*` 为只读冻结发行目录（`immutable_kernel`）；通用 `SKILL.md` 及隔离候选区 `u-rsi-agent/{candidates,prototypes}/**/*.{md,txt,diff,patch}`（含 `GOAL.md`、`OPENING.md`、`SKILL.md` 等非密钥候选文本与补丁，仍受 Rule 0 与凭据扫描约束，且 `auto_apply=false`）属 `free_evolution`。

## 2. Pi 运行时扩展与长会话层
- `rsi-system-agent/integrations/ouroboros_core/pi_extensions/`：`headless-compaction.ts`、`async-runtime.ts`、`async-subagent.ts`、`director.mjs`、`output-truncation.ts`（长会话压缩、异步副手调度、主控驱动与工具输出上限控制）。
- `guard.py` 边界：`pi_extensions/*.{ts,js,mjs}` 属 `free_evolution`。

## 3. 核心执行、宿主桥、模型中继与统一只读顾问
- `rsi-system-agent/integrations/ouroboros_core/`：
  - 容器执行与宿主桥：`runner.py`、`executor.py`、`service.py`、`cli.py`、`context.py`、`eval_queue.py`、`deep_research.py`、`trajectory.py`、`telemetry_export.py`。
  - 模型中继与预算路由：`model_relay.py`、`model_budget.py`、`quota_routing.py`。
  - 外联门控与统一只读顾问：`egress_gate.py`、`advisor.py`。
- `guard.py` 边界：`service.py`、`cli.py`、`executor.py`、`model_relay.py`、`runner.py` 属 `controlled_efficiency`（须人工审查且禁碰计费/预算熔断行）；`advisor.py`、`egress_gate.py` 属 `immutable_kernel`；其余默认 `unrecognized`（fail-closed）。

## 4. 运行路由与发车策略层
- `rsi-system-agent/scripts/ouroboros_run.py`：实盘主入口。
- `rsi-system-agent/integrations/ouroboros_ops/`：`run_policy.py`、`run_routing.py`、`run_preflight.py`、`research_tools.py`、`asset_leakage.py`、`public_asset.py`（策略冻结、三池路由与技能装配、发车预检、检索适配与公开资产防泄漏）。
- `guard.py` 边界：`run_policy.py`、`run_routing.py` 属 `controlled_efficiency`（须人工审查且逐行禁碰计费/预算熔断/黑名单核心关键词）；`asset_leakage.py`、`public_asset.py` 属 `immutable_kernel`；其余默认 `unrecognized`（fail-closed）。

## 5. 独立建尺与评测层
- `e-agent/`：`e_agent/{runner.py,contracts.py,guard.py,cli.py}`、`SKILL.md`（独立验证标尺构建、锁箱校验与开奖前评审）。
- `guard.py` 边界：整个 `e-agent/` / `e_agent/` 及 `rulers.py`、`judge.json`、`validation_lock*`、`sealed_*` 属 `immutable_kernel`。

## 6. 看板与发车默认配置层
- `experiment-board/board/launcher/`：`schema.py`、`manager.py`、`store.py`、`memory.py`（发车默认参数、预检编排、运行态管理与 U-Local 记忆挂接）。
- `guard.py` 边界：`experiment-board/board/launcher/{schema.py,manager.py}` 属 `controlled_efficiency`（须人工审查且逐行禁碰计费/预算熔断/黑名单核心关键词）；其余默认 `unrecognized`（fail-closed）。

## 不可变内核补充
- `~/.config/rsi-secrets/`、`/mnt/zt/disk4/gen2-thin-releases/`、`.env*`、私钥/证书、`patch_guard.py`、`firewall.py`、`advisor.py` 以及 `u-rsi-agent/guard.py` 自身均划为 `immutable_kernel`（fail-closed）。
