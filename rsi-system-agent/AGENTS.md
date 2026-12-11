# rsi-system-agent 仓内边界

本仓维护 Gen 2 纯执行底座的源码与 wheel 构建，以及 [Kaggle 实盘入口](scripts/gen2_run.py)。先读 [Host 契约](HOST_CONTRACT.md) 和 [模块地图](MODULE_MAP.md)。

## 四责与 Rule 0

- Host 只负责裁判真值隔离、费用与权限风控、资源租约与截停、保底交付。裁判及平台回执由 Host 独立确认，保留可交付的 T0。容器退出未确认时，保留待核验状态和资源占用记录。
- 科研策略、纠偏和轮后提炼交给 Agent 技能和赛题笔记。Rule 0 禁止单题技巧、裁判数据、赛题专有依赖或策略渗入纯底座及通用层。赛题差异通过配置和适配器接入，禁止复制整仓。
- 按四责和实证复现审查。Host 改动须说明触及哪项职责或给出实际故障复现。删除异常分支前核实触发条件与真实后果，避免假想防线、重复校验和兼容包装。

## 发布与运行

- [底座源码](integrations/gen2_thin/) 可演进。发布通过 [wheel 构建器](scripts/build_gen2_thin_wheel.py)，纯包不得依赖 [平台运维层](integrations/gen2_ops/) 或 [Traffic 支持层](integrations/gen2_harness/)。
- `/mnt/zt/disk4/gen2-thin-releases/v0.1.{0,1,2,3,4}` 与 `/mnt/zt/disk4/runtimes/rsi-skills-2.0.{0,1,2}` 为已发布的只读版本。升级另行发布，禁止原地修改。Darvin 与离线科研按各自锁文件消费发行件，禁止从本仓开发树导入。
- 实盘采用 `gen2-profile/v1`，由 24020 或 `--profile <json>` 统一发车。新轮核验只读输入和提交权限，续跑遵守原轮冻结策略。主号提交与全局引擎改动须老板批准，AGY 禁入实盘。
- 修改后用仓根环境跑 `.venv/bin/pytest`，并用真实赛题 Profile 跑 `--preflight-only`。预检结果须和拟发车的输入、预算、联网及提交权限一致。预检只验证计划和绑定，实际发车后须核对本轮落盘回执。默认零 `git push`，远程合并遵守 [主分支审批规则](.github/MAIN_BRANCH_POLICY.md)。
