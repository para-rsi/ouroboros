# Experience Library Implementation Plan

> **For agentic workers:** Use the executing-plans workflow inline. 本次按用户“新开 feat 做吧”的指示完成文本实施；不增加执行代码或真实研究任务。

**Goal:** 给现有 rsi-loop 增加可分类、检索、判断适用并由 U 更新的经验库，落实四项已讨论机制。

**Architecture:** 在独立仓库保留 0.2.0 基线。入口路由到五份文本参考；M 独立保存，P 生成任务策略 T，U 更新 P/M 并依据 R 自修改，K 复用既有底座。

**Tech Stack:** Markdown、Git、现有 Agent 文件工具；校验使用已有 Skill validator 和一次性只读检查。

**Spec:** [当前设计](../../design.md)。

## Global Constraints

- 首版只增加 Markdown；不安装依赖、不新增运行器或服务。
- 相邻实验、全局安装和已冻结版本不改动；本次不启动模型训练或平台提交。
- 版本 `0.3.0 / p002 / u002` 为人工修订，初始 M 为 `m000` 空库。
- 有效研究对象为 `(P, M)`；任务策略 T 可随合法反馈变化。
- 初始、候选、开发接受与独立确认分别记录；不编造经验或效用成绩。

## Review Focus

- 条目语义相似但条件不成立：不把检索命中直接变成使用。
- 未知条件、冲突经验和撤回条目：允许诊断/暂不采用，旧版对照不读取新候选。
- U 比较：共同 P/M、经历池、范围和总预算；验证后继实际执行。
- 更新信息与来源权限：P 看研究视图，U 的 R 和封存反馈不流入 T。
- 恢复/适配：P/M 冻结但 T 可调整；旧 runner 不能被宣称自动支持新经验库。

## Task 1: 独立基线和设计

**Files:** `README.md`、`AGENTS.md`、`.gitignore`、`docs/history/`、`docs/design.md`、本计划。

**Interfaces:** 输入原 0.2.0 的五份 Markdown；输出独立 main 基线和 feature 分支、完整 P/M/U/K/T 约定。

- [x] 确认旧目录无独立 Git，父仓库已忽略 rsi-lab。
- [x] 仅复制原 Skill 和设计，初始化新仓库；复用父仓库既有 Git 身份，仅设置本仓库。
- [x] 保存基线提交和 main 引用，切入 `codex/feat-experience-library`。
- [x] 写入设计和实施计划；用户已明确要求实施，继续完成文本交付。

## Task 2: 经验与研究/更新指令

**Files:** `skills/rsi-loop/SKILL.md`、`references/{memory,research,learning}.md`、`memory/INDEX.md`。

**Interfaces:** 输入绑定的 M 版本和获准 H/R；输出实际使用条目、任务策略 T、P/M 候选及 U 的诊断记录。

- [x] 定义分类、条目字段、检索、适用判断、撤回和初始空库。
- [x] 把 P 的任务策略生成及 U 的文件取证、诊断探针、边界修订写进对应参考。
- [x] 对照空库、条件未知、单任务观察、跨标签复用和冲突案例，修正实际歧义。

## Task 3: 评价、恢复和交付

**Files:** `references/{evaluation,execution}.md`、`README.md`、`docs/validation.md`。

**Interfaces:** 消费冻结 P/M/U 与 T/R 记录，输出有效比较和可恢复的完整检查点。

- [x] 更新共同起点、P/M 单独或联合比较、目标反馈隔离、全部成本和失败处理。
- [x] 明确旧适配器边界；新 Skill 不自动加载到已有实验。
- [x] 运行已有 Skill 格式校验、当前文档链接检查和差异检查；不把历史快照的外部路径变成可移植性承诺。
- [x] 对整套文本做独立情境审阅并记录证据范围；审阅未发现需要修正的具体矛盾。
- [x] 本地 feature 提交并报告分支、路径、验证与未实测事项；不创建远程仓库或推送。

## 执行记录

- Ruling: 本次交付为文本方法与经验组织协议，用格式/链接检查和情境审阅验证，不为段落措辞编写单元测试。
- Ruling: 旧 Skill 位于无独立 Git 的实验目录，新仓库只复制指定文本，避免将运行状态和数据纳入版本控制。
- Ruling: “维护 repo、新开 feat 做吧”按本地仓库、分支和提交执行；远程发布与实验接入不在本次动作内。
- Task 1: complete — df53008 保存原始基线，d62b8a4 保存设计与方法修改。
- Task 2: complete — 经验规则、空库、P/T 与 U 取证/诊断/维护方法已落盘。
- Task 3: complete — Skill 校验、本地链接和差异检查通过；独立审阅七个合成情境，未发现具体缺陷。
- Ruling: 本机没有 code-reviewer.md 辅助文件，按相同范围直接进行独立只读审阅，未跳过整体审阅。
