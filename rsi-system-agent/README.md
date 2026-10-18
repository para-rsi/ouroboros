# RSI Loop Skill

以 Markdown 维护自主研究、跨任务经验和更新器自改进，复用成熟 Agent 与现有任务工具。

当前文本版本：**0.3.0 / p002 / u002**。这是人工设计修订；经验库从 **m000 空库**开始。没有启动本版真实研究实验，也没有将它装入原有实验。

GitHub：[zhitao-zeng/rsi-loop-skill](https://github.com/zhitao-zeng/rsi-loop-skill)，私有仓库。

## 从这里开始

- [当前方案](docs/design.md)：P/M/U/K/T 的职责，四项研究的采用方式和比较设计。
- [Skill 入口](skills/rsi-loop/SKILL.md)：一个入口、五份按需参考。
- [经验分类、检索和适用判断](skills/rsi-loop/references/memory.md)。
- [U 的取证、诊断和经验更新](skills/rsi-loop/references/learning.md)。
- [初始经验索引](memory/INDEX.md)：后续整理获准经历时提出候选条目。
- [实施记录](docs/superpowers/plans/2026-10-18-experience-library.md)与[验证记录](docs/validation.md)。

## 当前结构

```text
rsi-loop-skill/
├── skills/rsi-loop/
│   ├── SKILL.md                 唯一入口，按目的加载参考
│   └── references/
│       ├── research.md          P：S/E/O、实验决策、生成任务策略 T
│       ├── memory.md            M 的分类、检索、适用判断和维护约定
│       ├── learning.md          U：从经历更新 P/M，也改进自身
│       ├── evaluation.md        新旧版本比较、独立确认、成本和接受规则
│       └── execution.md         既有工具、任务恢复、预算及适配边界
├── memory/
│   └── INDEX.md                 实际经验库的研究索引，目前为空
├── docs/
│   ├── design.md                当前完整方案
│   ├── validation.md            校验与情境审阅记录
│   ├── history/                 原设计快照
│   └── superpowers/plans/       实施记录
├── AGENTS.md                    仓库维护约定
└── README.md
```

研究时，P 结合当前问题检索 M、核对条件，形成任务策略 T 并调用现有工具执行。实际经历 H 交给 U，U 提出 P/M 候选并比较；更新结果形成 R，进一步支持 U 自修改。新旧 U 从共同 P/M 起点生成后继，再用真实任务比较。

memory.md 保存“怎么管理和使用经验”的规则，memory/ 保存“已经积累的经验”。T、H、R 及实验产物留在各任务工作区；执行、进程管理和客观评分由已有底座 K 提供。

## 这次增加什么

| 方向 | 文本中的行为 |
| --- | --- |
| 经验库 | 用任务/阶段标签导航，按条件、反例与证据决定是否使用，维护条目及版本 |
| SkillOpt-Lite 启发 | U 按具体问题读取可比较轨迹，保留反证，提出最小合理修改 |
| VERSE 启发 | 预算内检验诊断，记录预计修复、实际行为、结果和回归 |
| Skill-V 启发 | 收窄、替换、合并或撤回经验，维护适用边界 |
| GSO 启发 | 通用 P 与所选 M 产生任务策略 T，当前解法留在任务内 |

采用的是相关设计思想，不是上述系统的完整复现或收益保证。具体来源与限制见当前方案。

## 使用边界

Skill 包位于 skills/rsi-loop。使用者根据任务目的加载入口及相应参考；研究任务不加载 U 的学习对话。已有工具承担文件读取、执行、评分和恢复，本仓库没有新增命令行运行器。

有经验时，在任务合同中记录 M 的冻结目录、版本及允许读取的来源。安装 Skill 不会自动安装经验、读取全服务器历史或接入实验。空 M 可直接开始；指南中的人工示例不作为已学习条目。

正式比较冻结 P/M/U，T 可随当前任务反馈变化。新经验先在候选工作区整理，接受后供后续任务使用。新增文件不会让只接收 solver_prompt 的旧适配器自动获得 M 能力。

## 维护与来源

main 已合入 0.3.0 经验库版本，开发分支 codex/feat-experience-library 保留。原 Skill 五份 Markdown 来自本地 unified-rsi-ml-mvp-20261015，0.2.0 原文保存在基线提交 df53008；[原设计快照](docs/history/2026-10-16-rsi-long-task-skill-design.md)保留历史引用。

本仓库独立维护文本和获准的经验条目，通过上述私有 GitHub 仓库同步 main 和保留的 feature 分支。原实验目录、全局安装、正在运行的版本和运行器均未替换；运行输出、凭据、模型与原始轨迹留在各自项目。
