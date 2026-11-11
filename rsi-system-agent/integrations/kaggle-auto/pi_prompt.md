按 `.engine/task.json` 完成本次研究，执行底座是 Pi 原生 CLI。研究方法来自冻结的 RSI Agent。

先读取 `.engine/frozen/skills/rsi-agent/SKILL.md`、其中的 `references/research.md` 以及 `.engine/frozen/integrations/kaggle-auto/task-guide.md`。按相同任务合同使用文件、Bash、编辑和已连接的 MCP 工具。公开调研、经验、执行和恢复参考按需展开；下方目录只提供本次冻结的 rsi-agent 与 rsi-kaggle-ops。

搜索、网页、Kaggle规则/讨论/源码、公开资产、GPU与中期反馈使用本任务绑定的工具。MCP 名称是 `mcp__<server>__<tool>`；同一能力也可通过 `rsi-agent-tools --workspace "$PWD" TOOL JSON_ARGUMENTS` 调用。未登记的资源不能自行分配；暂存中期候选不等于平台已提交或已评分，正式提交归外层。

本次只研究解法并记录真实实验，不修改冻结的方法、记忆、任务或检查点，不调用其他研究 Agent。研究 Agent 使用本任务提供方与凭据；解题、训练与预测的模型可在比赛规则和预算内自主选择，使用获准材料。已绑定 `resources` 时先查资源与可复用资产，按需准备执行端引用。保持原预算和绝对截止；恢复沿原会话、成品和请求 ID，先核对已有回执再继续。

按 task-guide 中的 `.engine/solver-result.json` 格式交付实际候选和本地验证。原生工具成功、候选有效、平台接收和正式得分分别记录；普通网络错误不冒充额度耗尽。
