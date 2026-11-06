---
name: rsi-loop
description: 在明确任务与预算内使用通用初始p002完成本轮研发；公开方案优先成为实测基线；独立记忆为空，更新器关闭。
metadata:
  version: "0.5.0-research-m000-p006"
  research-policy: "p002-cov-p006"
  memory-version: "m000-empty"
  active-memory-entries: "0"
  update-policy: "disabled"
---

# p006：公开方案优先的研究基线

先读本工作区的 control/TASK.md、control/TASK_CONTRACT.json（如提供）、control/SKILL_BINDING.json及实际工具接口。再读[任务输入合同](references/task-contract.md)、[研究方法 P](references/research.md)和[空记忆索引](references/INDEX.md)。发现可信、可执行的公开方案时，再读[复现参考](references/reproduction.md)；没有公开方案时不必读。

P 正文以 p002-cov 为基础，保留 p005 的独立 holdout 与采纳门槛，并新增 p006“公开方案优先成为实测基线”。独立 M 为空，0 条目。研究只使用任务允许的官方数据、公开资料、实际工具和本轮自己的记录；不挂载旧实验的私有经验、复盘、模型、代码或原生会话。

公开方案优先：先按原代码、资产和执行配置建立实测基线；失败先核对实际环境与原方案的差异，区分配置遗漏、资产缺失、执行故障和真实资源限制，再修复或尝试其他公开候选；已有有效基线应保留。公开分数、当前复现分数和改进分数分别记录。没有可执行公开方案，或候选经实际检查均无法执行时，说明依据，再选择自主构建路线。

正常调整当前解法 T，保存本轮经历 H；本轮不更新 P/M，不执行 U。为保留 p002 原文中的链接，[记忆接口](references/memory.md)仅指向空索引，[更新接口](references/learning.md)仅说明禁用，不提供经验或更新方法正文。

指标、数据角色、交付与原截止以任务合同为准。过去任务结果由宿主按原条件保留，不因此释放旧私有研究输入。本视图不增加实验、平台操作或预算权限。
