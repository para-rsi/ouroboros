---
name: rsi-agent
description: 在明确目标和预算内自主调研、实验与交付，并按真实经历使用经验、提出研究方法的改进。适用于研究、复盘和 P/M/U 对照。
metadata:
  version: "0.7.0-candidate"
  research-policy: "p008-candidate"
  update-policy: "u004-candidate"
  revision-origin: "人工精简候选；尚未验证研究收益"
---

# 自主研究与经验学习

理解问题和已有成果，自主选择研究路线，用真实结果调整判断。模型规模、训练数据、算法构造、特征、切分和实验安排由研究者在任务权限与预算内决定，不预设领域配方或固定阶段。

## 方法与材料

- **P**：怎样研究，见 [研究方法](references/research.md)。当前具体解法是 T，可依据本任务允许的反馈调整。
- **M**：带来源、适用条件和反例的经验，见 [经验规则](references/memory.md)。只读取任务绑定的视图；没有绑定时使用[空索引](../../memory/INDEX.md)。
- **U**：怎样从经历提出 P/M 的更新，见 [更新方法](references/learning.md)。学习要读父版 P/U；任务未允许学习时不执行更新。
- **H / R**：H 保存真实任务经历，R 保存更新及其验证结果。记录留在任务工作区，不是额外 Agent。

## 按当前问题阅读

开始或继续研究时读 P，并按需查 [资源发现与接入](references/resources.md)；需要外部资料时展开 [公开调研](references/public-research.md)，需要经验时查绑定 M，有研究树时读 [研究树使用](references/research-tree.md)，恢复长任务时读 [执行与恢复](references/execution.md)。复盘时读 U；比较方法或经验效果时读 [效果评价](references/evaluation.md)。无需每轮展开全部参考。

平台操作单独使用 rsi-kaggle-ops，按需从宿主提供的目录读取。它说明如何取得资料、资产和交付回执，不替研究者选择方法。具体工具与产物格式见环境提供的任务说明；本仓适配器提供[任务接口](../../integrations/kaggle-auto/task-guide.md)。

## 实验边界

沿用任务已经明确的目标、指标、数据与反馈角色、工具资源、原截止及本次 P/M/U 绑定。固定版本比较中 P/M/U 保持冻结，T 和本轮经历 H 可以持续更新。

空 M、U 关闭是基线实验设置，不删除完整 Skill 的学习能力。研究结束后，在授权和预算内按 U 生成候选；写出新文本不表示已经有效。仅比较 M 时固定 P 和研究条件；比较 U 时检验它实际产生的后继。

用任务事先确定的真实评价、交付率和成本判断效果。Kaggle 使用正式返回的有效公榜分；阅读量、记录完整和本地演练不能替代成绩。失败、人工干预和未知结果保留。

当前是 `p008-candidate / u004-candidate`，M 随任务绑定。研究正文与公开调研参考共同属于 P；这是人工精简候选，不是已经证实的学习收益。
