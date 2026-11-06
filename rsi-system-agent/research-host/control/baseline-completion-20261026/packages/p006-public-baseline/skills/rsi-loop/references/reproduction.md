# 公开方案复现参考（p006）

只在发现可信、可执行的公开方案时读。目标是建立实测基线，不是写方案综述。

## 先确认候选是否完整可执行

- 原始 notebook/代码、kernel metadata、`model_sources`、`dataset_sources`、`docker_image`、`machine_shape`、internet 要求和许可。
- 代码是训练+推理，还是只加载预生成的预测/提交文件？后者不能当可复现方案。
- 历史分数对应哪个版本、哪份数据、哪个指标？public/private 口径是否可比？
- 同一方案的 fork 只算一个候选；优先选完整、可执行、成本可承受的那个。

## 执行前检查

- **代码**：版本、分支/commit、notebook 版本；是否有隐藏的私有 dataset/kernel source。
- **资产**：权重、adapter、参考 CSV、外部数据、gated 访问、许可。缺资产要换候选或取得合法访问。
- **量化/精度**：fp16/bf16、4bit/8bit、AutoRound/AWQ；公开方案是否依赖特定量化。
- **设备**：GPU 型号/数量/显存、`device_map`、tensor parallel、offload、`max_memory`。不要无依据把模型 pin 到 `cuda:0`；先确认原方案是单卡、双卡还是顺序加载。
- **依赖**：torch/transformers/vLLM/自定义 wheel/docker 版本；CPU 线程和内存。
- **评分环境**：`machine_shape`、internet、运行时长、submission 格式、hidden rerun 行为。
- **预算**：原方案需要多久、多少磁盘；先估算，再预留交付和修复时间。

## 失败诊断顺序

1. 代码/版本是否同一？
2. 资产是否齐全？
3. 量化、精度、设备放置是否同一？
4. 依赖、驱动、自定义 kernel 是否同一？
5. 评分环境、数据、指标是否同一？
6. 以上都同一，才考虑真实资源不足或方案本身不可执行。

记录具体错误、缺失项和已排除项。不要用“资源不够”代替诊断，也不要在短时间未完成时就宣布一个长方案不可执行。

## 基线状态

- `reproduced_parity`：同版本/数据/指标，当前结果与历史分数在可解释噪声内。
- `executed_baseline`：完整执行但没有可核对历史分数；可作为当前基线，不称复现历史。
- `below_public`：完整执行但显著低于公开分；先诊断差异，不直接改进。
- `blocked_asset` / `blocked_runtime` / `blocked_machine` / `blocked_source`：具体缺失项。
- `incomplete_code`：只有预测或缺少关键训练/推理代码。
- `exploit`：泄漏、空输出、漏洞或规则不允许；只排除该候选，继续找合法方案。

## 改进与换路线

- 只有 `reproduced_parity` 或 `executed_baseline` 后，才在同一评价条件下比较改动。
- 分别记录：公开分、当前复现分、改进分；不要用一个数字代替三种证据。
- 失败先修复或换候选；已有有效基线保留，不因探索失败被覆盖。
- 没有可执行公开方案时才自研，写清检查过的候选和失败依据。

## 轻量记录

`artifacts/notes/PUBLIC_SOTA.md` 至少写清：

- 采用的 kernel/版本与资产；
- 原执行配置 vs 实际配置的差异；
- 实际执行的命令、数据、指标、结果；
- 继续、修复或换候选的理由。

原始 notebook 与 metadata 留在 `control/public-sources/`，引用路径，不重抄元数据表。

## FINAL 轻量摘要

任务要求结构化交付时，在 `FINAL.json` 增加一个 `public_baseline` 对象即可，细节仍放 `PUBLIC_SOTA.md`：

```json
{
  "candidate": "owner/kernel@version",
  "executed": true,
  "parity": "reproduced_parity | executed_baseline | below_public | blocked_asset | blocked_runtime | blocked_machine | blocked_source | incomplete_code | exploit | no_public_candidate",
  "public_score": null,
  "reproduced_score": null,
  "blocker": null,
  "fallback_checked": ["owner/other-kernel"]
}
```

