---
name: comp-literature-public-research
description: Use when searching arXiv/recent papers, analyzing Kaggle public notebooks or discussions, auditing SOTA baselines, or fetching missing dataset/model files via web_search, web_fetch, kaggle_read, public_sources, or public_asset.
---

# 文献、公开方案与讨论调研实战卡

## 1. 按底层算法原语做跨任务检索
- 围绕**能改变下一步决策的瓶颈**查资料，够用即切回实验，不堆链接凑篇数。
- **切勿只搜赛题名**：把当前卡点抽象成底层算法原语（如 QROM/Toffoli 压缩、延迟反计算、列表重排、蒸馏路由、实体冷启外推等）检索近一年 arXiv 与跨领域开源方案，把可迁移机制与出处记入工作区笔记供同伴复用。

## 2. 核实一手源码、版本与图表条件
- **回到一手正文与源码**：区分组织者澄清、参赛者推测、作者自述分与当前代码实测；网页文本抓取完成不代表读过论文图表、图例与附录，条件缺失时如实标注未知。
- **版本与可比性**：公开方案的历史最高分未必对应当前代码版本；记录被引用结果的指标、数据划分、输入与量化/精度，仅在条件可比时宣称复现。
- **禁止未查清即弃用**：未读关键源码、未核对必要资产或未还原执行条件前，不得冒充“已比较”而否决某路线。

## 3. 资产卡点定位与精准拉取
- 区分磁盘大小、主存峰值、单卡显存与可选资产分支，不默认全量加载，也不漏核心依赖；单次前向探针成功不等于完整离线可交付。
- 仅缺 Kaggle 大数据集内个别权重/表时，传 `public_asset` 的 `files` 参数精准单文件拉取（避免整包下载数十 GB）；资源或规则确实不满足时及时止损并写清依据。
