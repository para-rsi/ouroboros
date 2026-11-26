---
name: comp-literature-public-research
description: Use when searching arXiv/recent papers, analyzing Kaggle public notebooks or discussions, auditing SOTA baselines, or fetching missing dataset/model files via web_search, web_fetch, kaggle_read, public_sources, or public_asset.
---

# 文献、公开方案与讨论调研实战卡

## 1. 两阶段短词检索（防漏跨任务大突破）
- **严禁 15+ 词超长堆砌 query**（搜索引擎会过滤掉不含某缩写的跨任务新论文）；每条 query 控制在 **4–7 个词**，优先中英文各补 1 条。
- **一阶段（开题广度）**：直接围绕**目标成本/主指标 + 年份**（如 `fewer Toffoli gates 2026`、`cross-subject EEG 2026`）扫邻域近一年突破，不局限赛题名。
- **二阶段（选定路径 + 首轮剖析后必做）**：拆出真实量化瓶颈（如反计算清理占 30%、降水尾部误差大）后，脱离本赛缩写，针对**具体子机制**再跑 2–3 条短词深搜，够用即切回实验，不堆链接。

## 2. 核实一手源码、版本与图表条件
- **回到一手正文与源码**：区分组织者澄清、参赛者推测、作者自述分与当前代码实测；网页文本抓取完成不代表读过论文图表、图例与附录，条件缺失如实标未知。
- **版本与可比性**：记录引用结果的指标、划分、输入与精度；未读关键源码、未核资产或未还原条件前，禁冒充“已比较”弃用某路线。

## 3. 资产卡点定位与精准拉取
- 区分磁盘、主存、单卡显存与可选分支；单次前向探针成功 ≠ 完整离线可交付。
- 仅缺 Kaggle 大数据集内个别文件时，传 `public_asset` 的 `files` 参数单文件拉取，勿整包下载数十 GB。
