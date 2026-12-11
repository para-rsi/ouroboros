---
name: comp-literature-public-research
description: Use when searching arXiv/recent papers, running deep_research or paper_search citation snowballing, analyzing Kaggle notebooks/discussions, auditing SOTA baselines, or fetching assets via deep_research, paper_search, web_search, web_fetch, kaggle_read, public_sources, or public_asset.
---

# 文献、公开方案与讨论调研实战卡

## 1. 两阶段短词检索与 Deep Research（防漏跨任务突破）
- **工具分层**（如已注册）：
  - **`deep_research(question, seed_papers=[], domains=[])`**：Host 侧一键完成“中英短词拆解 → arXiv + OpenAlex 引文滚雪球 + 网页搜索 → 关键页抓取 → 隔离综合简报”，不污染主上下文；适合**开题扫盲**与**首轮剖析后的二阶段深挖**。
  - **`paper_search(query=..., citations_of=..., sort="date")`**：短词查 arXiv/OpenAlex，或对经典基线传 `citations_of` 做 **1-hop 正向引文滚雪球**，绕过关键词不匹配。
  - **`web_search`**：每条控制在 **4–7 词**（禁 15+ 词堆砌），中英各补 1 条。
- **两阶段节奏**：一阶段按**目标成本/主指标 + 年份**扫邻域突破；二阶段拆出量化瓶颈后脱离赛题缩写深挖子机制，够用即切回实验。

## 2. 核实一手源码、版本与图表条件
- **回到一手正文与源码**：区分组织者澄清、作者自述分与当前实测；摘要/抓页不等于读过图表附录，条件缺失如实标未知。
- **版本与可比性**：记录指标、划分、输入与精度；未读关键源码前禁冒充“已比较”弃用路线。

## 3. 资产卡点定位与精准拉取
- 区分磁盘、主存与单卡显存；单次前向探针成功 ≠ 完整离线可交付。
- 仅缺 Kaggle 大数据集内个别文件时，传 `public_asset` 的 `files` 参数单文件拉取，勿整包下载。
