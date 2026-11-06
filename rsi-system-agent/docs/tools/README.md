# RSI 工具总览

本页整理自主研究、公开资料、数据/模型、计算、经验更新与 Kaggle 交付的实际工具入口。沿用四仓库分工，源码在所属仓库维护；本仓库提供用法与固定版本链接，并已将真实研究宿主实现、依赖配置和测试迁入 [research-host/](../../research-host/README.md)。

**当前四仓库接入与研究宿主是两套运行接口，代码均在本仓库。** 接口检查不能代替具体部署中的真实平台联调。工具清单也不能证明某台机器的 worker 或服务此刻存活。

| 阅读入口 | 内容 |
| --- | --- |
| [Kaggle 提交与查分](kaggle.md) | 文件 / Notebook 候选、正式提交、查分、额度和未知回执恢复 |
| [旧实验宿主工具](legacy-host.md) | MCP、Discuss、代码全文、资产、GPU、3LC、装载与交付接口 |
| [工具目录 JSON](catalog.json) | 实现归属、源码位置、可用范围和副作用，便于按名称检索 |

## 现在每一层负责什么

```mermaid
flowchart TD
    A[Agent：读文件、写代码、运行命令、选择研究路线] --> B[rsi-system-agent：原生会话、P/M、恢复与候选]
    B --> S[rsi-skills：技能目录、按需读取、发现与检查脚本]
    B --> K[kaggle-auto：数据、Notebook工具、预算、正式提交和查分]
    L[历史实验宿主：MCP、GPU/3LC请求、M/U实验] -.接口待逐项对齐.-> K
```

| 能力 | 当前入口 / 实现归属 | 作用及边界 |
| --- | --- | --- |
| 文件、命令与本地计算 | 原生 Claude Code 工具、项目 Python 环境 | 检查数据、写解法、训练与分析；共享原预算 |
| 原生 Agent 调用 | 本仓库 [bridge.py](../../integrations/kaggle-auto/bridge.py) | 传递任务、固定模型/方法、保存原生会话；本次不更换模型或调用模型 |
| 共享技能发现与读取 | `rsi_skills.install/open_snapshot`、冻结的 `.rsi-runtime.py` | 先名称/描述，按需读正文和资源；读取事件不证明采纳 |
| 公开最佳方案、方向与最佳版本 | `rsi-kaggle-open-sota/scripts/discover.py` | 带时间与扫描覆盖范围的公开候选；不将最新版自动当最高分版本 |
| 代码源文件取得 | `KAGGLE_AUTO_TOOLS notebook-source` | 下载公开代码和依赖声明，不运行；支持固定版本号与运行 ID |
| 数据准备与共享缓存 | kaggle-auto `scripts/data_cache.py`、`source_inputs.py` | 准备官方输入；缓存完整性与当前官方版本是两个判断 |
| Notebook / Dataset 调试上传 | `KAGGLE_AUTO_TOOLS notebook-push/dataset-push` | 真实平台写入；归属于本次操作 ID 和预算 |
| Notebook 状态 / 输出 | `KAGGLE_AUTO_TOOLS notebook-status/notebook-output` | 精确查询调试操作；COMPLETE 后确认目标输出文件存在 |
| 文件候选与 Notebook 候选 | `.engine/solver-result.json` → 框架结果 → kaggle-auto | 研究者交付候选；正式提交由外层负责 |
| 正式比赛提交 | kaggle-auto `scripts/runtime.py`、`kaggle_gateway.py` | 使用原任务的冻结产物与额度，保存 submission ID |
| 只读查分 | kaggle-auto `scripts/submissions.py` | 按 run ID 或 competition + submission ID 查询，不启动研发 |
| 过程与产物记录 | 本仓库 [artifacts.py](../../integrations/kaggle-auto/artifacts.py)、kaggle-auto 产物合同 | 原生事件、实验索引、候选身份、正式提交回执分别保存 |
| 运行、恢复与外层健康检查 | 本仓库适配器；kaggle-auto 运行 / campaign / process 工具 | 沿用身份、版本和绝对截止，不续预算 |
| 搜索、完整 Discuss、模型下载、远程 GPU / 3LC、M/U 实验 | [旧宿主接口](legacy-host.md) | 已迁入的真实能力；实现已在 research-host/；使用时显式部署对应 worker，不自动接管旧实验 |

共享技能中含方法文本和部分辅助脚本；Skill 本身不提供账号、GPU 服务、运行器或提交权限。

## 固定的源码入口

外部接口参考版本（实际依赖以 gitlink 和锁文件为准）：

| 仓库 | 版本与用途 |
| --- | --- |
| rsi-system-agent | [当前适配器](../../integrations/kaggle-auto/README.md) |
| rsi-skills：框架实际锁定 | `3c451acb8cf581fa8fda6b59221e50929ac5e7df`；[源码目录](https://github.com/para-rsi/rsi-skills/tree/3c451acb8cf581fa8fda6b59221e50929ac5e7df) |
| rsi-skills：本次查看的上游 main | `05263b9d73ec5eb27b526af7f10d1c32b04895f6`；不是本框架自动升级后的版本 |
| kaggle-auto：本次查看的上游 main | `d67d206f917a095f5a6aee95f50c38599b8144a8`；[引擎/平台协议](https://github.com/para-rsi/kaggle-auto/blob/d67d206f917a095f5a6aee95f50c38599b8144a8/docs/engine-adapter.md) |

当前技能 gitlink 以 `git ls-tree HEAD rsi-skills` 为准；恢复使用原冻结快照，不自动取上游 main。子模块仍保持原锁定；主方法已切到 P7.1/U004，并使用新的 strategy 标识。旧运行仍沿用其原冻结配置。

## 框架当前锁定的共享技能

| 技能 | 入口 / 用途 |
| --- | --- |
| `rsi-using-skills` | 从完整名称/描述选择要读的方法 |
| `rsi-validation-design` | 划分、特征可用性与泄漏 |
| `rsi-tabular-modeling` | 表格模型与特征实验 |
| `rsi-error-analysis` | 错误与改动假设 |
| `rsi-experiment-review` | 候选比较、失败分母、继续或停止 |
| `rsi-artifact-check` | ID、数值、格式与候选一致性 |
| `rsi-kaggle-open-sota` | 公开候选、方向、最佳版本和榜单位置估算 |
| `rsi-solve-tabular-task` | 组合表格任务的方法 |
| `rsi-kaggle-optimize` | 公开方案、讨论、实验与私有交付的方法 |
| `rsi-improve-solution` | 根据解法与历史组织下一轮改进 |

上游较新的 `rsi-kaggle-reproduce` 及两阶段 baseline/optimize 需相应框架/控制器版本支持；列出源码不代表当前 Agent 已启用。特定打榜组合中的公开基线策略与P7.1 自主研究方法不是同一版本，不把它们混装进一个冻结对照。

## 查目录与读取

在框架源码部署中安装锁定依赖，按已有[接入说明](../../integrations/kaggle-auto/README.md)生成描述。以下安装与配置准备本身不启动比赛：

```bash
git submodule update --init --recursive
uv sync --locked
uv run rsi-agent --write-engine-config /tmp/rsi-agent-engine.json
```

任务启动后，由 Agent 读取本次冻结库，命令中的路径相对其任务工作区：

```bash
python .engine/frozen/library/.rsi-runtime.py read rsi-kaggle-open-sota \
  --events .engine/skill-events.jsonl --scope agent
```

公开发现脚本从实际冻结的技能路径调用；输出放任务工作区：

```bash
python /path/to/frozen/rsi-kaggle-open-sota/scripts/discover.py \
  https://www.kaggle.com/competitions/COMPETITION/leaderboard \
  --top 10 --max-pages 3 --output-dir /path/to/task/kaggle-discovery
```

命令只说明入口；具体比赛、数据许可、模型/GPU、预算、网络与账号由本次任务提供。没有凭据或服务时报告缺口，避免把工具不可用写成公开方法无效。
