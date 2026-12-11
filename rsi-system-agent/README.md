# RSI Agent

**CC（Claude Code）＋DeepSeek 是主线，Markdown Skill 决定怎样研究，工具负责把研究真正执行和交付。** 本仓维护 Skill、任务内执行适配和公开研究工具；Kaggle-auto 负责平台任务、原预算与正式提交。

由 zhitao-zeng 持续迭代。阅读入口：

- [当前架构与代码地图](docs/design.md)：谁负责什么、实际怎样调用、哪些能力需要外部部署。
- [Director 与独立研究实例](docs/director.md)：可选 S/I/D 任务入口、隔离、总预算与明确的未验收边界。
- [Gen 2 运行入口](scripts/gen2_run.py) 与 [纯管道 Wheel 构建](scripts/build_gen2_thin_wheel.py) 用于 Gen 2 执行、预算控制、模型中继和独立 `gen2_thin` 打包验证（旧第 1 代 `integrations/kaggle-auto/` 与 `scripts/launch_competition_rsi.py` 已归档退役）。
- [P/M/U 方法与论文来源](docs/method.md)：研究方法、经验与更新，以及各部分的采用范围。
- [部署启动器与研究树整理源码](deployment/README.md)：版本固定的本地部署与独立整理实现。
- [CC 主线接入](integrations/kaggle-auto/README.md)：安装、任务、M、工具连接、恢复和候选。
- [研究工具](docs/tools/README.md)与[Kaggle 交付](docs/tools/kaggle.md)：真实命令、源码和回执。

## 一眼看懂

```mermaid
flowchart LR
    K["kaggle-auto<br/>任务、原预算、正式提交"] --> A["本仓适配器<br/>冻结、启动、恢复、交付"]
    A --> C["CC＋DeepSeek<br/>自主研究与实验"]
    P["冻结 Skill＋M"] --> C
    C --> T["原生工具＋研究服务"]
    C -->|"有效候选"| A
    A -->|"交付"| K
```

P 是研究方法，M 是带来源和条件的经验，U 是怎样根据真实经历更新方法。S/E/O 是研究者承担的解题、评价和改进职责，不要求三个独立服务。方法版本为 `0.7.2-candidate / p010-candidate / u004-candidate`，随包 M 是空模板。

研究期间冻结 P/M/U，当前解法 T 可以依据本任务获准反馈调整。研究结束后，在单独授权的会话中按 U 复盘，产生候选并实际比较；批准的新 M 通过 task.research_memory 绑定到下一任务。本适配器没有自动触发连续学习的控制器。详见[已实现边界](docs/design.md)。

## 两个 Skill

- **rsi-agent**：通用 P/M/U，按问题调研、实验和复盘，不预置表格建模或组合研究流程。
- **rsi-kaggle-ops**：Kaggle 资料、资产、交付与回执，按需读取；脚本和工具继续提供实际操作能力。

主 Skill 的参考文件属于同一个入口。实际冻结目录和发现提示只暴露这两个 Skill；新版本是人工精简候选，效果尚待实验。旧任务继续使用原执行器与原冻结包，不原地迁移。

## 当前提供什么

| 能力 | 实际位置与边界 |
| --- | --- |
| 主 Skill 与经验方法 | skills/rsi-agent/ 的 Markdown；memory/INDEX.md 仅为空索引 |
| CC 主线执行 | rsi-agent / rsi-agent-claude：任务、原生会话、冻结 P/M、原截止、候选及事件 |
| Kaggle 操作 Skill | rsi-skills 子模块仅提供 rsi-kaggle-ops，按需读取、任务内冻结 |
| 搜索、Discuss、代码和资产 | host_tools/ 实际服务与 tools.py 的 MCP/命令客户端 |
| Notebook 与正式提交 | 对接 kaggle-auto；正式 submission ID 和公榜分来自外层回执 |
| 本地资产与资源发现 | `resources` MCP；主入口可按部署配置启动宿主资源服务，复用权重、数据与执行端只读引用 |
| 远程 GPU / 中途反馈 | 提供客户端；依赖本任务已登记的资源或交付服务 |

可选执行方式有各自明确入口：[DSH 原生适配器](integrations/kaggle-auto/dsh.md)使用 rsi-agent-dsh；[Pi 原生适配器](integrations/kaggle-auto/pi.md)使用 rsi-agent-pi，两者复用同一宿主工具协议；[Codex＋Astra 单回合对照助手](integrations/codex/README.md)需要单独准备工作区与登录态。它们不会自动参与 CC 主线，已有实验恢复沿用原执行器。

DeepSeek/Astra 是控制 Agent 的研究模型，工作区训练的分类器、检测器等属于任务解法 T。配置生成和安装本身不开展比赛研发。

## 安装与运行

源码部署需要 Linux、Python 3.11+、uv、已安装的 CC 和任务环境：

```bash
git submodule update --init --recursive
uv sync --locked
uv run rsi-agent --write-engine-config /tmp/rsi-agent-engine.json
```

CC 不在 PATH 时，加 --claude 指定入口。源码使用仓库 skills-config.json 与锁定子模块；安装本仓和依赖的 wheel 后，默认使用实际安装的 rsi-skills 包。显式 --skills-config 优先，配置缺失会报错。

若需要本仓研究服务，安装 uv sync --locked --extra research，再按[工具部署](docs/tools/README.md)注册工作区、启动服务并连接 MCP。研究者使用原生工具和已连接服务；账号、训练环境和资源由部署提供。

在准备好的 kaggle-auto 仓库运行已授权任务：

```bash
./run_kaggle_auto.sh --request /path/to/private-request.json \
  --engine-config /tmp/rsi-agent-engine.json --runs-dir /path/to/local-runs
```

模型、端点、Key、原预算与绝对截止来自任务。恢复不替换版本或续预算；Notebook 调试与正式提交分别记录。具体操作见[CC 接入](integrations/kaggle-auto/README.md)。

固定时长对照可在生成CC引擎描述时指定 --research-stop-policy fixed-deadline 和 --delivery-reserve-seconds：保存候选后继续原会话，在研究截止交出最后有效候选，并给平台交付留出原预算内的时间。普通任务仍默认自主完成；故障中断和已完成窗口分别记录，P/M/U不变。

## 四仓库分工

[rsi-system-agent](https://github.com/para-rsi/rsi-system-agent) 管任务内研究与本仓工具；[rsi-skills](https://github.com/para-rsi/rsi-skills) 管共享方法；[kaggle-auto](https://github.com/para-rsi/kaggle-auto) 管平台与正式提交；[rsi-system-workflow](https://github.com/para-rsi/rsi-system-workflow) 是独立的对照引擎。代码归属、入口和外部依赖统一在[架构文档](docs/design.md)维护。

## 记录与开发

任务工作区保存原生会话、检查点、EXPERIMENTS、真实候选与结果，并生成 manifest、trace、实验索引、提交清单和摘要。Git 只保存代码、方法、当前说明、测试与空模板；真实经历、成绩、M、凭据、数据和模型留在任务目录。源码更新不覆盖运行中的冻结实验。

```bash
uv run python -m unittest discover -s tests -v
uv build --wheel
git diff --check
```

安装包测试从干净的临时源码构建，在隔离环境中安装本仓与锁定依赖的 wheel，并以模拟执行器验证配置、冻结和交付。CI 同时验证本仓及四仓库接口；工程测试不能替代正式比赛或 M/U 效果评价。合入遵守 [main 分支审批规则](.github/MAIN_BRANCH_POLICY.md)。
