# RSI Agent

按任务自主选择研究方法的 RSI 框架。本仓库包含 Skill 与研究宿主代码：方法保持纯 Markdown，工程能力在独立的 research-host 中提供；同时保留现有 kaggle-auto 和共享 rsi-skills 接入。

入口：[主 Skill](skills/rsi-agent/SKILL.md)、[P/M/U 设计](docs/design.md)、[工具目录](docs/tools/README.md)、[宿主部署](research-host/README.md)、[Kaggle 提交与查分](docs/tools/kaggle.md)。

## 方法与工程能力

| 部分 | 源码与版本 |
| --- | --- |
| 当前主 Skill | [skills/rsi-agent/](skills/rsi-agent/SKILL.md)：0.6.1-candidate，P=p007.1-candidate，U=u004-candidate |
| 实验使用的原始冻结包 | [P7.1/U004 原包](research-host/control/baseline-completion-20261026/packages/p0071-autonomy-evidence-m0/skills/rsi-loop/SKILL.md)，保留原内容和安装身份 |
| 搜索、Discuss、代码/资产、GPU/3LC | [research-host/](research-host/README.md)，包含实现、配置入口及原回归测试 |
| M/U 装载与原生学习调用 | [baseline_learning.py](research-host/src/rsi_ml/baseline_learning.py)、[原生 runtime](research-host/control/housing-v3-ds41-20261023/ds41_runtime.py)；按 Skill 生成候选，不固定学习内容 |
| 冻结重放、Kaggle 发布和查分 | [runner.py](research-host/control/baseline-completion-20261026/runner.py)、[Notebook publisher](research-host/control/baseline-completion-20261026/code_notebooks.py) |
| 本仓 kaggle-auto 接入 | [integrations/kaggle-auto/](integrations/kaggle-auto/README.md)，已冻结并报告新的 P7.1/U004 方法身份 |

research-host 从原实验工程迁入可复用实现，代码根目录已改为本仓源码，机器依赖由配置提供。运行状态从空登记表开始，不导入原作业或原预算。外部账号、训练环境、数据和官方 3LC 插件由部署提供；实际比赛产物和生成的 M 仍在各任务工作区。

工程检查覆盖接口、冻结与恢复；真实任务效果、模型/GPU 环境和平台交付需要按任务单独验证。

## 四仓库架构与兼容性

```mermaid
flowchart TD
    K[kaggle-auto：比赛、外层预算、提交与查分] --> A[rsi-agent：任务内自主研究]
    K --> W[rsi-workflow：流程、评分与阶段内选择]
    K --> G[goal：独立基线]
    A --> S[rsi-skills：完整技能目录、按需加载]
    W --> S
```

箭头表示调用 / 依赖方向。框架仓库分别为 [rsi-system-agent](https://github.com/para-rsi/rsi-system-agent)、[rsi-system-workflow](https://github.com/para-rsi/rsi-system-workflow)；对外引擎名为 `rsi-agent` / `rsi-workflow`。共享方法由 [rsi-skills](https://github.com/para-rsi/rsi-skills) 维护，平台入口由 [kaggle-auto](https://github.com/para-rsi/kaggle-auto) 维护。

| 接口边界 | 规范的维护者 | 兼容性验证 |
| --- | --- | --- |
| 技能库 → 两个框架 | rsi-skills 的公开 API、配置、完整目录与冻结快照 | 整库临时安装、发现与按需读取、哈希防篡改、恢复测试 |
| 框架 → 平台入口 | kaggle-auto 的引擎协议 v1：descriptor、TASK、result / candidate | 同一运行时校验器 + check_engine 真实适配器离线执行 |
| 各层运行产物 | 各自产出；kaggle-auto 维护公共产物合同 v1 检查 | manifest、trace、实验索引、提交文件路径 / 哈希 / 身份关联 |
| Workflow 内部 | rsi-workflow 的 Pydantic 模型与导出 JSON Schema | Task / Plan / Execution / Evaluation 校验及 schema 同步检查 |

两个框架**各自**以 `rsi-skills/` submodule 锁定完整库提交，`skills-config.json` 只声明 `library_path: ./rsi-skills` 和 `selection: auto`；uv.lock 锁 Python 依赖。使用独立 Python 环境，允许锁定不同技能版本；对比实验应统一技能提交。先看完整名称 / 描述，再按任务或流程阶段加载正文，不固定技能白名单。框架拥有原生检查点，kaggle-auto 拥有外层原预算和正式 submission_id；`goal` 不依赖 RSI。

原输出目录保持不变，以 manifest 映射身份、版本和证据路径。commit_id 是批次身份，代码 SHA 另记。产物包括 trace、实验索引、提交清单和摘要；未知值、未上报实验、历史缺口须明确标记。恢复沿用原身份、原版本、原截止，升级不替换正在运行的冻结快照。

四库的每次 push / PR 都触发跨仓库 CI，测试当前提交的准确 SHA，结果直接显示在原仓库的 PR。校验实现集中在 kaggle-auto，各库只维护触发入口；上游入口以完整 SHA 锁定校验实现。`pinned` 将当前改动放进固定消费者组合，`candidate` 将当前改动放进候选组合（默认其他库 main）。技能库改动会同时注入两个框架；其余 pinned 检查保留框架各自的技能 gitlink。记录全部实际 SHA，临时覆盖不改正式依赖。稳定汇总检查名为 `RSI compatibility`，任一组合失败即失败；强制阻止合并还需在仓库分支保护中将它设为 required。结构或离线测试通过不代表真实模型、平台网络或比赛效果已经验证。

详细合同及验证命令统一见 [kaggle-auto 兼容性说明](https://github.com/para-rsi/kaggle-auto/blob/main/docs/compatibility.md)。各仓库只维护自己拥有的接口，不复制一套公共协议实现到技能正文。

研究宿主入口为 `research-host/rsi-host`，可以作为独立部署方式。选择 kaggle-auto 时由外层提交；选择研究宿主时由其已注册 runner 提交，不能对同一任务并行开启两条发布链。

## 安装与接入

需要 Python 3.11+、uv；实际执行研究还需要 Claude Code 和任务所需训练依赖。先递归克隆本仓库，已有 checkout 则初始化锁定的子模块：

```bash
git submodule update --init --recursive
uv sync --locked
uv run rsi-agent --write-engine-config /tmp/rsi-agent-engine.json
```

随后在 kaggle-auto 仓库启动已配置的任务：

```bash
./run_kaggle_auto.sh --request /path/to/private-request.json \
  --engine-config /tmp/rsi-agent-engine.json --runs-dir /path/to/local-runs
```

配置生成不调用模型。模型、预算、截止时间、恢复和提交边界见 [接入说明](integrations/kaggle-auto/README.md)。当前适配器冻结 P/M 并运行研究，不在比赛中自动晋升方法或执行 U 自修改；仓库的 `memory/INDEX.md` 是 m000 空索引模板。

使用研究宿主工程能力时，按[研究宿主安装与运行](research-host/README.md)准备其独立 Python 环境。其 tools、worker、学习装载和发布代码均已在本分支，外部配置与实时服务仍需按任务绑定。

## 方法与目录

| 入口 | 内容 |
| --- | --- |
| [主技能](skills/rsi-agent/SKILL.md) | 研究、执行、经验与更新的读取入口 |
| [设计](docs/design.md) | P/U/M 分工、研究与更新边界 |
| [经验规则](skills/rsi-agent/references/memory.md) | 经验来源、可用条件和冻结规则 |
| `integrations/kaggle-auto/` | 文件协议适配、会话恢复、产物视图 |
| `rsi-skills/`、`skills-config.json` | 本框架锁定的完整技能库与选择配置 |
| `tests/` | 离线适配器和产物回归测试 |

需要直接交给 Agent 使用时，从主技能入口按需读取其参考文件；开发过程不向用户的全局技能目录安装内容。

## 本地任务产物

每个适配工作区产出 `manifest.json`、`trace/events.jsonl`、`experiments/index.jsonl`、`submission/manifest.json`、`summary.md`，同时保留 `.engine/` 原生会话和检查点。`commit_id` 是批次身份，代码 SHA 单独记录；恢复沿用原任务、版本和预算。

实验记录、成绩、分析、轨迹、运行账本和生成的实际经验保存在任务工作区或本地忽略目录，仓库仅发布代码、方法、测试与当前使用说明。`memory/` 是空经验模板；安装本仓库不会读取任何历史研究结果。

## 开发验证

```bash
uv run python -m unittest discover -s tests -v
git diff --check
```

每次 push / PR 同时运行自身测试和四仓库兼容性检查。离线 fixture 仅验证协议与执行行为，不能作为真实比赛收益证据。改动通过 PR 交付，审批规则见 [main 分支规则](.github/MAIN_BRANCH_POLICY.md)。
