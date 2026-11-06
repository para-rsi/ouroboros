# RSI Agent

用 Markdown Skill 指导 Agent 自主调研、实验和交付，再根据真实经历改进 P/M/U。当前默认执行入口是 **DeepSeek 模型 + DeepSeek Harness（DSH）原生 headless**。

这套代码由 zhitao-zeng 持续维护。入口：[Skill](skills/rsi-agent/SKILL.md)、[方法与来源](docs/design.md)、[DS＋DSH 接入](integrations/kaggle-auto/README.md)、[当前工具](docs/tools/README.md)、[Kaggle 提交和查分](docs/tools/kaggle.md)。

## 现在包含什么

| 部分 | 具体内容 |
| --- | --- |
| 研究方法 P | P7.1：读规则、Discuss、强公开方案和完整依赖，核实卡点后自主选择复现、组合或自研 |
| 经验 M | 随包只有 m000 空索引；任务可显式绑定自己的 Markdown 研究视图，启动时冻结 |
| 更新方法 U | U004：基于获准 H/R 和父 P/U 维护经验与提出改进；生成文字与验证收益分开 |
| DS＋DSH 执行 | 原生工具、JSON 事件、真实会话 ID、同会话恢复、原截止、候选与过程记录 |
| 公开调研与下载 | 实际搜索/网页读取、规则、Discuss 正文和评论、代码全文与版本、数据/模型/HF 下载及缓存 |
| Kaggle 交付 | 对接 kaggle-auto 的 Notebook 调试、文件/Notebook 候选、正式提交回执及查分 |
| 可选 Codex 对比执行 | 单独的[登录态执行辅助程序](integrations/codex/README.md)，不替换默认 DSH |

方法版本是 `0.6.1-candidate / p007.1-candidate / u004-candidate`。Skill 的研究、记忆和更新规则仍是 Markdown，不把它变成固定比赛流程。代码只处理模型执行、工具通信、恢复和交付边界。

## 架构与代码归属

```mermaid
flowchart TD
    K[kaggle-auto：任务、数据、预算、Notebook、提交与查分] --> A[rsi-system-agent：DSH 执行、冻结 P/M、恢复与候选]
    A --> P[本仓 Markdown Skill：P / M / U]
    A --> S[rsi-skills：完整技能目录、按需读取]
    A --> C[本仓工具客户端 / MCP]
    C --> R[本仓研究服务：搜索、Discuss、代码和资产]
    C -.显式绑定时.-> G[部署方的远程 GPU / 中途交付服务]
    K --> W[rsi-system-workflow：独立流程框架]
```

四仓库保持分工：[rsi-system-agent](https://github.com/para-rsi/rsi-system-agent) 管任务内研究；[rsi-skills](https://github.com/para-rsi/rsi-skills) 管共享方法；[kaggle-auto](https://github.com/para-rsi/kaggle-auto) 管平台和正式提交；[rsi-system-workflow](https://github.com/para-rsi/rsi-system-workflow) 是独立对照框架。本仓不复制后两者的调度和发布实现。

DSH 是执行 Agent 的 Harness；`anthropic-messages` 是当前模型路由的传输协议，两者不是同一层。兼容模块 `rsi_agent.bridge` / `rsi-agent-claude` 仍供已经注册的 Claude Code 调用使用，不能把那种运行记成 DSH。已有任务继续使用其原来的冻结入口。

## 安装与启动

需要 Linux、Python 3.11+、uv，以及已安装的 **DSH 0.2.1-rc.5** 和其要求的 Node 运行时。DSH 安装以[官方项目](https://github.com/deepseek-ai/deepseek-harness)为准；本仓不附带客户端安装或账号。

```bash
git submodule update --init --recursive
uv sync --locked
uv run rsi-agent --write-engine-config /tmp/rsi-agent-engine.json
```

配置生成不调用模型。DSH 不在 PATH 时，用 `--dsh-command` 传已安装程序的 argv；完整示例见[执行接入](integrations/kaggle-auto/README.md)。模型、端点、Key、原截止由本次任务提供。

若需要本仓研究服务，另装 `uv sync --locked --extra research`，再按[工具部署](docs/tools/README.md)注册工作区、启动服务、配置 MCP。工具不是只列在文档里：研究服务源码位于 `integrations/kaggle-auto/host_tools/`。GPU 服务、训练环境和平台凭据仍需部署方实际提供。

在准备好的 kaggle-auto 仓库启动：

```bash
./run_kaggle_auto.sh --request /path/to/private-request.json \
  --engine-config /tmp/rsi-agent-engine.json --runs-dir /path/to/local-runs
```

正式提交由外层执行；Agent 不另开发布链。中途反馈必须由任务明确授权并提供对应服务，不是安装本仓后默认开放。

## 学习怎样接上

研究任务内 P/M/U 冻结，T 可以根据获准观测调整。研究结束后，在单独授权的学习任务中，让 Agent 按 [U](skills/rsi-agent/references/learning.md)读取父 P/U 和真实 H/R，生成候选；随后把获准的 M 研究视图通过 `task.research_memory` 装入下一次新任务。详见[接入合同](integrations/kaggle-auto/README.md)。

本适配器执行 Kaggle 研究，不自动开启学习实验、比较新旧 U 或晋升候选。U 不是调度程序，写出新 M/U 也不等于有效。比较方法和接受条件见[效果评价](skills/rsi-agent/references/evaluation.md)。

## 记录与验证

任务工作区保存原生会话、检查点、实验修订与候选，并生成 `manifest.json`、`trace/events.jsonl`、`experiments/index.jsonl`、`submission/manifest.json`、`summary.md`。恢复沿用原会话、版本和绝对截止，不重置研究预算。

Git 发布代码、方法、当前使用说明、测试和空经验模板。真实实验记录、成绩、分析、学习所得 M、账号配置、数据和模型留在任务工作区。旧实验批次脚本、过往方法包和比赛专用发布特例不作为当前接入依赖。

```bash
uv run python -m unittest discover -s tests -v
uv build --wheel
git diff --check
```

四仓库兼容性由 CI 检查实际提交及锁定依赖；离线测试证明接口行为，真实调用检查证明相应连接，比赛效果必须以正式结果验证。合入遵守 [main 分支审批规则](.github/MAIN_BRANCH_POLICY.md)。
