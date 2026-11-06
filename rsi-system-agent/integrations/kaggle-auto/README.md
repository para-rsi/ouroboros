# 将 RSI Agent 接入 kaggle-auto

本目录是 RSI 的引擎接入包：Claude Code 执行冻结的 RSI 研究方法，kaggle-auto 管理任务、截止、受控 Notebook 工具和正式提交。适配器使用 Python 3.11+ 与正式依赖 rsi-skills，部署在 Linux；求解另需支持 `--bare`、`--session-id`、`--resume` 的 Claude Code，以及任务所需的数据和训练依赖。

协议核对来源：[kaggle-auto 引擎协议](https://github.com/para-rsi/kaggle-auto/blob/8b79ed2791b7beb59abec6c18d9393a2e028623e/docs/engine-adapter.md)、[引擎实现](https://github.com/para-rsi/kaggle-auto/blob/8b79ed2791b7beb59abec6c18d9393a2e028623e/scripts/engines.py)、[监督进程](https://github.com/para-rsi/kaggle-auto/blob/8b79ed2791b7beb59abec6c18d9393a2e028623e/scripts/process.py)。核对提交 `8b79ed2791b7beb59abec6c18d9393a2e028623e`，内层协议 v1；不修改或导入上游代码。

## 准备并启动

先在本仓库执行 `git submodule update --init --recursive` 和 `uv sync --locked`，再生成本地配置（固定实际解释器、适配器路径和共享技能指纹）：

```bash
uv run rsi-agent \
  --write-engine-config /tmp/rsi-kaggle-engine.json
```

生成的配置等价于 [engine.example.json](engine.example.json)，声明仅支持 `anthropic-messages`。将本仓库固定到实际提交，并在部署记录中保存该提交、Claude Code 版本和训练依赖；方法或适配逻辑变化时使用新的 `strategy_version`（同步适配器 `STRATEGY`）。本版策略前缀为 `rsi-agent-p0071-u004-v3`，生成配置会合并主规则与共享库的指纹，通过 `--framework-fingerprint` 和 `--skills-fingerprint` 分别固定框架和共享方法。生成配置不会安装依赖、调用模型、启动比赛或发布镜像。

随后在已准备的 kaggle-auto 仓库中，使用本次已授权的真实请求：

```bash
./run_kaggle_auto.sh --request /path/to/private-request.json \
  --engine-config /tmp/rsi-kaggle-engine.json --runs-dir /path/to/rsi-runs
```

恢复沿用相同请求、配置、运行目录和原 run ID：

```bash
./run_kaggle_auto.sh --request /path/to/private-request.json \
  --engine-config /tmp/rsi-kaggle-engine.json --runs-dir /path/to/rsi-runs \
  --resume ORIGINAL_RUN_ID
```

外层负责传入协议规定的 `KAGGLE_AUTO_*` 环境变量。`claude` 必须在部署 PATH 上；也可在生成的 command 数组末尾加入 `--claude` 和已安装程序的绝对路径。本机 shell 联网调用先在同次调用中加载共享 `proxy.env`；适配器沿用外层传入的大小写代理变量与 no_proxy，不自行切换代理或覆盖私网直连配置。

## 实际加载与交付

首次运行将本框架的 `skills/rsi-agent/**/*.md`、`memory/**/*.md` 及其引用的接入说明、提示和配置示例复制到工作区 `.engine/frozen/`；正式依赖 rsi-skills 的完整内容单独冻结在 `.engine/frozen/library/`，包括 Python 辅助脚本、参考文件与可独立运行的读取器。当前方法为 0.6.1-candidate / p007.1-candidate / u004-candidate；本版只绑定仓库自带的 m000 空研究视图，不自动检索全机经验，也不提供任意外部 M 路径。检查点保存全任务摘要、各文件 SHA-256、适配器/提示文件指纹、版本和原生会话 UUID。恢复使用原副本，发现任务、适配器或冻结副本变化则拒绝续跑；旧原生进程仍活跃时不启动第二份研究。

[prompt.md](prompt.md) 要求执行者读取完整入口、P、执行规则、经验规则与冻结索引；实际读取和研究决策保存在原生会话及任务 H 中。复制文件只证明材料可达，不能单凭复制称 Agent 已加载。当前接入运行 P/M 研究，U 保持冻结；不在比赛中执行方法晋升或递归自修改。适配器不是旧 `solver_prompt` 的 P-only 导出。

| 工作区文件 | 用途 |
| --- | --- |
| `.engine/checkpoint.json` | 任务/方法指纹、原生会话与启动意图；不存 Key |
| `.engine/task.json` | 原始公开任务合同，恢复不改预算 |
| `.engine/home/` | 隔离的 Claude Code 会话存储 |
| `.engine/claude.jsonl` | Key 脱敏的原生事件日志；实际用量转发给外层 |
| `.engine/solver-result.json` | Agent 原子写入的研究结果 |
| `.engine/candidates/` | 适配器按内容摘要保存的候选副本 |
| `RUN_STATUS.md` / `RESULT.md` | T、H、验证、成本、作业与交付说明 |

文件候选先复制固定字节，再原子发布外层结果。外层继续执行格式、样本一致性、凭据及正式提交检查。Notebook 候选通过外层受控工具核验明确调试版本。适配器不验证模型质量，也不把自报指标当成独立确认。

所有调用继承同一个模型、端点和原 run-scoped Key；隔离 HOME 并剔除继承的其它模型账号变量。普通 429 或网络错误为失败；只有原生 `type=result` 事件中结构化 `error.code/type` 为 `insufficient_quota` 或 `budget_exhausted` 才报告额度耗尽，和所核对的上游监督进程一致。若当前 Claude Code 把网关错误转为纯文本，则无法可靠识别为额度耗尽，保留普通失败，不猜测或补发请求。

SIGTERM/SIGINT 保留最新候选并退出；截止停止原生进程及可见本地后代。子进程保留外层进程组，上游仍能整体终止。不得启动脱离进程树的作业；远端作业的截止和停止确认沿用外层受控工具。恢复只能接续既有会话，不能因会话文件缺失自动重开预算。若原生启动前后崩溃造成会话是否建立不明，明确恢复失败并保留现场，不自动重放。

这些是运行合同与进程控制，不构成文件或网络访问沙箱。CPU/GPU 分配、模型额度硬限制、正式提交权限和远端停止仍由部署与 kaggle-auto 提供。到截止前必须自行留出交付余量；适配器不另造时限或训练预算。

## 离线验证及后续范围

在本仓库运行：

```bash
uv run python -m unittest discover -s tests -v
```

测试用合成原生执行器检查输入传递、文件/Notebook 候选、固定副本、会话恢复、原预算、超时、中断、并发保护、冻结文件变化、路径越界、普通 429 与明确额度耗尽。没有真实模型调用或 Kaggle 请求。

本适配器的真实模型启动、真实比赛及 U 后继效果尚未在本次迁移中重跑；历史实验成绩来自另一个宿主。研究与学习工具的实现现已迁入本仓库 research-host/，原实验仍保留原方法与预算。下一步应在明确任务与小额预算下，检查当前网关兼容性、原生工具读取、真实验证及中断恢复，再做比赛联调。上游 goal 专用的 `startup_regression.py` 不能代替本引擎的启动验收。

## 共享技能的实际读取

主 Agent 启动时获得共享库的名称、描述和当前快照正文路径。根据当前问题自主选择技能（也可不选），通过 `.engine/frozen/library/.rsi-runtime.py read 技能名` 读取所选正文；`--resource` 用于所需参考。所有读取使用 `--events .engine/skill-events.jsonl --scope agent`。事件只说明读取器成功交付了内容，不说明模型采纳或产生研究收益。

共享库升级不改变已运行任务的冻结副本。重新生成配置会固定新库身份；沿用旧配置却在新任务中装入不同共享内容时明确失败。主研究规则和经验仍由 rsi-agent 拥有，不发布到共享技能库。

使用配置由本框架根目录 `skills-config.json` 维护，默认 `{"library_path":"./rsi-skills","selection":"auto"}`。路径相对配置文件；`--skills-config` 可显式指定部署配置。生成引擎描述时保存绝对配置路径和实际库指纹，在其它工作目录启动仍使用同一库。子模块提交锁定版本，不在使用配置中重写版本；已开始任务使用原快照，显式改变使用配置会拒绝恢复。wheel 部署须显式传入该配置，或预先在源码部署目录生成引擎描述。

## 原生输出规范 v1

适配器现在在自己的工作区维护 `manifest.json`、`trace/events.jsonl`、`experiments/index.jsonl`、`submission/manifest.json` 和 `summary.md`，不移动现有 `.engine/` 或候选目录。manifest 绑定原始 commit_id、run_id、比赛、预算与截止，记录方法 / 技能 / 适配器指纹。统一 trace 持续记录已发出的原生会话事件；原生日志与技能事件原样保留，归档记录遮盖本次模型 Key。

Agent 追加 `EXPERIMENTS.jsonl`，每行带稳定 experiment_id、状态、假设、改动、指标、决定、成本与相对产物路径；修订同 ID 不覆盖历史。适配器生成最新状态索引，保留失败，未报告实验明确为 not_reported / notes_only，非法记录标记 trace 不完整。恢复沿用原预算和检查点，已完成任务不重复生成；此前中断造成的缺口保持标记。

文件候选引用 `.engine/candidates` 的冻结字节与 SHA256；Notebook 仍交付操作 ID 和输出文件名。这里的 submission_id 为 null、state 为 controller_owned，正式 ID 只由 kaggle-auto 的平台回执记录。`ARTIFACTS.json` 声明供外层采集的原生路径；原生目录和外层哈希目录各维护自身视图，不互相覆盖。纯 Markdown 使用方式参见执行参考：由现有文件工具维护相同入口，不宣称具有自动采集能力。
