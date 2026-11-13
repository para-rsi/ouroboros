# CC＋DeepSeek 主线接入 kaggle-auto

默认命令 **rsi-agent 使用 Claude Code（CC）执行任务指定的 DeepSeek 模型**。完整边界与代码地图见[系统架构](../../docs/design.md)。模型与执行器分别记录：使用 CC 不代表使用 Claude 模型，使用 DeepSeek 不代表执行器是 DSH。可选 DSH 原生路径见 [dsh.md](dsh.md)，命令为 rsi-agent-dsh；它不替换主线或既有实验。

## 安装、生成配置与启动

需要 Linux、Python 3.11+、uv、实际安装的 Claude Code，以及任务的训练环境。CC 需支持 bare、stream-json、MCP 配置和原生 session/resume；本项目实际使用过 2.1.283 / 2.1.299，部署时记录并保留自己的版本。

```bash
git submodule update --init --recursive
uv sync --locked
uv run rsi-agent --write-engine-config /tmp/rsi-agent-engine.json

# 固定已安装 CC 入口；该参数会进入生成的描述
uv run rsi-agent --write-engine-config /tmp/rsi-agent-engine.json \
  --claude /absolute/installed/claude
```

源码模式默认读取本仓 skills-config.json；wheel 安装默认读取实际安装的 rsi-skills 包。指定 --skills-config 时严格使用该文件，缺失即报错；恢复继续使用原冻结输入。

配置生成不调用模型。当前CC策略前缀为 rsi-agent-p008-u004-v1，固定实现和完整技能库；示意见 [engine.example.json](engine.example.json)，真实任务应重新生成描述。

在准备好的 kaggle-auto 仓库执行：

```bash
./run_kaggle_auto.sh --request /path/to/private-request.json \
  --engine-config /tmp/rsi-agent-engine.json --runs-dir /path/to/local-runs

# 同一任务恢复：原请求、描述、工作区、run ID 和绝对截止不变
./run_kaggle_auto.sh --request /path/to/private-request.json \
  --engine-config /tmp/rsi-agent-engine.json --runs-dir /path/to/local-runs \
  --resume ORIGINAL_RUN_ID
```

kaggle-auto 的既有 named-engine 也调用本主线 bridge；需要明确版本及安装路径时使用生成的 engine-config。DSH 必须使用其单独生成的描述，不能在恢复中交换两种执行器。

模型名、Messages 根地址、Key、预算和 UTC deadline_at 来自[引擎合同 v1](https://github.com/para-rsi/kaggle-auto/blob/d67d206f917a095f5a6aee95f50c38599b8144a8/docs/engine-adapter.md)。适配器只传本次 KAGGLE_AUTO_API_KEY 与相应模型路由，不读取其他账号；配置文件和命令参数不包含密钥值。

## 当前 Skill、经验与工具

启动时冻结 P008/U004、默认 m000 研究视图和 rsi-kaggle-ops。实际目录只有通用研究与 Kaggle 操作两个 Skill，候选格式与工具用法见随包的[任务接口](task-guide.md)。仅运行本次研究；T 可以调整，P/M/U 不自动修改或晋升。需要 M 时在引擎 TASK 的 task 扩展中明确提供：

```json
{"research_memory":{"path":"/absolute/approved-research-memory","version":"YOUR_MEMORY_VERSION"}}
```

目录应有 INDEX.md，只包含获准的普通 Markdown 研究视图。它会被复制并冻结，实际版本写入检查点；不要传学习分析、其他分支结果、完整历史或模型。新任务可装入获准的新 M，恢复不替换原 M。U 的学习方法与源 H/R、父 P/U 由另一次获准任务提供，适配器不自动启动学习实验。

本仓[公开研究服务](../../docs/tools/README.md)提供真实搜索、Discuss、代码和资产。启动服务后，在引擎 TASK 的 task 扩展配置 MCP：

```json
{"mcp_servers":[{"serverName":"research","transport":"stdio","command":"/absolute/rsi-agent/.venv/bin/python","args":["-m","rsi_agent.tools","--workspace","/absolute/task","--serve"],"cwd":"/absolute/task","toolCallTimeoutMs":300000}]}
```

这是引擎 TASK 扩展，外层 request 的传递方式需按控制器版本核对。适配器生成严格 MCP 配置；CC 启动事件必须确认所需服务 connected，否则报 MCP_UNAVAILABLE 并结束，不让工具缺失被当成放弃公开方案的理由。stdio 子服务继承任务 cwd；需要指定其他 cwd 的服务应由部署方提供实际启动程序。连接元数据不含凭据。

文件、Bash 和代码编辑来自 CC 原生工具。KAGGLE_AUTO_TOOLS 与 socket 来自外层，提供 Notebook 源码、调试上传、状态和输出；正式提交及按 ID 查分见 [Kaggle 交付](../../docs/tools/kaggle.md)。GPU/MID 客户端依赖已注册资源服务；本仓研究服务不提供 GPU 调度或中途发布。

## 原生版本与输出上限

部署使用明确的CC可执行文件路径，启动事件中的实际版本记录为checkpoint.native_version；同一研究恢复时若版本改变则停止。无需更换全局CLI。

研究模型单次输出可由引擎TASK的task.cc_model_options指定，例如 `{"maxTokens":16384}`；这不是比赛解题模型的大小或显存。未指定时沿用客户端默认，模型用量元数据中的maxOutputTokens不作为HTTP实发参数证明。

遇到已识别的HTTP400“max_tokens请求大于上游允许值”时，适配器保留原失败、候选与截止，降低到该回复明确给出的上限，最多续接原session一次。限制写入.engine/output-token-recovery.json并随同一任务恢复；再次拒绝、认证/配额错误或截止已到时不继续重试。不会切换模型、账号或续预算，也不把所有任务固定为4096。原生事件保留错误，上限恢复事件只写类型、数值、session及时间，不复制提示或凭据。

## 会话、原截止和交付

每个任务使用独立 HOME 和原生 session UUID，首次 --session-id，后续 --resume 原 UUID。检查点记录任务、代码、冻结文件和原生进程；已完成恢复只返回已有结果。原进程还活跃、缺少检查点、任务或冻结材料变化时拒绝另起研究。升级源码不替换正在运行的冻结任务。

CC普通任务默认 --research-stop-policy agent-decides，允许研究者在有效交付后自主完成。固定时长对照使用单独生成的描述：

```bash
uv run rsi-agent --write-engine-config /tmp/rsi-agent-fixed.json \
  --research-stop-policy fixed-deadline --delivery-reserve-seconds 3600
```

若任务总预算为61200秒，这个配置将原总截止前3600秒作为研究截止，最多16小时用于研究与其准备，另留1小时交付。前置准备、等待计算和故障仍按原合同计时；这不承诺16小时纯模型思考或独占GPU。预留必须为正且小于任务原总时限；恢复使用同一绝对截止，不能重新获得16小时。配置与策略版本记录该规则，固定时长和自主完成的描述不能混用。现有冻结任务保持原实现，不原地升级。

固定对照中的 solver-result.json 是当前有效候选检查点；正常完成一个CC回合后，适配器自动 --resume 原session，直到研究截止。候选文件保持不可变，新版本用新路径；后续候选缺失或未完成时保留上一有效版本。在截止时终止研究进程，交给外层提交最后有效候选。中途Notebook调试权限与正式提交名额仍由kaggle-auto控制，不因保存检查点增加提交次数。

目标为超过公开水平的任务在task内声明`research_objective: exceed_public_frontier`，使用已绑定fixed-deadline和交付预留的引擎描述；配置不一致时在启动研究模型前拒绝。原生S/I/D对照入口统一要求fixed-deadline，不依赖研究者在自由文本中自行解释是否可以提前完成。

普通自主任务中，原生回合正常退出、候选有效但状态仍为running时，适配器最多续接一次同会话收尾。该回合只核对已有产物、检查点与后台作业并明确完成或失败，不新增实验、训练或修改预测；截止不变。仍为running时报INCOMPLETE_HANDOFF，显式failed报AGENT_REPORTED_FAILED，保留已有候选。进程异常退出不使用这个收尾通道，也不因存在候选自动标记完成。

已识别的连接重置返回PROVIDER_TRANSPORT_INTERRUPTED、resumable=true和退出码75。提供自动续接的部署须先核对原检查点与已有作业，沿原会话和截止重试；这与仅修正交付状态的收尾回合分别记录。认证、配额和其他提供方错误不因该标记自动重试。

认证失败、明确额度耗尽和提供方请求失败分别记录；有候选也会标明研究中断，不伪装成完整研究窗口。普通429或网络故障不会变成额度耗尽。研究客户端和本仓研究服务同时读取 .engine/research-window.json 的研究截止；外部GPU/MID部署也应绑定同一研究截止，不能占用交付预留继续研究。此固定窗口选项当前属于CC入口，可选DSH保持其现有原生协议和结束行为。

停止信号与原绝对截止终止本次进程和可见本地后代；远端作业截止由资源服务负责。普通 429/网络错误不冒充额度耗尽，失败与已取得候选保留。这是会话和环境控制，文件/网络沙箱及硬资源限额由部署方提供。

| 路径 | 实际内容 |
| --- | --- |
| .engine/checkpoint.json | 身份、实际 P/U/M、执行器、session 与启动记录 |
| .engine/research-window.json | 停止规则、原总截止、研究截止、交付预留、调用次数与中断原因 |
| .engine/task.json | 原任务合同 |
| .engine/home/ | 此任务的 CC 会话 |
| .engine/mcp.json | 仅本次明确提供的工具连接 |
| .engine/claude.jsonl | 脱敏原生事件、真实工具调用和用量 |
| .engine/solver-result.json | Agent 原子写入的候选 |
| .engine/candidates/ | 适配器固定字节的文件副本 |
| RUN_STATUS.md / EXPERIMENTS.jsonl / RESULT.md | T、实验修订、失败、成本、作业与交付说明 |

[prompt.md](prompt.md)规定候选格式；[artifacts.py](artifacts.py)维护 manifest、trace、实验索引、提交清单与摘要。正式 submission ID 只来自外层回执；复制 Skill、读到资料、工具成功、本地指标和正式成绩分别保留证据。

验证：uv run python -m unittest discover -s tests -v。接口检查、真实连接和比赛效果分别验收，不以短联调代替完整比赛或 M/U 收益。
