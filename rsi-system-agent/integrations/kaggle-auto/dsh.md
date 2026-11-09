# 可选 DS＋DSH 接入 kaggle-auto

[系统架构](../../docs/design.md)中的可选命令 `rsi-agent-dsh` 使用 [DeepSeek Harness](https://github.com/deepseek-ai/deepseek-harness) **0.2.1-rc.5 原生 headless**。DeepSeek 模型通过该 Harness 的 `deepseek-official` provider 调用；当前支持任务指定的 `anthropic-messages` 路由。

模型和 Harness 分别记录。不是把 DS 模型接到 Claude Code 后标成 DSH；当前 CC＋DeepSeek 主线位于 [bridge.py](bridge.py)，主命令为 `rsi-agent`；`rsi-agent-claude` 是同一路径的显式别名。两者的策略身份不同，旧任务不在恢复时切换。

接入 DSH 必须使用本仓生成的 `--engine-config`。本文锁定的 kaggle-auto 版本，其 `named_engine('rsi-agent')` 调用 CC 主线 `rsi_agent.bridge`；只使用该别名不会自动切到 DSH。本分支没有修改上游控制器。

## 生成配置与启动

```bash
uv sync --locked
uv run rsi-agent-dsh --write-engine-config /tmp/rsi-agent-engine.json

# DSH 没有独立 PATH 命令时，绑定已安装的 Node 与 DSH 入口
uv run rsi-agent-dsh --write-engine-config /tmp/rsi-agent-engine.json \
  --dsh-command '["/absolute/node/bin/node","/absolute/dsh/lib/bin.js"]' \
  --dsh-version 0.2.1-rc.5
```

生成配置不会启动模型；运行时检查实际 `--version`。策略前缀为 `rsi-agent-dsh-p0071-u004-v1`，描述同时绑定当前实现、完整共享技能和原生 argv。DSH 配置使用上面的 rsi-agent-dsh 命令单独生成；engine.example.json 描述的是 CC 主线。

在 kaggle-auto 仓库使用原授权请求启动；恢复沿用同一配置、请求、工作区和 run ID：

```bash
./run_kaggle_auto.sh --request /path/to/private-request.json \
  --engine-config /tmp/rsi-agent-engine.json --runs-dir /path/to/local-runs

./run_kaggle_auto.sh --request /path/to/private-request.json \
  --engine-config /tmp/rsi-agent-engine.json --runs-dir /path/to/local-runs \
  --resume ORIGINAL_RUN_ID
```

外层按[引擎协议 v1](https://github.com/para-rsi/kaggle-auto/blob/d67d206f917a095f5a6aee95f50c38599b8144a8/docs/engine-adapter.md)提供 task/result/workspace 与 `KAGGLE_AUTO_API_KEY`。模型名、Messages 根地址、原 UTC `deadline_at` 和预算来自 TASK。密钥只作为进程环境提供，不写入 profile 或命令参数。

## 原生调用与恢复

底层实际命令为：

```text
dsh --profile headless --patch TASK_PROFILE --json -
dsh --profile headless --patch TASK_PROFILE --json --session-id ORIGINAL_DSH_SESSION -
```

第一次不传 session ID，让 DSH 创建真实的 `session-…`。适配器收到 opening session 事件就保存；恢复只传原 ID。未知会话、启动是否成功不明、原进程仍在、任务/方法变化时停止恢复，不新建对话冒充续跑。完成任务再次恢复只返回已有候选。

每次任务有自己的 `HOME`、`DSH_HOME` 和 `DSH_AGENTS_HOME`，不复用 Web 服务的会话、模型配置或其他账号。使用 DSH 自带 headless/base 工具与会话能力；Web 界面的插件和私有配置不自动复制。此处的环境隔离不等于文件/网络沙箱，资源隔离由部署方负责。

完成要求同时具备：原生退出 0、`turn_end.reason.kind=completed`、final 事件、同一 session，以及真实有效的候选。普通网络错误与 429 不自动记为额度耗尽；原始失败保留。原绝对截止或停止信号终止本次原生进程及可见本地后代；远端作业必须由绑定资源服务负责截止和停止。

## 冻结 Skill 和任务 M

首次将主 Skill、空 M 模板、执行说明及完整 rsi-skills 复制进 `.engine/frozen/`，冻结清单和版本保存在检查点。恢复核对原副本，不读取后来变化的方法包。

默认 M=m000。需要非空经验时，在引擎 TASK 的 `task` 扩展中显式绑定研究视图：

```json
{"research_memory":{"path":"/absolute/approved-research-memory","version":"YOUR_MEMORY_VERSION"}}
```

该目录必须有 INDEX.md，只含本次获准的普通 Markdown 文件；启动时复制并冻结。不要传完整历史、学习报告、其他分支结果或模型目录。实际 M 版本写入检查点，提示要求按该版本读取；没有绑定就使用空视图。

研究期间不修改 P/M/U。学习阶段由另一次获准的原生 Agent 任务按 Skill 执行，显式提供父 P/U 和真实 H/R；本适配器不自动生成、筛选或晋升学习候选。

## 实际工具连接

文件、Bash、代码编辑和会话能力来自 DSH 原生工具。搜索/Discuss/资产等通过本仓 MCP 客户端连接[实际研究服务](../../docs/tools/README.md)。引擎 TASK 的 `task.mcp_servers` 示例：

```json
{"mcp_servers":[{"serverName":"research","transport":"stdio","command":"/absolute/rsi-agent/.venv/bin/python","args":["-m","rsi_agent.tools","--workspace","/absolute/task","--serve"],"cwd":"/absolute/task","toolCallTimeoutMs":300000}]}
```

DSH 调用 `mcp__research__kaggle_read` 等工具；连接配置只含无凭据的服务元数据。适配器为每个 MCP 设置 `failOnStartupError=true`。新研究服务需要有效的工具绑定和存活记录；缺服务必须先修部署，不能把它写成没有公开方案。不要把上述引擎 TASK 扩展猜成外层私有 request 的顶级字段，应核对所用控制器的传递方式。

`KAGGLE_AUTO_TOOLS` 与 socket 由 kaggle-auto 提供，用于 Notebook 源码、调试上传、状态和输出。正式提交仍归外层，准确命令见 [Kaggle 交付](../../docs/tools/kaggle.md)。GPU 请求及 MID 客户端只连接任务已注册的相应服务；本仓公开研究服务不提供 GPU 调度或 MID 发布。

## 结果与可检查证据

| 工作区路径 | 内容 |
| --- | --- |
| `.engine/checkpoint.json` | 冻结身份、实际 P/U/M、原生 session 和启动意图 |
| `.engine/dsh-profile.patch.yml` | 任务模型、Key 变量名和 MCP 连接；无密钥值 |
| `.engine/dsh-home/` | 此任务的原生 DSH 会话 |
| `.engine/dsh.jsonl` | 脱敏事件、实际工具调用及用量 |
| `.engine/solver-result.json` | Agent 原子写入的当前候选 |
| `.engine/candidates/` | 适配器固定字节的文件候选 |
| `RUN_STATUS.md / EXPERIMENTS.jsonl / RESULT.md` | 当前策略、真实实验修订、失败、成本和交付说明 |

[提示](dsh_prompt.md)规定候选格式；[artifacts.py](artifacts.py)维护 manifest、trace、实验索引、提交清单和摘要。复制 Skill 不等于实际阅读；工具调用成功不等于采纳；本地指标不等于公榜成绩。正式 submission ID 只来自外层平台回执。

开发验证：`uv run python -m unittest discover -s tests -v`。原生与 MCP 的短调用可以检查连接，不证明比赛效果；完整训练、GPU、官方提交及 M/U 收益需各自验收。
