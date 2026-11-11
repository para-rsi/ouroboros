# Pi 原生接入

`rsi-agent-pi` 使用 Pi 1.4.0 原生 CLI，接受与 CC / DSH 相同的 kaggle-auto task/result/workspace 文件协议，复用方法冻结、显式 M、候选文件固定和宿主工具客户端。不安装或更改全局 Pi 配置。

## 生成入口

部署方提供已安装的 Pi。它不在 PATH 时，用 argv JSON 指定入口：

```bash
python -m rsi_agent.pi_bridge --write-engine-config /tmp/pi-engine.json \
  --pi-command '["/absolute/node","/absolute/pi/dist/bundle/cli.js"]'
```

配置生成不调用模型。实际执行的模型、Messages 根地址、Key 环境变量和 UTC 绝对截止由 TASK 提供。可选 `task.pi_model_options` 支持 `maxTokens`、`contextWindow`、`reasoningEffort`；比较执行器时应显式使用相同模型和资源条件，而不是依赖各客户端的不同默认值。

## 连接同一套工具

任务继续使用通用的 `task.mcp_servers`：

```json
{"mcp_servers":[{"serverName":"research","transport":"stdio","command":"/absolute/project/.venv/bin/python","args":["-m","rsi_agent.tools","--workspace","/absolute/task","--serve"],"cwd":"/absolute/task","toolCallTimeoutMs":300000}]}
```

适配器把这份连接转换到任务自己的 `.engine/pi-home/mcp.json`，以 `direct` 暴露全部已登记工具，并显式启用 `builtin:mcp` 和相应 `mcp__SERVER__*` 工具。禁用其他扩展不应同时关闭 MCP；仅在连接预检中列出工具还不够，实际原生调用也需要启用它们。

模型配置只保存 `${KAGGLE_AUTO_API_KEY}` 引用。任务使用独立 Pi 配置、登录和会话目录，不加载全局扩展、额外 Skill 或上下文文件。冻结的 rsi-agent 和 rsi-kaggle-ops 通过任务发现提示按需读取。

搜索、网页、Kaggle 规则/讨论/源码、公开来源快照、资产下载、GPU 与中期反馈沿用[同一工具服务](../../docs/tools/README.md)。`rsi-agent-tools` 命令客户端也可用于排错；它没有单独的资源权限或提交额度。GPU 和平台发布仍须由部署方提供实际服务。

## 会话、截止和交付

首次创建原生 UUID，并使用任务专属 session 目录。恢复核对 task、执行器版本、冻结输入和实际持久化会话；原会话丢失时停止，不使用 `--session-id` 自动创建一个替代会话。已完成任务恢复只返回保存的候选。

退出 0、原生 session、正常结束事件与真实有效候选共同决定完成。模型错误或原截止到达不因候选文件存在就算通过；故障时仍保留已有候选。Pi 的使用量按原生返回记录，不把缓存或思考子项重复相加。

适配器不提供 CC 的 fixed-deadline 连续研究调度；当前 Pi / DSH 是自主完成、受原总截止约束的可选入口。工具对齐不代表完整长时调度或研究效果已经公平对照。

实际记录：`.engine/pi.jsonl`、`.engine/pi-mcp-preflight.log`、`.engine/checkpoint.json` 与原生 `.engine/pi-home/sessions/`。候选格式、Notebook 网关和回执边界见冻结的 task-guide.md。
