# Gen2 研究 Host

Host 固定数据尺、预算、制品与终选。研究角色自行安排调研、开发和实验。入口独立于旧 Director，开赛复用 `adversarial_split_check`，封箱复用 `pre_deadline_selection_audit` 的终选核销。

## 从仓库运行

```bash
PYTHONPATH="$PWD:$PWD/integrations" python -m gen2_harness.selfcheck /path/to/workspace RETURN.json
python scripts/gen2_traffic_precheck.py --full-lock
python scripts/gen2_traffic_precheck.py --arm-a-command-json /path/to/outer-u-argv.json
```

`RETURN.json` 接受 `line_id`、`artifact`、`entry` 和可选的 `evidence` 相对路径列表。目录交付的 `entry` 相对于制品目录，单文件交付使用原文件名。Host 固定制品和原始证据，并为四件套回执填入真实父本、锁与入口哈希、验证成本和评分。`Evaluator` 的可信领域适配器负责解析冻结制品、识别机制与家族，并通过独立裁判计算 `Evidence`。安装使用源码路径，仓库的旧 wheel 入口保持独立。

## 执行器和网关

`NativeExecutor('codex' | 'pi', audit_root)` 提供 `isolated_launch(role_spec, sandbox_cfg)`、`resume(session_id, prompt)` 和 `collect_receipt()`。`RoleSpec.command` 指向命名空间内的程序。Pi 1.5 的 Anthropic Messages 设置使用独立 Pi home、显式工具列表和 `--session-id`。Codex 使用 Responses 和原生 thread ID。续接复用同一适配器及其隔离会话目录。每次调用保存提示词、未截断的标准输出和错误流、隔离回执及工具清单。Codex 的网关接线提供 `tool_inventory()`，返回该角色模型请求中实际公开的工具名。

`SandboxConfig.readonly` 映射命名空间内的单层挂载名到 Host 允许的路径。`workspace`、`private_state`、所有只读来源和受保护根必须彼此独立。Linux 用户、挂载、PID 和网络命名空间应用于角色及其本地子进程。模型流量只经专用 Unix 套接字和命名空间内的回环转发。实际网关部署方负责强制目标地址、模型预算和凭据。挂载、环境和网络探针失败时启动失败。预检覆盖 CPU 下的模拟 GPU 子进程。实卡与远程 GPU Broker 接入需单独验证同一隔离边界。

## 研究记录与运维

`write_briefs` 接收共用开发数据的真实 `(group, residual)`，生成数据误差简报和 GM 备忘录。Host 将结构化 `research_refs` 绑定到误差 ID。限时探索槽使用冻结父本谱系和可信机制分类，复验按同一制品记录。校准按父本、锁和尺配对，八对以下或同向率低于 70% 时，代理分没有晋升资格。公开增量依赖其合法来源，自研增量依赖相同父本的匹配消融记录。

`CANARIES.json` 随回执刷新。`record_submission(ledger, candidate_id, receipt_ref)` 由可信交付插件在拿到实际回执后登记，离线预检使用明确标记的 mock 回执。`host_tool(module, name)` 加载部署方指定的 Host 侧回调。`request_help(root, task, line, summary, hook=...)` 追加兼容的 `control/HELP_REQUESTS.jsonl`。Host 传入脱敏摘要，可选回调收到已落盘的请求，供现有协调器消费。

## 交通流回放

预检读取封存锁、T0 和共同开发输入，并用原裁判在临时目录复跑一个队列窗口的完整和截断视图。A 使用旧 Outer U 的真实网关参数，预检只核查命令。B 使用本地假网关和合成评分走通回执、复验、按哈希晋升和终选。正式运行仍需提供 A 实际启动参数、实网关回执、两臂隔离和预算证据，以及考场要求的盲化与宿主日志。
