# Gen2 研究 Host

Host 固定输入、裁判、预算和交付制品。研究角色自行安排调研、开发和实验。开赛复用 `adversarial_split_check`，封箱复用 `pre_deadline_selection_audit`。

```bash
PYTHONPATH="$PWD:$PWD/integrations" python -m gen2_harness.selfcheck /path/to/workspace RETURN.json
python scripts/gen2_traffic_precheck.py
python scripts/gen2_traffic_precheck.py --arm-a-command-json /path/to/outer-u-argv.json
```

## 启动与执行

每次启动显式传入 `LaunchConfig(auth_mode="subscription")` 或 `LaunchConfig(auth_mode="gateway")`。部署方按这个选择绑定专用模型 Unix 套接字，认证留在可信接入端。`preferred_gpu_host` 默认是 `gpu52`，供调度端读取。`PlatformContract` 可声明 `kaggle`、`darvin` 或 `research`，并预留 `candidate`、`artifact`、`evaluator` 和 `evidence` 的适配器引用。

`OpeningInputs` 绑定封存输入清单、实际参与 split 检查的文件与配置，以及 T0 制品和开赛回执。Host 续开时重新校验这些身份，匹配后复用 split 结果。带封存 `REPLAY_POLICY.json` 的任务由 Host 从策略生成只读来源和禁读根，部署方可显式提供额外运行时挂载。

`NativeExecutor` 使用命名空间内的路径运行 `RoleSpec.command`。Pi 1.8.0 通过挂载的 Node 直接执行 bundle，Codex 使用独立挂载的可执行文件。可以用 `RoleSpec.extensions` 和 `RoleSpec.skills` 指定白名单中的 Pi 模块和名称唯一的原子 `SKILL.md`。原生会话续接同一执行器与隔离目录，以当轮终态确认成功。每轮保存提示词、事件流、隔离回执及工具清单。

Linux 用户、挂载、PID 和网络命名空间覆盖角色及其子进程。挂载检查比较设备号和 inode 祖先关系。模型流量经过专用 Unix 套接字与回环转发，部署方在接入端执行目标地址、工具和预算策略。

## 研究与交付

`RETURN.json` 接受 `line_id`、`artifact`、`entry` 和可选的 `evidence` 文件列表。目录包的 `entry` 相对于包根目录，单文件使用原文件名。Host 回执记录父本、裁判锁、制品类型、入口、SHA-256 和评分。区间和精确比较声明对应的尺名与冻结父本。校准使用领域规范化指纹和有方向的配对，单侧持平算作不一致，达到八对且同向率不低于 70% 后才采信代理尺。

`explore` 返回槽 ID，`launch` 与 `resume` 用它绑定回合，`evaluate` 用 Host 产生的 `execution_id` 接收制品。有效槽内的结果计入该槽的转化。`remeasure` 在有明确决策分支时复验同一件制品。同线相同指纹复用最初验收的制品。预算耗尽时 Host 自动封箱已验证的最优件，有不同家族的合格件时保留第二席。

`record_submission(ledger, candidate_id, send)` 复核 Host 暂存件后调用可信发送器。发送器接收暂存路径、制品身份及稳定的 `send_id`，重试按该 ID 幂等处理。返回的 `send_id` 和 `receipt_ref` 进入同一条交付记录。`CANARIES.json` 随账本刷新。`write_briefs` 从开发数据残差生成简报，`request_help` 将脱敏说明写入 `control/HELP_REQUESTS.jsonl`。

## 交通流回放

零 GPU 预检解析 Arm A 的旧启动参数，并以本地假网关验证真实 Pi 与 Codex 的启动、完成和续接。Arm B 用明确标记的合成分数检验研究和交付流程。真实 Traffic 裁判用外部临时目录对一个新冻结候选执行完整和截断的队列回放，Host 收取 `sealed-judge` 的探针回执。用 `--full-lock` 可核对封存数据和运行时的全部库存。

正式揭盲时，由裁判方把另一臂的同锁封箱回执和发布时点传给 `Host.judge`。其 `TrafficJudge` 从 Host 暂存的封箱制品运行封存回放、交付重建与评分，并将可信结果记入 Host 私有账本。该步骤使用裁判方单独分配的时限。
