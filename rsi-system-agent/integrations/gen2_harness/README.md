# Gen2 研究 Host

Host 固定输入、裁判、预算和交付制品。研究角色自行安排调研、开发和实验。开赛复用 `adversarial_split_check`，封箱复用 `pre_deadline_selection_audit`。

```bash
PYTHONPATH="$PWD:$PWD/integrations" python -m gen2_harness.selfcheck /path/to/workspace RETURN.json
python scripts/gen2_traffic_precheck.py --hostname gpu16 --mount-alias /mnt/disk4/zengzhitao
python scripts/gen2_traffic_precheck.py --arm-a-command-json /path/to/outer-u-argv.json
python scripts/gen2_traffic_run.py --dry-run
```

## 启动与执行

发车可显式绑定 `LaunchConfig(auth_mode="gateway", executor="pi", preferred_gpu_host="gpu52", turn_seconds=60)`。认证支持 `subscription` 和 `gateway`，执行器支持 `codex` 和 `pi`。部署方按认证模式绑定专用模型 Unix 套接字，认证留在可信接入端。`preferred_gpu_host` 默认是 `gpu52`，供调度端优先安排 H100。单次原生回合同时受 `turn_seconds`、角色时限、轮预算和研究截止约束。`Deadline.run_end` 与 `seal_window` 管单场，例如 8 小时含 30 分钟封箱。可选的 `competition_end` 和 48–72 小时 `final_freeze_window` 单独控制最终送件。`PlatformContract` 可声明 `kaggle`、`darvin` 或 `research`，并携带适配器引用。

`OpeningInputs` 绑定封存输入清单、实际参与 split 检查的文件与配置，以及 T0 制品和开赛回执。Host 续开时重新校验这些身份，匹配后复用 split 结果。带封存 `REPLAY_POLICY.json` 的任务由 Host 从策略生成只读来源和禁读根，部署方可显式提供额外运行时挂载。

显式绑定 Pi 时，`PiPreset` 使用 `/mnt/zt/disk4/runtimes/pi-1.8.0` 和 `node-v24.21.0`，由沙箱内的 Node 直接执行 Pi bundle。六个默认原子 Skill 逐目录只读挂载。设置 `PiPreset(tabular=True)` 可加表格 Skill，`competition_skills` 和 `extension_groups` 从预设中的条目选择题型 Skill 和官方扩展。四个组合流程 Skill 排除在挂载范围之外。Codex 使用独立挂载的可执行文件。原生会话续接同一执行器与隔离目录，以当轮终态确认成功。每轮保存提示词、事件流、隔离回执及工具清单。

Linux 用户、挂载、PID 和网络命名空间覆盖角色及其子进程。挂载检查比较设备号、inode 祖先关系和显式登记的同源别名。宿主家目录的子路径须逐项经 Host 放行，凭据目录始终禁止挂载。原生事件由 Host 持有的 Unix 流管道接收，首个合法终态决定回合结果。模型流量经过专用 Unix 套接字与回环转发。

通用沙箱默认 4 核、16 GiB 内存、1 GiB 共享内存、2 GiB 根 tmpfs。Traffic 生产默认 16 核、64 GiB、16 GiB、16 GiB，分别可用 `--cpu-cores`、`--memory-gib`、`--shm-gib` 和 `--root-gib` 覆盖。Host 使用 user scope 的 `MemoryMax`，无可用 scope 时使用进程级 `prlimit`。单卡任务按物理卡号分配 CPU 核片，并只挂载所选 NVIDIA 设备和控制节点。实际策略、显存和线程数写入只读 `/policy/RUNTIME_ENV.json`。PID 命名空间的 init 回收被收养的子进程。

Traffic 将单场缓存挂载到可写 `/scratch`，优先使用 `/mnt/zt/local/gen2-scratch/`，不可用时使用本机 `/tmp`。冷启、续接和换卡共用该目录，单场退出时清理。研究机绑定 H100 和 `/python-env/bin/python` 后可使用 PyTorch 和 CUDA。开发评分和正式裁判用锁定的 CPU Python 3.10 运行 `/candidate/replay.py`。在 GPU 上训练的模型须导出能由裁判依赖执行的 CPU 推理工件。

## 研究与交付

`RETURN.json` 接受 `line_id`、`artifact`、`entry` 和可选的 `evidence` 文件列表。目录包的 `entry` 相对于包根目录，单文件使用原文件名。`line` 和 `RETURN.json` 均可记录 `competing_explanation` 与 `revisit_when` 两个字符串。可分解赛题首次回交候选时可用 `oof_path` 和 `test_pred_path` 指定有统一折和行键的工作区文件，Host 把副本归档到候选，回执路径相对于 Host 根目录。Host 回执记录父本、裁判锁、制品类型、入口、SHA-256 和评分。区间和精确比较声明对应的尺名与冻结父本。校准使用领域规范化指纹和有方向的配对，单侧持平算作不一致，达到八对且同向率不低于 70% 后才采信代理尺。

`explore` 返回槽 ID，`launch` 与 `resume` 用它绑定回合，`evaluate` 用 Host 产生的 `execution_id` 接收制品。有效槽内的结果计入该槽的转化。每件制品最多重测两次，决策使用最差分和配对区间的外包络。同线相同指纹复用已有结果，暂态基础设施和预算失败可重试。`parent` 标明评分基线，`workspace_base` 标明工作区起点。封箱按合格工件排序，`seats_why` 说明选取一席或两席的理由。`selection_loss` 使用主件评分尺与方向比较有效最高分和实选主件。

`CANARIES.json` 随账本刷新。`write_briefs` 从开发数据残差生成简报。Host 通过 `OpsConfig` 绑定任务、轮次和运行模式，`host.ops` 暴露可信工具入口。

| 调用 | 宿主绑定 |
| --- | --- |
| `request_help` | 按任务追踪活动单号。原会话在操作者解封后收到恢复说明。 |
| `freeze_env` | 在 Host 的隔离命名空间安装和校验 wheel。成功后将下一版只读环境挂到 `/python-env`，保持原会话和原研究 venv。 |
| `search_assets`、`read_quota` | 实盘的只读目录和账号快照，盲考和回放拒绝资产检索。 |
| `review` | 私有 Host 网关文件、研究模型家族及本轮调用预算，返回文本建议。 |
| `stage_submission`、`submit` | MID 发送通过开发和交付核验的工件，始终保留至少一个当日最终额度。Final 发送封箱席位。Host 对两种送件分别分配稳定 `send_id`，并保留平台各阶段回执。 |
| 封箱后自动对账 | Codex 和 Pi 隔离 `.agent-home` 与原始费用快照合并到本轮 `COST.json`。若单独提供 `OpsConfig.cost_path`，该路径保留作原始账本。网关可在首次原生调用前用 `host.ops.usage_owner()` 取得对账 owner。 |

`record_submission(ledger, candidate_id, send)` 提供冻结身份与回执关联，交通流预检用它绑定本地假平台。实盘可将带审批和配额政策的可信适配器绑定到 `HostToolsServer(..., platform=adapter)`。套接字工具启用时，live 模式提供 `install_packages`、`search_assets`、`request_help` 和 `submit_candidate`。未绑定适配器时，提交工具返回已通过门控的排队请求。

## 交通流回放

零 GPU 预检解析 Arm A 的旧启动参数，并以本地假网关验证真实 Pi 与 Codex 的启动、完成和续接。合成分数用于检验研究与交付合同，封存裁判另行执行队列前缀探针。预检报告研究沙箱的共享内存、根限额、实际资源限制和只读 Pi 版本。主机、共享挂载及别名、考场和 Arm A Host 均可显式传入。

`gen2_traffic_run.py` 在合法 11 月开发视图上使用封存的 Task 1 评分器。候选入口只在独立子命名空间执行，评分进程验证输出键并返回分数。T0 和研究候选分别通过开发评分与封存队列探针。

Pi 默认使用 `--session-mode stream`，并挂载 `comp-timeseries-control`。可重复指定 `--competition-skill` 或 `--extension-group`，表格能力通过 `--tabular` 启用。默认三个在线工具通过只读 `/host-tools.sock` 访问 Host。可用 `--enable-host-tool` 开启求助或安装，安装还需配置 `--wheelhouse` 和重复指定获准的 `--allowed-wheel`。

- `budget_status` 返回剩余时间、最优分、当前卡的外部显存占用和空闲替换卡。
- `evaluate_candidate` 冻结工作区产物、评分并运行队列探针。每次评测独立保存 `replay.py` 和 `model/*.py` 的代码差异，最近一次也显示在 `/briefs/ENTRY.diff`。
- 遇到抢卡或 OOM 时，将检查点写入 `/work` 或 `/scratch`，调用 `request_gpu_switch` 并结束本次响应。Host 在下次执行时用同一 Pi 会话和保留的目录挂载已预约的卡。

连续两次评测无提升、会话输入量超过首个实测回合的 1.5 倍且剩余时间超过两分钟时，Host 冷启新会话。超时后保留已知会话，记录退出码 124、事件流和最新用量。当前执行写出且尚未在线评分的 `RETURN.json` 可在余额内抢救并注明 `salvage`。`host/RUN_STATE.json` 保存原始绝对截止、Pi 会话和在评分账本中可恢复的最优候选。`--resume-run-dir` 沿用这份状态与共享工作区。

Codex 和显式 `--session-mode turns` 沿用分回合交付，`--turn-seconds` 默认为 900 秒。开启 `--dry-run` 时，Pi 流式模式默认使用本地 OpenAI Responses 假网关，在同一会话完成两次在线评测。

生产入口需要选择认证方式、执行器、模型和专用 Unix 模型套接字。部署方通过 `--relay-audit-log` 指定该场 relay 的 JSONL 路径，默认取套接字同名的 `.relay.jsonl`。Host 用 SSE 上游响应与 Pi 会话用量对账，汇总到 `COST.json`。Codex 在 runner 和 relay 上使用相同的 `--codex-tools-json` 将实际请求工具记录到回执。研究依赖可用 `--python-env` 绑定只读 venv。短跑可用 `--budget-seconds 5400 --replay-window-seconds 900`。`--run-dir` 接收尚未创建的子目录，默认位于考场的 `gen2-runs/`。GPU52 可用 `--judge-python /mnt/zt/disk4/runtimes/traffic-judge-py310/python3.10` 绑定与裁判锁一致的可执行文件。

研究阶段的 `probe_ok` 表示单窗队列探针通过，封箱时保留该记录。正式揭盲时，裁判方把另一臂的同锁封箱回执和发布时点传给 `Host.judge`。完整回放和交付重建通过后，裁判回执登记 `delivery_ready`。

## 跨主机续跑

`gen2_cluster_supervisor.py` 使用 stdin 中的一行 relay 凭据，通过固定快照启动或接力同一 `/mnt/zt/disk4` 运行目录。可用 `--driver` 指定接受同一续跑合同的比赛驱动。Host 先尝试当前主机的空卡，再按 GPU52、GPU16、GPU03、GPU81 的顺序检查其他主机。Cockpit 不提供机器清单时，由监督器按需在自己的 SSH 授权范围内采集空卡和本机运行时可用性，通过共享运行目录回给 Host。目标 Host 加锁后重新核实空卡，按本机 CUDA 13.2 或 CUDA 12.9 绑定工具链与 Python。共享 `/work`、原 Pi 状态和 Host 账本沿用，本地 `/scratch` 在目标机重建。已请求的 wheel 在目标环境重新解析和安装。
