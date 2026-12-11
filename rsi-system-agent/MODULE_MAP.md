# rsi-system-agent 模块地图

## 入口

| 入口 | 职责 |
| --- | --- |
| [scripts/gen2_run.py](scripts/gen2_run.py) | Kaggle Live 与共用运行壳。读 `--profile`，提供只读 `--preflight-only`，解析真实挂载和冻结策略，组装 Host 服务。 |
| [scripts/build_gen2_thin_wheel.py](scripts/build_gen2_thin_wheel.py) | 构建纯 wheel 并检查依赖泄漏。源码中的 [platform.py](integrations/gen2_thin/platform.py) 和 [traffic.py](integrations/gen2_thin/traffic.py) 属运行桥接，排除在纯 wheel 外。 |
| [Traffic 启动](scripts/gen2_traffic_run.py) · [裁判](scripts/gen2_traffic_judge.py) · [Worker](scripts/gen2_traffic_worker.py) | Traffic 评测入口与隔离执行，依赖 Harness。 |
| [容器探针](scripts/gen2_box_probe.py) · [集群监督](scripts/gen2_cluster_supervisor.py) · [原生预检](scripts/gen2_native_precheck.py) | 容器与集群诊断、发车前环境探测。 |
| [遥测同步](scripts/gen2_telemetry_sync.py) · [看板预览](scripts/gen2_board_preview.py) · [告警](scripts/gen2_watch_alert.py) · [镜像构建](scripts/gen2_build_image.py) · [订阅登录](scripts/gen2_subscription_login.py) | 运维入口，按实际任务选用。 |

## 分层与依赖

- [gen2_thin](integrations/gen2_thin/) 是纯执行底座。生命周期见 [runner.py](integrations/gen2_thin/runner.py)、[box.py](integrations/gen2_thin/box.py) 和 [executor.py](integrations/gen2_thin/executor.py)。[profile.py](integrations/gen2_thin/profile.py) 管启动策略与续跑锁，[model_relay.py](integrations/gen2_thin/model_relay.py) 与 [model_budget.py](integrations/gen2_thin/model_budget.py) 管中继路由和额度。[egress_gate.py](integrations/gen2_thin/egress_gate.py) 管容器出口，[eval_queue.py](integrations/gen2_thin/eval_queue.py) 管异步评测，[snapshot.py](integrations/gen2_thin/snapshot.py) 与 [retention.py](integrations/gen2_thin/retention.py) 管快照和留存。
- [gen2_ops](integrations/gen2_ops/) 是宿主运维及平台适配层。[kaggle_task.py](integrations/gen2_ops/kaggle_task.py)、[kaggle_account.py](integrations/gen2_ops/kaggle_account.py)、[kaggle_bridge.py](integrations/gen2_ops/kaggle_bridge.py) 分别管赛题、账号与平台送件对账。[live_quota_and_submit.py](integrations/gen2_ops/live_quota_and_submit.py) 管额度及送件阶段，[proxy_guard.py](integrations/gen2_ops/proxy_guard.py) 管逐跳公网校验，[gpu_ledger.py](integrations/gen2_ops/gpu_ledger.py) 管租约。
- 研究与资产可从 [research_tools.py](integrations/gen2_ops/research_tools.py)、[deep_research.py](integrations/gen2_thin/deep_research.py) 和 [heterogeneous_critic.py](integrations/gen2_ops/heterogeneous_critic.py) 定位。资产目录查询、公开来源准入、泄漏扫描和热交付分别见 [asset_catalog.py](integrations/gen2_ops/asset_catalog.py)、[public_asset.py](integrations/gen2_ops/public_asset.py)、[asset_leakage.py](integrations/gen2_ops/asset_leakage.py)、[assets.py](integrations/gen2_thin/assets.py)。
- [gen2_harness](integrations/gen2_harness/) 提供 Traffic 和共享宿主支撑。[contracts.py](integrations/gen2_harness/contracts.py) 与 [gates.py](integrations/gen2_harness/gates.py) 定义任务边界。[sandbox.py](integrations/gen2_harness/sandbox.py) 与 [namespace_runtime.py](integrations/gen2_harness/namespace_runtime.py) 管隔离。[host_loop.py](integrations/gen2_harness/host_loop.py)、[host_tools_server.py](integrations/gen2_harness/host_tools_server.py)、[ops_wiring.py](integrations/gen2_harness/ops_wiring.py) 接通运行循环、Host 工具和平台操作。

纯 wheel 不依赖 Ops 或 Harness。修改异常处理前核对 [Host 契约](HOST_CONTRACT.md)。
