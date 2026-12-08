# `rsi-system-agent` 模块地图与不可误删保护清单

> 用途：一眼定位现役入口、模块职责、依赖方向，以及“平时正常跑轮不触发、出事救命绝对不能误删”的关键异常分支。

## 一、现役入口与分层依赖

```text
scripts/gen2_run.py (Kaggle Live / Traffic Gen 2 主入口)
 ├── integrations/gen2_thin/     纯水电底座源码目录（打包纯 wheel 时排除 platform.py/traffic.py，纯包零依赖 gen2_ops/gen2_harness）
 ├── integrations/gen2_ops/      Kaggle 平台桥、代理/SSRF 护栏、GPU 租约账本、研究工具与审批桥
 └── integrations/gen2_harness/  Traffic 闭环、命名空间沙箱、集群探测与宿主工具服务

scripts/build_gen2_thin_wheel.py → 打包并执行 gen2_thin 纯度检查（leaks=[]）
scripts/gen2_traffic_{run,judge,worker}.py → Traffic 评测与回归入口（强依赖 gen2_harness）
scripts/gen2_{box_probe,cluster_supervisor,native_precheck,watch_alert,telemetry_sync,board_preview,build_image,subscription_login}.py → 运维与诊断 CLI
scripts/{adversarial_split_check,pre_deadline_selection_audit,check_help_requests}.py → 离线审计 CLI
```

| 层级 | 核心模块 | 职责 |
| --- | --- | --- |
| `integrations/gen2_thin/` | `runner.py`, `box.py`, `host.py`, `model_relay.py`, `model_budget.py`, `profile.py`, `egress_gate.py`, `eval_queue.py`, `deep_research.py`, `snapshot.py`, `retention.py`, `_gpu.py`（源码目录另含 `platform.py`/`traffic.py` 桥接文件，纯 wheel 构建时排除） | 独立纯执行底座：容器启停、模型中继与预算、Profile 解析与续跑锁、L2 出口网关、异步评测与封箱交付 |
| `integrations/gen2_ops/` | `kaggle_bridge.py`, `kaggle_account.py`, `kaggle_task.py`, `proxy_guard.py`, `gpu_ledger.py`, `control_plane.py`, `research_tools.py`, `academic.py`, `subscription_auth.py`, `help_bridge.py`, `help_protocol.py`, `live_quota_and_submit.py`, `usage_accounting.py`, `isolated_env.py`, `asset_catalog.py`, `heterogeneous_critic.py` | 平台提交状态机与对账、17891 显式代理与 SSRF 防护、宿主机控制面、研究检索、审批与额度核算 |
| `integrations/gen2_harness/` | `contracts.py`, `gates.py`, `sandbox.py`, `executor.py`, `host_loop.py`, `host_tools_server.py`, `ops_wiring.py`, `host_handoff.py`, `cluster_probe.py`, `gpu_switch.py`, `model_relay.py`, `resources.py`, `run_state.py`, `presets.py`, `briefs.py`, `budget.py`, `ledger.py`, `hooks.py`, `predictions.py`, `selfcheck.py` | **Traffic 现役依赖**（`gen2_traffic_run/judge/worker`、`gen2_cluster_supervisor`、`gen2_box_probe` 及 `gen2_run.py` 共享的站点/资源契约） |

## 二、4 类不可误删的救命异常分支（精确锚点）

1. **429 限流重试与订阅低配额降级**
   - `integrations/gen2_thin/model_relay.py:377`（`RelayHandler` 中 `if status == 429:` 重试退避与非致命错误码 `alt_worker_rate_limited` / `subscription_quota_paused` / `upstream_rate_limited`）
   - `integrations/gen2_thin/model_relay.py:830`（`RelayServer.route()`：订阅配额低时自动切 `fallback` 或显式返回 429，不静默越权）
2. **平台提交超时对账、推版重试与终选回执核验**
   - `integrations/gen2_ops/kaggle_bridge.py:532`（`push_kernel` 网络/超时异常退避记录，防盲目重复推版）
   - `integrations/gen2_ops/kaggle_bridge.py:565`（`kernel_status` 对账核验 `kernel_version` 与 `absent`/`unversioned` 判定）
   - `integrations/gen2_ops/kaggle_bridge.py:879`（`KaggleBridge.confirm_final()`：逐账号拉取平台 `selection` 并核验 `FINAL_SELECTION_RECEIPT.json` → `PLATFORM_FINAL_CONFIRMATION.json`）
   - 配套人工解绑口：`integrations/gen2_harness/ops_wiring.py:213`（`OpsWiring.release_upload`，详见 `integrations/gen2_ops/README.md`）
3. **逐跳私网 / 回环 / 宿主机 IP 拦截（SSRF 防线）**
   - `integrations/gen2_ops/proxy_guard.py:214`（`validate_public_fetch_url()`：DNS 解析失败或命中私网/回环/宿主机 IP 时 fail-closed 拒绝）
   - `integrations/gen2_ops/proxy_guard.py:263`（`ProxyFetchTransport.get()`：HTTP 30x 重定向每一跳重新执行 `validate_public_fetch_url()`，防重定向绕过）
4. **续跑策略冻结锁 & 远端清理 fail-closed 核验**
   - `integrations/gen2_thin/profile.py:1225`（`validate_resume_policy()`：严格比对冻结 `LAUNCH_POLICY.json` 与当前配置，阻止 `--resume` 漂移安全/预算/提交策略）
   - `scripts/gen2_run.py:286,309`（`_probe_container_removed()` / `_verify_container_stopped_and_removed()`）、`integrations/gen2_thin/box.py:274,295`（`Docker.inspect()` / `Docker.remove()`）与 `integrations/gen2_thin/runner.py:270`（`Runner.stop()`）：SSH `rc=255`、超时或守护进程异常一律 fail-closed 判未确认，保留容器标识并绝不误标 `box_stopped=True` 导致 `--resume` 跳过旧容器核验。

## 三、已冻结只读边界（严禁修改）

- `/mnt/zt/disk4/gen2-thin-releases/v0.1.{0,1,2}`（已发布的只读 `gen2_thin` wheel）
- `/mnt/zt/disk4/runtimes/rsi-skills-*`（冻结技能包）
- `/mnt/zt/disk4/archives/gen1-legacy-20261208/`（退役 Gen 1 只读归档）
