# 第二代研究 Harness 的 Host 运维组件

从源码或 Agent wheel 导入 `integrations.gen2_ops`。Codex 与 Pi 共用下表中的 Host 调用。启动时由 Host 绑定当前任务、轮次、执行模式、账号、输入输出目录和预算，Agent 提供求助文本、检索条件、依赖清单、候选 ID 或复核上下文。控制目录、网关配置、已验证制品和审批锁由 Host 持有，Agent 通过工具调用取得结果。

| 薄壳调用点 | Host 接口 | 绑定 |
| --- | --- | --- |
| 任务阻塞与恢复前 | `HelpBridge.request_help()`、`check_unblock()`、`validate_redaction()` | run root、task ID、invocation |
| 准备 Python 执行环境 | `IsolatedEnv.freeze()` | task ID、模式、wheel 白名单、实盘联网选项 |
| 找本地模型与数据 | `AssetCatalog.search()`、`render_json()` 或 `render_markdown()` | 实盘开放，盲考与回放绑定 `blind_mode=True` |
| 查看目标资源与公榜额度 | `LiveQuotaView.read()` | 竞赛、账号、目标规格、Host 额度快照 |
| 发起正式提交申请 | `SubmissionGate.request_submission()` | 竞赛、账号角色、验证和审批目录、交付根目录 |
| 重要分叉或连续停滞 | `HeterogeneousCritic.review()` | Host 当前轮次、研究模型家族、触发计数、网关、预算 |
| 轮末与 Post-Round-U 收尾 | `scan_workspace()`、`write_backfill()` | 隔离工作区、runner、账本 owner、报表目标 |

## 求助与解封

使用薄壳的 `<run>/control/HELP_REQUESTS.jsonl`，或将旧比赛的 `<competition>/run` 传给构造器。同一 task 和 invocation 复用已有单号。只有 `check_unblock()` 返回 `can_resume=true` 才恢复该请求。敏感项的人工解封继续使用已有命令，日志与解析协议共用原实现。

```bash
/usr/bin/python3 scripts/check_help_requests.py --json /path/to/run
/usr/bin/python3 scripts/check_help_requests.py --json /path/to/competition-or-wave
```

## 装包与四机 Docker 权限

每项任务用独立 venv，首次成功后生成 `ENV_RECEIPT.json`。回执包含 Python 版本、已安装的包版本、请求清单和环境清单 SHA-256。Host 将该 venv 只读绑定给研究进程。变更依赖时使用新任务环境。

盲考和回放只接受 Host wheelhouse 中逐项白名单允许的 wheel。实盘联网由 Host 显式启用并配置 HTTPS 软件源，GPU16 默认走项目公共下载代理并使用 `/mnt/zt/local/pip-cache`。依赖逐项声明，接受包名和 `==` 精确版本。pip 安装使用 wheel 和显式清单，随后用 `pip check` 验收完整依赖。Host 将 PyPI 访问和回执保存在装包进程一侧。

在 GPU16 本机和另外三台机器的登录会话中，仅用 `id`、`getent group`、`stat` 和文件权限判断核查。2026-12-05 的四机探测均看到 `root:docker`、权限 `0660` 的 Docker socket。

| 主机 | `zengzhitao` 的已配置组 | 当前会话 | socket 读写 |
| --- | --- | --- | --- |
| GPU16 | 有 `docker` | 有 `docker` | 有 |
| GPU52 | 有 `docker` | 有 `docker` | 有 |
| GPU03 | 缺 `docker` | 缺 `docker` | 无 |
| GPU81 | 缺 `docker` | 缺 `docker` | 无 |

管理员可在 GPU03 和 GPU81 各执行一次以下命令。账号重新登录后运行 `id -nG`，再用 `docker_group_diagnostic()` 核对 socket 读写权限。本次探测只检查了组和 socket 文件权限。

```bash
sudo usermod -aG docker zengzhitao
```

## 资产检索

`AssetCatalog` 默认读取 `/mnt/zt/disk4/asset-catalog/ASSET_CATALOG.json`。关键词对资产名和元数据做匹配，主机和路径条件在同一条位置映射上生效，大小条件以字节计。模态由清单中的模型架构、数据集主题及名称推断，`unknown` 表示信息不足。JSON 返回 Host 映射和目录完整度。使用资产前由任务的现有合规流程确认许可证和泄漏限制。

## 额度快照与提交审批

目标规格文件使用如下结构。额度使用现有 `MID_QUOTA.json`，按 `pool_accounts[].name` 选择绑定账号，单账号快照写入 `account_name` 或 `selected_account`。额度按 UTC 日期判断，过日快照的已用和剩余额度为空。Host 可填写账号维度 `in_flight`，也可从已绑定账号的 `MID_LEDGER.json` 读取本轮评分在途数。返回中的 `in_flight_scope` 标记统计范围。

```json
{
  "gpu": {"name": "NVIDIA T4", "count": 2, "vram_mib_each": 15360},
  "packages": {"python": "3.11.*", "torch": ">=2.6.0,<2.7"}
}
```

Host 验证器保存 `<control>/validated/<candidate>.json`，绑定 `competition`、`candidate_id`、`artifact_filename` 和 `artifact_sha256`。只有 `valid=true`、`compliance="passed"`、`blacklisted=false` 的回执可以晋升。CSV 和 Type C 交付均使用已冻结文件，Type C 绑定到实际验收的归档字节。交付文件放在 `<delivery>/<candidate>/<artifact_filename>`。

主号还需要受信操作者写入 `<control>/approvals/<candidate>.json`。锁绑定同一竞赛、候选、SHA-256 和 `account_role="main"`，并要求布尔值 `approved=true`。

提交申请落在 `<control>/submit/<candidate>/SUBMIT_REQUEST.json`。平台交付进程在使用已冻结文件前调用 `verify_staged_request()`，会重新读取验证与审批并计算制品 SHA-256。实际提交和计额继续由既有平台进程执行。

## 异族只读复核

Host 专用网关配置为 `0600` 文件，有 `url`、`model`、`family`、`token` 四个字段。Host 进程读取配置并发起 HTTPS Chat Completions 请求。本机 mock 可以使用 loopback HTTP。鉴权头只在该请求中构造。

默认连续停滞两轮或出现大方向分叉时开放。发送的 JSON 请求体需小于 20,000 UTF-8 字节。每轮默认最多两个调用尝试，Host 在转发前扣减次数，重启及网关失败后仍保留已尝试次数。返回包含 `summary` 与结构化 `probes`，每个探针提供 `hypothesis`、`procedure` 和 `expected_signal` 供研究者验证。

## 隔离会话计费

给每个工作区绑定一个 `UsageSource`，标明 Codex 或 Pi，并用 `phase="post_round_u"` 标记赛后会话。Codex 读取 `.agent-home/sessions` 和 `archived_sessions` 的累计用量，合并同一会话的重复快照。Pi 读取 `.agent-home/pi-sessions` 和角色使用的 `sessions` 目录，逐条统计 assistant 用量，输入计数含缓存读写。报表保留缓存、推理和 Pi 价格来源，Codex 订阅用量以 token 计。

若原账本已记录该工作区的调用，在 `ledger_owners` 中给出该工作区独占的 owner，网关已计量的工作区同时标记 `gateway_metered=True`。独立采集按实际观察和可比较的已有账本计数补增量，坏行或覆盖关系不明确时在报表里记录状态。轮末 `write_backfill(source_cost, report_cost, sources)` 在另一路径原子写出统一报表，保留原始请求行和网关计数供核对。运行时继续使用原来的活跃账本。
