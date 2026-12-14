# Ouroboros

**Ouroboros** 是面向真实外部评测的自主演进研究系统。单个科研代理在隔离沙盒内持续自主探索、实现、验证并提交候选方案，由宿主机独立裁判把关盲测真值，并通过轮内记忆重置与跨轮谱系演进持续沉淀有效能力。

不同于硬编码多阶段 Workflow 的流水线编排，Ouroboros 采用**单会话长程研究 + 宿主机四项硬边界 + 跨轮演进闭环**的架构：宿主机只守住隔离、预算风控、独立裁判与受控工具交付边界，不替代理硬编码科研路线；通用执行层与单题逻辑严格解耦，所有跨轮经验均通过客观评测轨迹、精炼记忆树与独立标尺校准持续演进。

## 系统架构

![Ouroboros 端到端系统架构与信息流转](docs/assets/ouroboros-architecture.png)

[交互 HTML 源文件](docs/visuals/ouroboros-architecture.html)

<details>
<summary>展开查看：四层解耦与多业务线隔离拓扑</summary>

![Ouroboros 四层解耦与多业务线隔离拓扑](docs/assets/ouroboros-isolation-topology.png)

[HTML 源文件](docs/visuals/ouroboros-isolation-topology.html)

</details>

| 模块 | 职责与入口 |
| --- | --- |
| [rsi-system-agent](rsi-system-agent/) | 纯执行底座、宿主机运维层与统一运行入口（[scripts/gen2_run.py](rsi-system-agent/scripts/gen2_run.py)）。 |
| [experiment-board](experiment-board/) | 实时实验看板、声明式启动台、启动前预检与运行监控。 |
| [trajectory-ops](trajectory-ops/) | 轨迹归档、三栏对账、只读记忆树重整（`U-Local`）、显式记忆合并与多代谱系管理。 |
| [kaggle_delivery](rsi-system-agent/integrations/kaggle_delivery/) | 内置外部评测平台候选验评、交付登记、合规提交与异步回执核心（`rsi_ml`，替代已退役的 `rsi-research-host`）。 |
| [e-agent](e-agent/) | 反向隔离的独立评估科学家（`E Agent`），负责冷启动建尺、告警校准与验证锁草案生成。 |
| [u-rsi-agent](u-rsi-agent/) | 跨题系统自演进诊断与 `guard.py` 安全门禁。 |

## 实时实验看板与启动台

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/board-24020-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/board-24020-light.png">
  <img alt="Ouroboros 实时实验看板与启动台（自动适配亮暗主题）" src="docs/assets/board-24020-light.png" width="100%">
</picture>

<details>
<summary>展开查看：任务选择器与亮暗双色对比</summary>

![任务选择器](docs/assets/board-24020-focus.png)

| 亮色主题 | 暗色主题 |
| --- | --- |
| ![亮色看板](docs/assets/board-24020-light.png) | ![暗色看板](docs/assets/board-24020-dark.png) |

</details>

## 核心能力

### 受控启动与隔离沙盒

- **声明式 Profile 与强制预检**：实时实验看板与命令行 Runner 共用声明式 Profile。对开放网页检索的任务，裸命令行必须显式配置检索与出口网关，或显式传入 `--disable-search` / `--disable-egress`；任一项缺失都会在静态预检阶段直接拦截。
- **网络与凭据零穿透**：沙盒容器以 `NetworkMode=none` 启动，无直连外网、零凭据挂载、零盲测真值暴露，仅通过 `model.sock`、`host.sock`、`egress.sock` 三条 Unix Domain Socket 与宿主机交互，出口网关对私网地址执行逐跳阻断。
- **运行真值审计与合规交付**：启动后以落盘的 `RUN_MANIFEST.json` 与宿主机私有的 `LAUNCH_POLICY.json` 核对实际挂载、预算上限、模型路由与提交权限；外部平台遵循单账号合规交付与人工审批门禁。

### 轮内记忆控制与多代演进（U 闭环）

- **轮内上下文重置与记忆接续**：基于 Pi SDK 控制的单会话长程研究支持按时间或上下文阈值触发轮内上下文重置，并显式接续当前实验状态、笔记与证伪记录，避免超长对话导致的注意力退化。
- **只读重整与双门禁**：轮末由 `trajectory-ops` 将本地评测分、封箱席位与外部榜单真值三栏对齐（迟到评分回执支持幂等重投影）；随后由单次只读代理（`U-Local`）剪枝重整记忆树，经宿主机防泄密与无策略指挥双门禁校验后产出下轮精炼记忆树。
- **显式记忆合并与多代谱系**：支持将多个有序来源显式合并为结构化记忆树与多代谱系归档（支持非破坏性撤销追溯），并在启动新轮次时按需启用**已验真热交接**或**独立隔离工作区快照**。

### 独立建尺、校准与终选裁决（E 闭环）

- **反向隔离建尺与告警校准**：当开启新任务或 `trajectory-ops` 检测到本地分与外榜分失准并发出标尺告警时，反向隔离的独立 `E Agent` 只读访问原始数据、真值与候选制品，在独立目录交付候选标尺与诊断报告，绝不热改在跑轮次的正式评测锁箱。
- **先预测后揭晓防过拟合**：候选标尺在外部真值揭晓前必须封存对新鲜未见候选的排序与崩塌预测，待外部揭晓后按哈希校验一致性，并在小样本锚点场景下机械限制候选尝试次数；所有候选标尺与锁草案均强制人工审批激活。
- **截榜前独立只读终选核验**：截榜前结合本地评测分、外部榜单分与预测分歧矩阵，对双席位最终候选执行独立只读核验，降低同质化或过拟合风险。

### 轮内自助取资产与深度调研

- **资产准入与免重启原子发布**：代理通过 `rsi asset search` 与 `rsi asset request` 轮内自助申请资产，宿主机执行许可黑名单自动准入与防泄漏校验（单资产上限 64 GiB、单轮上限 192 GiB）；策略允许时按需拉取公开模型固定版本并经共享只读 `/assets` 槽原子发布，容器无需重启即可使用。伴随权重单个上限 1 GiB，并按候选声明绑定校验，详见 [宿主运维组件契约](rsi-system-agent/integrations/gen2_ops/README.md)。
- **4 档网页深度调研与多轮追问**：

| 通道 | 模式 |
| --- | --- |
| `chatgpt_dr` | ChatGPT 深度研究（联网） |
| `chatgpt_pro` | ChatGPT Pro 长思考（不联网） |
| `gemini_dr` | Gemini 深度研究（联网） |
| `gemini_chat` | Gemini 高思考对话（不联网） |

  看板与宿主机均强制禁用速答档（`instant`）；支持通过 `--keep-open` 保留会话、使用 `--conversation-url` 在同轮同通道继续追问，并以 `rsi dr finish` 收尾。
- **按需知识索引、批量推理与无硬次上限**：授权轮次按需只读挂载公开资料索引与先验笔记；受控批量推理（`rsi batch-llm`）默认关闭，启用后由宿主机读取输入 JSONL 并按请求数、Token 与费用封顶记账。网页检索、论文检索与异构盲问智囊均已取消固定轮次硬上限，并支持上游模型鉴权或配额异常时自动切换兜底路由。

## 快速开始

### 启动前预检与看板健康检查

在已配置对应 `.venv` 的仓库根目录执行，将 `profile` 替换为真实声明式 Profile 的绝对路径：

```bash
profile=/path/to/profile.json
(cd rsi-system-agent && .venv/bin/python scripts/gen2_run.py \
  --profile "$profile" --preflight-only)

curl --noproxy '*' --fail --silent --show-error \
  http://127.0.0.1:24020/api/health
```

预检仅做只读静态校验（输入完整性、预算、工具权限与挂载边界），真实运行状态以启动后落盘的运行清单与策略回执为准。

### 子模块回归测试

各子模块配置独立 `.venv` 与测试依赖后，从仓库根目录运行全量回归：

```bash
(
  set -e
  for module in rsi-system-agent experiment-board trajectory-ops e-agent u-rsi-agent; do
    (cd "$module" && .venv/bin/python -m pytest -q tests \
      --basetemp "$(mktemp -d "/tmp/ouroboros-${module}.XXXXXX")")
  done
)
```

## 仓内文档导航

| 文档 | 说明 |
| --- | --- |
| [工作区约定](AGENTS.md) | 模块职责边界、存储分层、凭据隔离与运行规范。 |
| [Host API 使用指南](RSI_API_USAGE.md) | 宿主机侧 API 调用方式与用量查询说明。 |
| [执行底座约定](rsi-system-agent/AGENTS.md) | 通用层解耦原则、只读发行件与运行边界。 |
| [宿主机运行时契约](rsi-system-agent/HOST_CONTRACT.md) | 启动契约、只读输入、轮内资产与异常处理规范。 |
| [核心模块地图](rsi-system-agent/MODULE_MAP.md) | 执行底座、宿主机运维与隔离设施的代码入口索引。 |
| [宿主运维组件契约](rsi-system-agent/integrations/gen2_ops/README.md) | 求助解封、环境冻结、资产核验与提交门禁接口说明。 |
| [E Agent 指南](e-agent/README.md) | 冷启动建尺、告警消费、先预测后揭晓验真与人工激活流程。 |

除本仓库承载的外部竞赛主平台外，体系内另独立维护两条与本仓物理隔离的姊妹产线：**服务型交付产线**（面向在线服务评测的声明式任务包与成品容器交付）与**离线纯研究对照考场**（永久物理断网、零实盘知识与资产挂载的无偏因果实验场）。三条业务线共享只读冻结的纯执行薄核，各自保持独立的评测裁判与数据边界。
