# RSI Lab

RSI Gen 2 主平台与 Kaggle 实盘工作区。这里维护自主研发的执行底座、实盘启动与评测、轮后轨迹、独立建尺。五个原独立开发仓以带历史的合并提交迁入，模块源码和原提交历史都可在本仓追溯。

## 24020 实时实验看板

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/board-24020-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/board-24020-light.png">
  <img alt="RSI 24020 实时实验看板（自动适配亮暗主题）" src="docs/assets/board-24020-light.png" width="100%">
</picture>

<details>
<summary>展开查看：24020 Focus 赛题选择器与亮暗双色对比</summary>

![24020 Focus 赛题选择器](docs/assets/board-24020-focus.png)

| 亮色主题 | 暗色主题 |
| --- | --- |
| ![24020 亮色看板](docs/assets/board-24020-light.png) | ![24020 暗色看板](docs/assets/board-24020-dark.png) |

</details>

## 设计原则

- **单 Agent 长会话**。Agent 在同一会话自主调研、实验和择优交付，无强制 Workflow。
- **Host 四责**。隔离裁判真值，管控费用和权限，管理资源租约与截停，保留 T0 与最终交付。
- **四层隔离，三仓分治**。纯执行底座、通用 Host 运维、赛题适配、Agent 研究输入各守边界。Rule 0 禁止单题技巧、专有依赖或真值进入通用层。Kaggle、Darvin 和纯研究分别维护。
- **按授权开放实盘工具**。联网、网页调研和现场取资产在满足本轮权限、额度与合规门禁时开放。

## 架构

![RSI Gen 2 全链路架构与消息流转全景](docs/assets/arch-flow-20261211.png)

[交互 HTML 源文件](docs/visuals/rsi-arch-flow-20261211.html)

![RSI 三条业务线物理隔离与只读薄核拓扑](docs/assets/tri-line-topology-20261211.png)

[HTML 源文件](docs/visuals/tri-line-topology-20261211.html)

| 模块 | 职责与入口 |
| --- | --- |
| [rsi-system-agent](rsi-system-agent/) | Gen 2 纯执行底座、宿主运维层与 Kaggle [实盘 Runner](rsi-system-agent/scripts/gen2_run.py)。 |
| [experiment-board](experiment-board/) | 在 `127.0.0.1:24020` 提供启动、预检与运行监控。 |
| [trajectory-ops](trajectory-ops/) | 轨迹沉淀、`U-Local` 提炼与 `trajectory-housekeeper.timer` 清扫。 |
| [rsi-research-host](rsi-research-host/) | Kaggle 候选验评、交付登记、平台提交与回执桥接。 |
| [e-agent](e-agent/) | 原生单 Agent 构建新榜标尺、校验评测并生成待审批的锁草案。 |

## 现役能力

### 发车与联网

24020 和 Runner 的 `--profile` 共用 `gen2-profile/v1`。对允许网页检索的赛题，裸 CLI 必须显式配置 L1 检索和 L2 出口，或分别传 `--disable-search`、`--disable-egress`。任一项遗漏都会拒绝预检和启动。

启动后，以 `RUN_MANIFEST.json` 与 Host 私有的 `LAUNCH_POLICY.json` 核对实际挂载、预算、模型路由与提交权限。Kaggle 主号提交与全局引擎改动须经批准。

### 轮内自助取资产

- 用 `rsi asset request` 请求资产，Host 核验许可黑名单、时间边界与盲测防泄漏规则。上限为单资产 64 GiB、每轮 192 GiB。
- 策略显式允许 `allow_remote_fetch` 时，Host 经 `17891` 现场核验并拉取未缓存的公开 Hugging Face 固定版本，通过共享只读 `/assets/<slot>` 原子发布，容器无需重启。
- Type C 大型资产优先核验 Kaggle 原生固定版本、原件证据和提交账号可见性。单个 Companion 上限 1 GiB，候选声明绑定实际用到的资产。见 [Kaggle 运维契约](rsi-system-agent/integrations/gen2_ops/README.md)。

### 网页调研与研究输入

| 通道 | 模式 |
| --- | --- |
| `chatgpt_dr` | ChatGPT 深度研究，联网。 |
| `chatgpt_pro` | ChatGPT Pro 长思考，不联网。 |
| `gemini_dr` | Gemini 深度研究，联网。 |
| `gemini_chat` | Gemini 高思考对话，不联网。 |

看板和 Host 的网页调研通道均禁用 GPT `instant`。`auto` 按本轮默认通道解析。用 `--keep-open` 保留会话，以 `--conversation-url` 在同轮同通道继续追问，最后用 `rsi dr finish` 收尾。

实盘默认加载冻结的 `rsi-skills-2.0.2`。实盘公开研究获准时，技能工具接入只读的 2026 讨论区 SQLite 索引 `discussions2026.sqlite`。当前 TREE 同级有 `readonly_notes_bundle/` 时，自动只读挂载为 `/inputs/gen2/prior-notes/`。

### 受控批量推理

`rsi batch-llm` 可在授权轮次批量合成或打标，默认严格关闭。启用后，Host 在容器工作目录内读取输入 JSONL 并写回结果，按请求数、Token 和费用封顶并记账。

## 快速开始

### 预检与看板

在已配好运行环境的仓根执行。先将 `profile` 设为看板导出或为赛题准备的真实 Profile 的绝对路径。

```bash
profile=/path/to/gen2-profile.json
(cd rsi-system-agent && .venv/bin/python scripts/gen2_run.py \
  --profile "$profile" --preflight-only)

curl --noproxy '*' --fail --silent --show-error \
  http://127.0.0.1:24020/api/health
```

预检校验拟发车的输入、预算、工具权限和挂载，实际执行以启动后的回执为准。

### 子模块回归

为各子模块准备本目录的 `.venv` 与测试依赖后，从工作区根目录执行。临时测试目录使用本机 `/tmp`。

```bash
(
  set -e
  for module in rsi-system-agent experiment-board trajectory-ops rsi-research-host e-agent; do
    (cd "$module" && .venv/bin/python -m pytest -q tests \
      --basetemp "$(mktemp -d "/tmp/rsi-lab-${module}.XXXXXX")")
  done
)
```

## 契约与姊妹仓

| 文档 | 内容 |
| --- | --- |
| [工作区约定](AGENTS.md) | 模块归属、凭据、存储和发车规则。 |
| [RSI API 调用指南](RSI_API_USAGE.md) | Host 侧 API 调用和用量查询。 |
| [执行底座约定](rsi-system-agent/AGENTS.md) | Rule 0、发行件与运行边界。 |
| [Kaggle Host 契约](rsi-system-agent/HOST_CONTRACT.md) | 启动、只读输入、资产与异常处理。 |
| [Gen 2 模块地图](rsi-system-agent/MODULE_MAP.md) | 执行、运维和隔离设施的代码入口。 |
| [E Agent 指南](e-agent/README.md) | 冷启动建尺、揭晓验证与人工激活。 |

- [darvin-rsi](https://github.com/zhitao-zeng/darvin-rsi) · 独立的 Darvin 实盘与 Docker 服务交付。
- [rsi-research](https://github.com/zhitao-zeng/rsi-research) · 独立断网考场与外层 RSI 方法对照。
