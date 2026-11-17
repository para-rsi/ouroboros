# 当前工具与部署

Agent 的默认执行底座是 **CC＋DeepSeek**，DSH 和 Pi 为可选执行器。三者使用相同的宿主工具定义和任务绑定，分别通过原生 MCP 接入。这里列实际入口、代码归属与部署条件；不是旧实验功能清单。研究服务源码与客户端都在本分支，无需导入原实验工程。整体调用关系见[系统架构](../design.md)。

| 能力 | 实际调用 | 代码 / 依赖 |
| --- | --- | --- |
| 读写文件、Bash、编辑与本地计算 | CC / DSH / Pi 各自的原生工具 | 已安装所选执行器与任务环境 |
| 模型调用、会话恢复、冻结 P/M、候选 | `rsi-agent` | [CC 主线](../../integrations/kaggle-auto/bridge.py) / [可选 DSH](../../integrations/kaggle-auto/dsh_bridge.py) |
| Kaggle 操作 Skill 发现与按需读取 | 冻结库的 `.rsi-runtime.py` | [rsi-skills 源码](../../rsi-skills/README.md)；版本来自本仓依赖与实际冻结快照 |
| 搜索和网页正文 | `web_search / web_fetch` | [search.py](../../integrations/kaggle-auto/host_tools/search.py)，DeepSeek Search/Fetch API；`web_fetch` 支持 `offset` / `max_chars` 分段读取 |
| 规则、Discuss 列表、正文和评论 | `kaggle_read` | [discussions.py](../../integrations/kaggle-auto/host_tools/discussions.py)，官方 Kaggle SDK |
| 公榜、公开代码列表 | `kaggle_read` | [web.py](../../integrations/kaggle-auto/host_tools/web.py)，Playwright 与部署方网页登录态 |
| 代码结构、单个 cell、全文和依赖 | `kaggle_read action=code_read` | [code.py](../../integrations/kaggle-auto/host_tools/code.py)，官方 SDK；版本和分数徽章分开记录 |
| 按需公开来源快照 | `public_sources` | [sources.py](../../integrations/kaggle-auto/host_tools/sources.py)，不会开局强塞预选资产包 |
| Dataset、Model、Kernel 输出、HF、GitHub 下载与缓存 | `public_asset` | [assets.py](../../integrations/kaggle-auto/host_tools/assets.py)，明确 latest/pinned、实际版本与旧快照 |
| 远程 GPU 请求、状态、日志和停止 | `gpu_run / gpu_control` 客户端 | [tools.py](../../integrations/kaggle-auto/tools.py)；依赖部署方已注册资源服务，本仓研究服务不调度 GPU |
| 中途候选与本组反馈 | `stage_mid / mid_status` 客户端 | 依赖已授权 MID 名额与交付服务；stage 仅暂存，不能冒充提交回执 |
| Notebook 源码、调试上传、状态和输出 | `KAGGLE_AUTO_TOOLS` | kaggle-auto 的任务网关与 socket |
| 正式文件/Notebook 提交和查分 | 外层控制器 / submissions 工具 | [Kaggle 使用说明](kaggle.md)；平台账号留在外层 |
| 原生 Codex 对比执行 | 可选辅助程序 | [Codex 接入](../../integrations/codex/README.md)，需本机登录态和资源配置 |

结构化目录见 [catalog.json](catalog.json)。3LC 等比赛插件由对应任务部署，不作为通用 Skill 的内置功能。旧固定批次调度、比赛专用 scorer、旧版本 P 包与发布特例不在当前主入口。

## 部署本仓研究服务

需要 Linux、项目环境与本次已批准的凭据存储。服务运行在宿主，研究 Agent 只通过客户端取结果，不读取宿主凭据。

```bash
uv sync --locked --extra research
# 只有需要网页公榜/代码列表，且没有可复用浏览器时才安装
uv run playwright install chromium
```

也可通过 `KAGGLE_READ_CHROMIUM` 指向已有兼容 Chromium，避免重复下载。SDK 读取使用已配置的 Kaggle 账号；网页读取使用 `~/.config/kaggle-web/session`。Search/Fetch 使用 `DEEPSEEK_API_KEY`，或显式的 `RSI_SEARCH_PROVIDER_FILE`（文件内同名变量）。这些凭据不进入工具连接配置或 Git。

公开网络继承部署环境；若下载和模型需要不同路线，通过 `RSI_PUBLIC_PROXY` 指定研究服务的公开访问路线。HF 使用 `HF_ENDPOINT`（默认 hf-mirror.com）、`HF_TOKEN` 或既有 HF 存储；`HF_CLI` 可指向已装的 hf 命令。不要把机器专用代理写进代码。

操作者在已注册工作区的 `control/BASELINE_SUPPORT.json` 写入本次真实合同，示意：

```json
{
  "competition":"COMPETITION_SLUG",
  "direction":"higher",
  "deadline_epoch":1794000000,
  "gpu_mib":0,
  "tool_capabilities":["web_search","web_fetch","kaggle_read","public_sources","public_asset"]
}
```

这是结构示例，比赛、方向和截止必须来自真实任务。恢复不能重写或延长；存在 `control/CLOCK.json` 的 `research_deadline_epoch` 时取更早者。该服务不创建研究预算，也不自动注册控制器任务。

```bash
uv run rsi-research-service --workspace /absolute/task
```

服务必须保持运行。然后按[主线执行接入](../../integrations/kaggle-auto/README.md)配置 MCP。客户端根据注册能力暴露工具，并检查该研究服务的存活记录；已登记的公开工具在服务缺失时会显式报错；单独登记的 GPU/MID 客户端不依赖公开研究服务。工作区可以同时登记公开工具与已实际提供的 GPU/MID 工具；本服务只处理其中的公开工具子集，其余请求归对应资源服务。每种请求只绑定一个处理方：已有完整宿主提供公开工具时，不要重复启动本服务。

## 唯一的 Discuss / 规则入口

工具中的 kaggle_read action=rules / discussion_list / discussion_read 统一调用 host_tools/discussions.py。需要宿主直接读取时，同样使用该模块：

```bash
python -m rsi_agent.host_tools.discussions discussion_list COMPETITION_SLUG \
  --sort updated --page 1 --limit 20
```

host_tools/web.py 只处理需要浏览器的 leaderboard / code_list。研究者正常使用已连接的 MCP 或 rsi-agent-tools，无需在两套 Discuss 实现间选择。

## 使用与结果解释

Agent 可以用 MCP，也可以调用同一个客户端：

```bash
rsi-agent-tools --workspace /absolute/task kaggle_read \
  '{"action":"discussion_list","competition":"COMPETITION_SLUG","sort":"updated","limit":20}'

rsi-agent-tools --workspace /absolute/task kaggle_read \
  '{"action":"discussion_read","url":"https://www.kaggle.com/competitions/COMPETITION_SLUG/discussion/TOPIC_ID"}'

rsi-agent-tools --workspace /absolute/task kaggle_read \
  '{"action":"code_read","ref":"OWNER/NOTEBOOK","version":"3","full":true}'

rsi-agent-tools --workspace /absolute/task public_asset \
  '{"id":"model-v1","kind":"model","ref":"OWNER/MODEL/PyTorch/VARIANT","version":"1","mode":"pinned"}'
```

这些是占位调用，需换成真实对象。`public_asset` 会实际下载；再次查询同一工作必须沿用相同 ID 和参数；已保存的回执可直接按 ID 读取，不会覆盖另一个进行中的请求。返回 running 表示仍在处理，不是下载失败，也不是完成；ready 后核对实际版本、文件目录和大小。固定版本用 pinned，要求更新时用未带版本的 ref 与 latest；解析最新版失败不拿旧缓存冒充最新。原始文件、转换结果与失败记录分开保存。

Python依赖使用同一工具的`kind=python`，ref为PyPI需求，例如`compressed-tensors>=0.15.0`，也可给version锁定版本。Host通过uv及既有缓存准备到任务内的`artifacts/public-assets/python/ID/files`，不修改共享环境，不自动安装传递依赖或重复下载Torch。返回实际版本、Requires-Dist、准备端Python和使用路径；研究者将该路径加入计算端PYTHONPATH后核实导入、依赖约束及模型加载。公开包索引可沿部署的标准UV_DEFAULT_INDEX指定；网络路由仍由该服务环境绑定。

Pi 的配置转换与原生工具启用见 [Pi 接入](../../integrations/kaggle-auto/pi.md)。DSH 的连接见 [DSH 接入](../../integrations/kaggle-auto/dsh.md)。原生验收应逐项保留真实调用和宿主回执；MCP 列表可见、只运行命令客户端、实际 GPU 计算、正式平台提交是不同验证范围。

指定 notebook 版本的读取使用官方 SDK 请求的 `version_label=vN`，不把 `/N` 拼进 `kernel_slug`。当前锁定的 Kaggle 2.2.4 的高层 pull 对这个字段构造不正确；本仓在宿主读取模块中直接调用同一 SDK 的 GetKernel 接口，保留源码与依赖元数据，不修改共享 SDK 环境。

`public_sources`查到有效当前代码版本号后，用该版本发起源码读取并记录`resolved_current_version`和实际请求label；查不到版本仍明确标记未固定。显式指定版本保持原合同。固定源码版本不会把历史公榜徽章与该版本绑定，仍标记`score_version_binding=not_verified`。

共享缓存可通过 `RSI_PUBLIC_ASSET_CACHE` 指向部署方 JSON 索引，键为 `dataset:OWNER/DATA/VERSION`、`model:OWNER/MODEL/FRAMEWORK/VARIANT/VERSION` 或 `hf:OWNER/MODEL@REVISION`，值含 `files_directory`、`source_url`、`version`。从缓存给任务复制时不共享可写 inode；自己的微调不能污染公开权重。

Discuss 网络失败不代表论坛为空；正文/评论可能分页或截断，结果会标明。代码已下载不代表复现，版本已固定不代表历史分数属于该版本。当前工具只提供事实与执行能力，路线选择仍由 Skill 和 Agent 决定。

## 本地资源服务

宿主在新任务原有的 `BASELINE_SUPPORT.json` 绑定完成后运行独立服务：

```bash
/path/research-host/.venv/bin/python -m rsi_ml.resources \
  --workspace /absolute/task --registry /absolute/deployment/resources.json
```

服务将 `resources` 加入该工作区 MCP 能力，启动前主入口检查心跳；CC/DSH/PI 使用同一客户端。登记文件由部署方维护，含 `roots`（名称、路径、扫描深度）、`assets`（ID、类型、来源与实际副本 locations）、`hosts`、`shared_roots`、`shared_store`，可附受权 GPU 范围、共享账本和已提供 API。只登记本研究可使用的资产，比赛数据显式登记。

CC主入口和Host原生S/I/D在每次研究回合开始时取得Host资源摘要，随实际提示传入并留存回合原件；`resources status`也会刷新`control/RESOURCE_CONTEXT.json`与Markdown索引。摘要展示本任务限额、GPU余量、资产ID/完整性/准备方式和已挂载引用；完整位置、覆盖与未知项按JSON展开。文件齐全不表示模型已加载或可以训练，原生shell和远端计算端分别判断。未绑定资源服务的入口不假定存在这些能力。

`search` 查看库存及扫描覆盖；`prepare` 返回可用路径并写 `control/RESOURCE_REFERENCES.json`、`control/RESOURCE_MOUNTS.json` 和 `artifacts/resources/INDEX.md`。普通资源调用省略id，客户端自动生成；恢复同一次请求才以相同参数复用id，不能把任务ID反复用于不同action或query。返回的native_view区分本回合已经挂载与下个原生回合/计算作业才可见；研究者可保存checkpoint后续接，不把宿主已准备误作当前namespace已可读。对应 GPU 部署需使用支持每任务 RESOURCE_MOUNTS 的 worker；底层只读挂载沿用原隔离机制，不放开整个宿主文件系统。后继工作区由宿主 `restore_references(workspace, registry, references)` 恢复引用，优先已有共享副本，不重复打包权重。缺失权重不能标为可用，完整性不能替代加载验证。

旧冻结任务保持原服务与方法；新能力只对显式登记且服务运行的任务提供。预算请求写工作区 `RESOURCE_BUDGET_REQUEST.json`，由外层审批；工具不会自行扩额。

主入口生成部署描述时可一并登记资源服务：

```bash
rsi-agent --write-engine-config /absolute/engine.json \
  --resource-registry /absolute/deployment/resources.json \
  --resource-service-python /absolute/research-host/.venv/bin/python
```

正式运行该描述时，入口在启动研究者前拉起本任务资源服务，等待真实绑定和心跳；原截止不变。已有同绑定服务会复用，入口只停止自己启动的服务。恢复已完成任务不重开服务。公开资料及 GPU 控制服务仍由宿主按权限提供；研究树通过 task.research_memory 绑定冻结视图，并为本轮 research/ 提供可写副本。
