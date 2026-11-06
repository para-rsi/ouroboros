# RSI 研究宿主

本目录提供公开资料与 Discuss、代码和资产读取、GPU/3LC、原生 Agent 与隔离执行、P/M/U 装载、冻结重放、Kaggle 发布及取分的实现。研究方法由 Markdown Skill 决定，宿主负责实际执行、资源、原截止和回执。

研究方法仍是 [P7.1/U004 Skill](../skills/rsi-agent/SKILL.md)。宿主提供能力与原预算约束，不替 Agent 固定研究路线。当前 Kaggle-auto 接入可继续使用；本目录也保留原研究宿主的完整调用方式，便于继续 M/U 实验。

## 代码入口

| 能力 | 本目录实际代码 |
| --- | --- |
| 搜索、规则、Discuss、公榜、代码 | [search_worker.py](control/kaggle19-baseline-20261024/search_worker.py)、[kaggle_discussions.py](control/kaggle19-baseline-20261024/kaggle_discussions.py)、[kaggle_code.py](control/kaggle19-baseline-20261024/kaggle_code.py) |
| Dataset/Model/HF 下载与版本回执 | [baseline_assets.py](src/rsi_ml/baseline_assets.py)、[baseline_sources.py](src/rsi_ml/baseline_sources.py) |
| GPU 请求、分配和控制 | [baseline_requests.py](src/rsi_ml/baseline_requests.py)、[gpu_sched.py](control/kaggle19-baseline-20261024/gpu_sched.py)、[baseline_gpu_control.py](src/rsi_ml/baseline_gpu_control.py) |
| 实际远端 GPU 执行端 | [remote-runtime/](remote-runtime/README.md)，含作业程序、隔离程序和挂载配置示例 |
| 3LC 官方插件 | [baseline_3lc.py](src/rsi_ml/baseline_3lc.py)、[threelc_job.py](src/rsi_ml/threelc_job.py) |
| Claude 原生会话、隔离和完整命令重放 | [ds41_runtime.py](control/housing-v3-ds41-20261023/ds41_runtime.py)、[ds41_namespace.py](control/housing-v3-ds41-20261023/ds41_namespace.py) |
| Codex 原生登录态执行 | [native_codex.py](remote-runtime/native_codex.py)，见[远端部署](remote-runtime/README.md) |
| 冻结 P、空 M 与学习轮装载 | [baseline_m0.py](src/rsi_ml/baseline_m0.py)、[baseline_learning.py](src/rsi_ml/baseline_learning.py) |
| 准备、检查、登记与启动 | [pipeline.py](control/skills/kaggle-baseline-pipeline/scripts/pipeline.py)、[admit_and_launch.py](control/baseline-completion-20261026/admit_and_launch.py) |
| 文件 / Notebook 发布、提交、查分 | [runner.py](control/baseline-completion-20261026/runner.py)、[code_notebooks.py](control/baseline-completion-20261026/code_notebooks.py)、[publication_support.py](control/baseline-completion-20261026/publication_support.py) |
| 输出有效性 | [delivery_formats.py](control/baseline-completion-20261026/delivery_formats.py)、[delivery.py](control/baseline-completion-20261026/delivery.py) |
| 统一命令入口 | [rsi-host](rsi-host)、[host_cli.py](src/rsi_ml/host_cli.py) |

日期目录保持原名字以保留已有接口和测试关系；其 ROOT 已指向本目录，不导入原实验工程。保留仍由装载器支持的冻结方法源码，新准备任务默认 P7.1。它们是方法版本，不包含运行结果或实际记忆。

## 安装与本地检查

需要 Linux、Python 3.12+；原生隔离执行还需要 unshare、mount、ip、允许的用户 namespace，以及实际 Claude CLI。GPU/远端执行另需相应 CUDA 环境、SSH/rsync 和资源配置。

从本目录执行：

```bash
uv sync --locked --extra kaggle --extra web
uv run python rsi-host init
uv run python rsi-host check
uv run --extra web python -m unittest discover -s tests -v
```

init 仅创建空的本地登记表，不复制旧作业、不创建时钟、不覆盖已有记录。check 核对本地模块及配置是否存在，不调用模型、登录平台、探测 GPU 或声称外部服务已接通。Playwright 浏览器需在所用环境安装，或通过 `KAGGLE_READ_CHROMIUM` 指向现有 Chromium。宿主会优先复用当前 Playwright 对应的完整浏览器，不因缺少另一个 headless-shell 副本重复下载。`web` extra 提供浏览器读取和 HF CLI；搜索另需通过 `RSI_SEARCH_PROVIDER_FILE` 指向已有的安全凭据文件，文件中使用 `DEEPSEEK_API_KEY` 变量（也接受已有部署的旧变量名）。

按 [config.example.sh](config.example.sh) 设置解释器、模型端点、工作区存储和必要的外部资源。凭据只从已有存储或环境提供；原来的实验目录、其它项目的 .env 不作为隐式后备。公开下载沿用此部署的网络约定。

本目录从源码 checkout 运行；只安装 rsi_ml 的 wheel 不包含 control 树，不能替代完整源码部署。模型、数据、CUDA 训练环境和官方 3LC SDK/比赛插件不是仓库内的依赖副本。

## 给研究者提供工具

已有工作区准备会安装 MCP server、HOST_SUPPORT 与请求合同。原生 MCP 不可用时，工作区同时部署 [host_tool.py](control/skills/kaggle-baseline-pipeline/templates/host_tool.py)，以命令调用同一文件请求协议：

```bash
artifacts/python artifacts/host_tool.py kaggle_read '{"action":"discussion_list","competition":"COMPETITION","limit":10}'
```

它需要相邻的 `artifacts/mcp-search/server.py` 和正在运行的宿主 worker，不包含账号凭据。工具能力及 root 请求示例见 [HOST_SUPPORT.md](control/kaggle19-baseline-20261024/HOST_SUPPORT.md)。实际启动绑定工作区的服务：

```bash
uv run python rsi-host worker --workspace /absolute/path/to/workspace
```

worker 会处理研究者获准的真实下载、GPU/3LC 等请求；它不是只读查询。原截止、GPU 上限和权限来自该工作区的 control/BASELINE_SUPPORT.json，缺少绑定时不能仅写一个请求就执行。

查看具体只读 / 下载入口的参数：

```bash
uv run python rsi-host read --help
uv run python rsi-host code --help
uv run python rsi-host assets --help
uv run python rsi-host pipeline --help
```

## 加载经验与运行学习

装载模块使用新的工作区，不原地改旧轮：

```bash
uv run python rsi-host memory install /absolute/path/to/new-workspace \
  --p-package control/baseline-completion-20261026/packages/p0071-autonomy-evidence-m0 \
  --m-package /absolute/path/to/generated-memory \
  --baseline-workspace /absolute/path/to/baseline-workspace \
  --baseline-job /absolute/path/to/baseline-job \
  --m-id YOUR_MEMORY_VERSION

uv run python rsi-host memory check /absolute/path/to/new-workspace
```

M 可以是只有 INDEX.md 的空视图；装载不伪造 M/P/U 内容。U 的生成工作由原生 Agent 根据实际 H/R 和父 P/U 执行，用户授权的候选范围写在本轮 prompt 文件。已有本场 M 和 T 由任务显式绑定，不用仓库空模板冒充。

直接运行已有 runtime 时，传入原绝对截止和原会话 UUID：

```bash
uv run python rsi-host turn \
  --workspace /absolute/path/to/learning-workspace \
  --evidence /absolute/path/to/new-turn-evidence \
  --prompt-file /absolute/path/to/learning-task.txt \
  --session ORIGINAL_SESSION_UUID --deadline ORIGINAL_DEADLINE_EPOCH \
  --threads 8 --memory-gib 32 --max-turns 64 \
  --readonly /absolute/path/to/approved-history
```

恢复同一会话加 --resume，截止不变。--command-json 改为执行文件中的冻结 argv，不调用模型、无需模型密钥；这也是 runner 使用的冻结推理能力。调用者沿用原任务的次数/费用记录，CLI 不另发一份研究预算。P、M 与 U 的学习内容仍由 Skill 指导，不由新的固定阶段决定。

## 提交与恢复

注册并通过 admission 的任务通过已有 runner 执行：

```bash
# 只检查已注册任务的启动配置，不创建服务
uv run python rsi-host launch TASK --dry-run

# 真实执行研究、冻结交付、平台发布和取分
uv run python rsi-host run TASK
```

文件赛使用 FINAL 中的 replay_argv，在独立交付窗口完整执行并核对格式；Notebook 使用固定版本、实际评分环境、smoke 和平台回执；3LC 需要自己的 verified Run。提交意图、调用、回执与最终分数分层保留，未知 POST 先对账，不重置额度。

准确的请求与 Kaggle 交付合同见[工具文档](../docs/tools/kaggle.md)。外部账号、数据许可和实际机器条件仍需本次任务配置。离线接口测试不能替代真实模型、GPU、3LC 和正式 Kaggle 验收。

## 本地状态与运行边界

本目录的 control JSON、var、evidence、campaigns 与作业记录均为本地状态并被忽略。旧实验继续保留在原工程，迁入的实现不会自动接管或重启它们。比赛内的解法、模型、生成的实际 M 和历史原始轨迹也继续留在各自工作区。

项目不附带某次实验的固定批次、结果、轨迹或已学习经验。kaggle-auto 接入时由外层持有正式提交权限；独立使用本宿主时由已注册 runner 持有发布额度，不能同时用两条发布链提交同一任务。

Notebook 发布的 owner 来自任务 `kaggle_owner`、`RSI_KAGGLE_OWNER` 或 SDK 已认证 username；不使用仓库作者的账号。原生服务启动继承调用者显式配置的 `RSI_*`、`HF_*`、`KAGGLE_*` 和代理变量，原始密钥值不进入服务命令或干跑输出；模型凭据使用 `RSI_KAGGLE_PROVIDER_KEY_FILE` 指向已有安全存储。直接执行 `turn` 可使用调用者环境中的 `RSI_MODEL_API_KEY`，而 systemd 服务启动会在只配置该原始密钥时要求先提供存储路径。模型传输与公开下载可分别配置 `RSI_CODEX_PROXY`、`RSI_PUBLIC_PROXY`；它们是无认证 HTTP 代理地址，凭据不写入命令或文档。
