# 迁入的研究宿主工具

这些入口原属于实验项目 `unified-rsi-ml-mvp-20261015`，现已将可复用实现迁入本仓库 [research-host/](../../research-host/README.md)。下表源码路径均相对 research-host，可从其 rsi-host 入口运行；原始任务状态和比赛产物未搬入。四仓库的已有平台接入继续保留，使用本宿主时单独绑定工具、凭据和原预算。

原实验绑定、真实数据与凭据、项目 Python 环境、仍有额度的任务和对应 worker 是使用前提。请求写在研究工作区根目录，`control/` 为宿主只读区域；完整写入临时文件后原子替换请求。新动作使用新 ID，查询同一动作保留原身份。以下均为说明示例，本次没有投递请求。

## 工具与源码目录

| 工具 / 入口 | 实现（LAB 相对路径） | 输入 → 输出 / 行为 |
| --- | --- | --- |
| 原生研究 Agent 与冻结命令重放 | `control/housing-v3-ds41-20261023/ds41_runtime.py` | `run_turn` 启动/恢复原生会话；`command_override` 执行命令，不调用模型 |
| 研究工作区准备与启动 | `control/skills/kaggle-baseline-pipeline/scripts/pipeline.py` | preflight、sync、discover、prepare、admit、launch；有些阶段会下载或启动研究 |
| 研究服务、GPU/CPU 与原截止 | `control/baseline-completion-20261026/admit_and_launch.py` | 已注册任务 → 有界用户服务；`--dry-run` 不创建服务 |
| 环境依赖与加载检查 | `control/baseline-completion-20261026/model_runtime_prepare.py` | 按任务准备依赖、模型环境和相应探针 |
| MCP 工具注册 | `control/skills/kaggle-baseline-pipeline/templates/mcp_search_server.py` | `web_search`、`web_fetch`、`kaggle_read` |
| 工具请求与回执服务 | `control/kaggle19-baseline-20261024/search_worker.py` | 处理独立搜索、公开资产、GPU/3LC 请求与控制，不让耗时训练阻塞全部读取 |
| 网页搜索 / 正文抓取 | `src/rsi_ml/baseline_search.py` | 查询/URL → 带来源的事实资料；事实服务不替研究者选路线 |
| Kaggle 公榜与 Code 列表 | `control/kaggle19-baseline-20261024/kaggle_read.py` | leaderboard、code_list；含浏览器读取/回退能力 |
| 官方规则与 Discuss | `control/kaggle19-baseline-20261024/kaggle_discussions.py` | rules、discussion_list、discussion_read，官方接口读取 |
| Notebook / Script 源码 | `control/kaggle19-baseline-20261024/kaggle_code.py` | 结构、完整单元格或全文，含依赖和版本信息 |
| 公开候选包与宿主 SDK | `src/rsi_ml/baseline_sources.py` | 发现/准备候选；`host_kaggle_api()` 提供原账户的 SDK 入口 |
| Notebook 配置提取 | `control/meta/inspect_public_notebook.py` | 提取模型/数据、设备放置、量化与执行条件；静态线索不是运行证明 |
| 公开 Dataset/Model/HF/ImageNet 资产 | `src/rsi_ml/baseline_assets.py` | `PUBLIC_ASSET_REQUEST` → 实际文件、版本、大小与来源回执 |
| GPU 分配与执行 | `control/kaggle19-baseline-20261024/gpu_sched.py`、`src/rsi_ml/baseline_requests.py` | `GPU_REQUEST` → 作业/分配、日志、输出与释放记录 |
| GPU 状态、日志与停止 | `src/rsi_ml/baseline_gpu_control.py` | `GPU_CONTROL_REQUEST` → status/logs/stop 回执 |
| 3LC 官方插件训练链 | `src/rsi_ml/baseline_3lc.py`、`src/rsi_ml/threelc_job.py` | import/train/predict、状态/停止；保留 verified Run 来源 |
| M0 冻结绑定 | `src/rsi_ml/baseline_m0.py` | 原 P、空 M、U 关闭与输入视图校验 |
| 学习轮装载 | `src/rsi_ml/baseline_learning.py` | 新工作区装入指定 P/M/U/H；不生成经验内容 |
| 冻结推理、格式与正式发布 | `control/baseline-completion-20261026/runner.py`、`delivery_formats.py`、`delivery_preflight.py`、`publication_support.py` | 研究结果 → 独立重放/验证 → 提交/查分，保留原时钟 |
| Notebook 发布 | `control/baseline-completion-20261026/code_notebooks.py` | 评分环境与 smoke、资产、kernel 版本、平台运行、正式提交 |

## 搜索、Discuss 与公开代码

MCP 可用时，研究 Agent 使用工具名 `mcp__search__web_search`、`mcp__search__web_fetch`、`mcp__search__kaggle_read`。调用参数示例：

```json
{"query":"site:kaggle.com COMPETITION validation discussion","count":8}
```

```json
{"url":"https://www.kaggle.com/competitions/COMPETITION/discussion/TOPIC_ID"}
```

`kaggle_read` 的调用示例：

```jsonl
{"action":"rules","competition":"COMPETITION"}
{"action":"leaderboard","competition":"COMPETITION","limit":20}
{"action":"discussion_list","competition":"COMPETITION","sort":"updated","limit":30}
{"action":"discussion_read","url":"https://www.kaggle.com/competitions/COMPETITION/discussion/TOPIC_ID"}
{"action":"code_list","competition":"COMPETITION","sort":"score","direction":"higher","page":1,"limit":30}
{"action":"code_read","ref":"OWNER/NOTEBOOK","version":"3","full":true}
```

代码阅读也可用 `cell: 2` 展开单个完整单元格；默认结构预览不是全文，`truncated` 需要继续检查。指标方向由当前任务确认，不照抄 higher。列表徽章、当前源码版本、最高分版本、实际执行结果分别核对。

原生 MCP 不可用时，通过 `artifacts/python artifacts/host_tool.py TOOL JSON_ARGUMENTS` 使用同一宿主服务。

请求经 `artifacts/mcp-search/req-*.json` 与 `resp-*.json` 交换，受原任务截止限制。另有根目录 `RESEARCH_REQUEST.md` → `RESEARCH_RESPONSE.json` / `RESEARCH_ASSIST.md`，用于事实问题；失败保留失败。宿主修复 Discuss 时会查实际读取链，而不是因网页外壳为空就认定帖子不存在。

调用参数以工作区实际部署的 schema 为准。公开榜单工具只返回公共排名行；账号个性化提交面板与浏览历史不进入公共资料响应。

## 公开候选与资产

根目录写 `PUBLIC_SOURCE_REQUEST.json`：

```json
{"id":"public-sources-1"}
```

读 `PUBLIC_SOURCE_RESPONSE.json` 与返回包的 INDEX/result，再按问题展开源码。候选包是可检索缓存，不是已经完成复现的答案；刷新失败保留最近可用包及旧时间，不拿它冒充最新。

`PUBLIC_ASSET_REQUEST.json` 的互相独立示例：

```jsonl
{"id":"data-1","kind":"dataset","ref":"OWNER/DATASET","mode":"latest"}
{"id":"model-1","kind":"model","ref":"OWNER/MODEL/FRAMEWORK/VARIATION/1"}
{"id":"hf-1","kind":"hf","ref":"OWNER/MODEL@COMMIT"}
{"id":"imagenet-1","kind":"imagenet","ref":"resnet34"}
```

读 `PUBLIC_ASSET_RESPONSE.json` 的状态、`resolved_version`、文件位置、大小与原始来源。latest 使用未带版本的 ref，先解析真实版本再取回；固定版本请求保留精确版本。HF 原权重与量化/转换副本分别保存。公开 Notebook 的上游输出 `kernel_sources` 也是依赖，不能只挂 model/dataset。

下载失败先检查准确引用、权限、版本、已有缓存和依赖；磁盘大小、主存和单卡显存分别判断。文件到本地不代表已挂进远端 GPU 或 Kaggle Notebook，必须检查相应执行输入。

## GPU 作业与控制

根目录 `GPU_REQUEST.json`：

```json
{
  "id":"train-1",
  "mib":4096,
  "seconds":600,
  "command":["/PATH/TO/BOUND/GPU/PYTHON","artifacts/train.py"],
  "push_paths":["artifacts/train.py"],
  "outputs":["artifacts/result.json"]
}
```

解释器、资源和时长使用当前绑定，不照抄示例。读 `GPU_RESPONSE.json`，保存 job_id、真实设备与状态。每个工作区一个活动 GPU 作业，3LC 训练也占用该槽位；排队过期不能解释成显存不足。排队和执行都消耗原时长。

根目录 `GPU_CONTROL_REQUEST.json`：

```json
{"id":"logs-1","job_id":"ACTUAL_JOB_ID","action":"logs","paths":["artifacts/train.log"]}
```

action 为 status/logs/stop，响应 `GPU_CONTROL_RESPONSE.json`。失败/停止后仍独立取回已声明的各个输出；某文件缺失不阻断其余文件取回。取回文件仍需验证，失败状态和成本不抹去。

## 3LC 官方插件

前提是宿主已登录并有本场插件/数据/账号绑定。`THREELC_REQUEST.json` 接受 import/train/predict；训练与预测使用原任务 GPU 槽位、官方插件和自己的已完成操作来源。

```json
{"id":"train-1","operation":"train","data_id":"original","seconds":600,"mib":12288}
```

上例仅演示路由字段，完整训练参数按该任务 `training_parameters` 与比赛插件核对，不能把缺失参数当成已准备就绪。`original` 必须对应本工作区成功的 import。predict 使用已完成训练的 `train_id`。

读 `THREELC_RESPONSE.json`；控制请求 `THREELC_CONTROL_REQUEST.json` 使用 `request_id` 加 operation=status/stop，读对应 RESPONSE。普通 YOLO 训练日志不能替代比赛要求的 verified Run；最终提交交给原 `baseline_3lc.deliver` 和 publisher。

## smoke 与交付记录

Notebook 的实际评分机器、显存、网络与 model sources 在 `control/SCORING_ENV.json`。必要的加载/前向 smoke 经已有 GPU 工具执行，研究者把测量写根目录 `SMOKE_RESULT.json`，不写只读 control。smoke passed 只证明其覆盖的部分，不能代替完整推理和正式质量分。

文件赛 `FINAL.json` 基础字段：candidate、bundle_dir、submission_csv、replay_argv、development_evidence、source_references；replay_argv 是参数数组，含 `{output}`。Notebook 交付另有 notebook_dir，3LC 使用 threelc_train_request_id。不要把这三种结构拼成一份伪通用合同。

已有任务正式取分由 `runner.py` / `code_notebooks.py` 推进，详细步骤见[Kaggle 提交说明](kaggle.md)。runner 本身会执行推理和平台写入，不是恢复状态的只读入口。

## 学习装载、轨迹与预算

`baseline_learning install` 只将指定 P/M/U 与基线 H 装入新工作区；`check` 校验绑定。M 可以是显式空索引，基线失败可以没有分，但要有真实身份。研究阶段继续冻结方法，另一个获准学习阶段才生成下一版文本。

```bash
# 在 research-host 根目录检查指定已有工作区
PYTHONPATH=src .venv/bin/python -m rsi_ml.baseline_learning check /path/to/workspace

# 已注册任务的启动干跑，不创建服务
.venv/bin/python control/baseline-completion-20261026/admit_and_launch.py TASK --dry-run
```

源轨迹为 job 的 `turn-*/events.jsonl`；工作区 PROGRESS/EXPERIMENTS/SOURCES/FINAL 与正式回执共同组成 H。按会话核算累计费用，恢复后的 cumulative cost 不重复相加。候选文本、实际后继成绩和采用决定组成 R；没有结果或缺少费用字段时保留未知。

本页描述当前源码接口。研究和学习的实际记录由各自任务保存；本仓库不附带它们。学习使用原生 runtime 按 U 生成候选，装载使用 baseline_learning。
