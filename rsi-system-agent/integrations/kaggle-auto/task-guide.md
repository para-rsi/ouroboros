# 当前任务的工具与交付接口

本说明随 CC / DSH 任务冻结。真实任务合同在 `.engine/task.json`，原预算、停止约定、资源与反馈权限以该合同和宿主绑定为准。它不规定研究路线。

CC主入口保存候选时，在solver-result.json顶层同时写next_plan；后续报告用plan_outcome:{what_happened,evidence_refs,decision_changed}关联实际调查、实验和决定。适配器在现有checkpoint/trace中保留计划与实际报告快照；宿主终止、失败和未报告的结果分别标记，不把意图当成已执行，也不因此启动U。S/I/D原生入口使用对应RETURN字段和Host回执。

## 可用工具

文件、命令和编辑使用当前执行器的原生能力。公开研究服务通过已连接 MCP 提供以下工具，也可通过同一客户端调用：

```bash
rsi-agent-tools --workspace /absolute/task TOOL 'JSON_ARGUMENTS'
```

路径及参数换为实际任务值，完整字段读取当前工具 schema。只使用已登记的能力；公开服务、GPU worker 和中途发布服务是独立绑定，不能因为客户端存在就推断服务可用。

| 工具 | 用途及最小输入 |
| --- | --- |
| `web_search` / `web_fetch` | 搜索与网页正文；`query` / `url`（可选 `offset`、`max_chars` 分段读取长文本） |
| `kaggle_read` | 规则、Discuss、榜单、代码；`action` 加比赛、URL 或源码引用 |
| `public_sources` | 按需取得公开来源快照；稳定 `id` |
| `public_asset` | 按需下载/准备 Kaggle Dataset/Model/Kernel 输出（`kernel_output`）、HF 模型（`hf`）与 HF 数据集（`hf_dataset`，均支持 `allow_patterns`/`ignore_patterns` 分片过滤与共享持久化缓存）、GitHub 仓库（`github`）、轻量依赖覆盖层（`python`，`include_deps: true`）或完全隔离的独立 `uv` 虚拟环境（`python_venv`，直接返回可执行 `workspace_relative_python`，彻底避免与底包版本冲突） |
| `resources` | 查询额度和本地资产、准备执行端引用；`action` 为 `status/search/prepare/references/request_budget`，搜索用 `query`，接入用 `asset_id` |
| `gpu_run` | 请求/查询已登记计算；`id`、`command`，资源及输出按宿主 schema |
| `gpu_control` | 已登记作业状态、日志或停止；`id`、`job_id`、`action` |
| `stage_mid` / `mid_status` | 获准时暂存中途候选、读取本组反馈；需要任务名额与实际发布服务 |

示例为占位调用，不是已执行记录：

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

资产调用会实际下载；查询、恢复沿用原 ID 和相同参数，已有回执可以按 ID 读取。`running/pending` 不是完成或失败；`ready` 后核对版本、目录和完整性。`pinned` 指定固定版本，`latest` 通过实际解析取得新版本，不把旧缓存当新资产。未知错误保留原请求，先查状态再决定修复。

搜索、Discuss、代码和资产服务只提供事实与执行能力。读到源码不等于运行成功，完整运行不等于复现历史最好分。模型凭据和平台账号由宿主管理，不复制或更换其他账号。

## 资源额度与解法选择

研究模型的路由是本次执行条件；工作区使用或训练的模型属于解法，可在任务允许范围内自行选择。以 `.engine/task.json`、宿主绑定与工具回执确认设备、总时长、显存及数据访问权限；`gpu_run.mib` 是本次作业的请求量，任务额度是上限，不是推荐模型规模。旧经验中的16/32GiB或公开Notebook硬件不自动成为本任务额度。

已授权范围内的更大模型、外部数据、训练或新构造由研究者决定，无需操作者逐一指定。工具只能使用已登记资源；需要更高额度或新服务时，通过实际绑定的请求渠道说明具体需求、依据与最小验证。没有资源扩额渠道就将请求和阻塞写入RUN_STATUS并报告，不编造扩额工具，也不自行改合同。

长训练的脚本应保存可实际恢复的训练状态，包括所需模型/适配器、优化器、调度器、进度与随机状态，记录数据和配置。恢复先查询原GPU作业，仍在运行时重新接管其控制，不启动第二份；模型训练进程已退出时，由具体训练程序从检查点恢复，沿用本研究截止并保留原失败成本。GPU控制端重连不等于任意模型优化器状态都能自动恢复。

## Notebook 调试与正式反馈

`KAGGLE_AUTO_TOOLS` 及 socket 由外层提供。先查看该工具的帮助：

```bash
python "$KAGGLE_AUTO_TOOLS" --help
python "$KAGGLE_AUTO_TOOLS" notebook-source --kernel OWNER/NOTEBOOK \
  --version 3 --version-id BEST_SCORE_RUN_ID --operation-id public-source-v3
python "$KAGGLE_AUTO_TOOLS" notebook-push --folder ./artifacts/notebook \
  --operation-id candidate-debug-1
python "$KAGGLE_AUTO_TOOLS" notebook-status --operation-id candidate-debug-1 \
  --filename submission.csv
```

上传和执行有实际成本，必须符合本任务授权、次数和可见性要求。目录包含源码和实际 `kernel-metadata.json`，依赖与评分机器匹配；沿用同一操作 ID 查询目标输出，不因本地超时盲目重传。工具还提供 `dataset-push` 和 `notebook-output`，以实际帮助为准。

正式比赛提交与按 ID 查分由外层控制器负责，研究者不直接调用平台提交或查询其他组成绩。仅使用本地验证、获准 Notebook 调试，以及本任务显式提供的本组正式反馈。`stage_mid` 只暂存，`mid_status` 读取本组 `MID_FEEDBACK.json`；缺少名额或 publisher 时不能提交，已有文件不证明已获正式分数。

有正式 submission ID 后，发布方继续查询该 ID；空分未知，零分/负分如实保留。工具失败不续预算，停止后不补训练、推理或上传。

## 候选交付

完整写入工作区内的候选文件，再原子写 `.engine/solver-result.json`。研究中用 `running` 保存当前有效候选，结束时按宿主停止约定用 `completed`；不能交付时用 `failed` 并保留已有产物。具体值来自真实测量：

```json
{"status":"running","candidate":{"type":"file","path":"candidates/v1.csv","validation":{"metric":"实际指标名","value":0.0,"split":"实际划分说明"}}}
```

示例分数不得照抄。发布后不修改同一路径的字节，新候选使用新路径。完成真实 Notebook 调试且目标输出存在时，候选写为：

```json
{"status":"running","candidate":{"type":"notebook","operation_id":"真实成功调试ID","filename":"submission.csv","validation":{"debug":"COMPLETE"}}}
```

此处是研究者候选格式；带 `engine_protocol_version` 的外层结果由适配器生成。适配器检查格式和文件边界，方法与评价的有效性仍由研究者判断。Notebook COMPLETE、交付 completed 与正式评分分别是不同事实。

固定时长任务保存候选后仍在原研究窗口内工作，正常回合退出会续接原会话；研究截止后交出最后有效候选，交付预留属于原总预算。普通自主任务按证据决定结束。认证、明确配额耗尽或提供方故障单独记录，普通 429 和网络失败不冒充配额用完。

## 过程记录与恢复

沿用本任务文件，保留失败和未知事实：

- `RUN_STATUS.md`：当前 T、实际使用的 Skill/M、有效候选、作业和下一步。
- `EXPERIMENTS.jsonl`：追加实验修订，不覆盖原记录。每行含 `schema_version=1`、稳定 `experiment_id`、`parent_experiment_id`、`status`（planned/running/completed/failed/interrupted）、`hypothesis`、`change`、`metrics`、`decision`、`artifacts`（工作区相对路径）和 `cost`；未知用 `null`。
- 原生会话保存实际工具过程；需要补充观察时使用 `TRACE.jsonl`。
- `RESULT.md`：最终候选、真实成绩、成本、失败、未完成项及下一步。

适配器维护 `manifest.json`、`trace/events.jsonl`、`experiments/index.jsonl`、`submission/manifest.json` 与 `summary.md`，不手改这些视图。真实 submission ID 来自外层回执，不猜测。

恢复先查询原会话、作业、外部请求与已有产物，保持任务身份、原截止和原冻结 P/M/U。源仓库更新不升级已经冻结的任务；研究只修改 T 和追加 H，学习在另行获准的任务中进行。
