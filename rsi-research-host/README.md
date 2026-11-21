# RSI 研究宿主

源码导出副本不继承上层工作区的Git身份：只有跟踪本包pyproject.toml的仓库提供host_commit，否则记录null；实际部署源码副本与配置仍由任务固定。Host版本校验拒绝在进入执行前写EXIT.json，保留原始错误，不把无回执误报成科研结果。

新任务可只声明绝对截止、收尾时间与机器资源，不设美元、请求数和字节上限；已有明确上限的冻结任务保持原约束。preflight把未声明的请求/字节上限报告为pass、evidence=null；不能把null当成余额零。价格可用于用量估计，只有设置美元上限时才作为金额准入条件。

交付评分可配置`delivery_validation.coverage_policy:{minimum_usable_fraction:0.95}`。任务的只读Host评分器从候选recipe列出`declared_strategies`，再从实际重放、原始缓存或逐行执行记录计算`strategy_coverage`数组，每项包含`id`及`development`/`test`的`eligible`、`attempted`、`parsed`、`usable`，可附`fallback`、`changed`。没有缓存的声明策略也必须报告，不能从数组中删掉。eligible必须在生成结果可见前按输入规则确定；门控后的模型意见不是缩小分母的理由。Host共享入口核对声明集合和计数关系，以usable/eligible准入并独立计算回退、解析率，预测不变不等于策略没执行。零触发行显式报告，不要求两个数据集触发比例相同。不能照搬研究者的通过布尔值或汇总数。覆盖协议绑定评分回执，旧包重放通过记录不能绕过新任务要求。

完整输出落盘后，在同一推理/收尾脚本尾部调用`python3 /actual/host/rsi-host save-candidate --request SAVE.json`。SAVE使用`workspace`、`task_id`、`candidate`（开发预测路径）、`delivery_path`（目录或归档）、可选`action:checkpoint|finish`及`next_plan`。该入口只登记已有文件，写`RETURN.json`和独立的`CANDIDATE_CHECKPOINT.json`；不运行模型、不编造分数、不宣称交付合格。真正资格仍由原evaluate-candidate验证。先登记再写长报告，原生会话截断也保留明确检查点，未登记的零散文件不自动参与选优。

交付资格评分接收完整目录或归档文件；目录在原`evaluate-candidate`入口统一冻结为ZIP，按内容验证及复用回执。交付拒收保留已有有效开发评分。控制器在每条线终态以及整轮结束时调用现有`close-gpu-jobs`清理对应工作区；该操作只核实/停止已登记作业，不新增或延长GPU授权。

`rsi-host prepare-startpoint --request REQUEST.json`使用所选实际成品和共同评价协议生成起点manifest；`evaluate-candidate`对冻结副本执行指定评分器，或复用调用者明确核对且字节一致的旧结果。评分回执记录成品、协议、来源、有效性和主分数，留在任务侧。请求可用command中的`{candidate}`、`{output}`、`{workspace}`绑定实际路径；原截止控制整个评分，失败保留日志与部分产物。

起点frontiers记录reproduced_best、leaderboard_best与reported_references。报告参照可以显式保留未知的指标、划分、输入条件、微调与数值精度；报告分数、API成品及本机离线权重复现属于不同证据，不因开放模型通过API执行就归为方法不能离线。

这是两周真实实验所用工程能力的源码迁入版本：公开资料与完整 Discuss、代码和资产读取、GPU/3LC、原生 Agent 与隔离执行、P/M/U 装载、冻结重放、Kaggle 发布及取分。实现与回归测试一起保存在本分支，原始运行记录继续留在原实验项目。

同一evaluate-candidate入口支持scope=final：使用固定Host私有证据目录，忽略开发缓存，在首次评分前记录FINAL_ATTEMPT；失败不再次评分，成功后只允许原候选读取回执。原生研究结束和候选锁定后才由控制器调用，私有金标与结果不进入研究输入。样本是否从未参与历史选型/训练由真实来源审计确定，此标志不能替代数据独立性。

研究方法仍是 [P7.1/U004 Skill](../skills/rsi-agent/SKILL.md)。宿主提供能力与原预算约束，不替 Agent 固定研究路线。当前 Kaggle-auto 接入可继续使用；本目录也保留原研究宿主的完整调用方式，便于继续 M/U 实验。

## 代码入口

| 能力 | 本目录实际代码 |
| --- | --- |
| 搜索、规则、Discuss、公榜、代码 | [search_worker.py](control/kaggle19-baseline-20261024/search_worker.py)、[kaggle_discussions.py](control/kaggle19-baseline-20261024/kaggle_discussions.py)、[kaggle_code.py](control/kaggle19-baseline-20261024/kaggle_code.py) |
| Dataset/Model/HF 下载与版本回执 | [baseline_assets.py](src/rsi_ml/baseline_assets.py)、[baseline_sources.py](src/rsi_ml/baseline_sources.py) |
| 本地资产发现、计算池状态与只读接入 | [resources.py](src/rsi_ml/resources.py)，通过主入口 MCP 的 `resources` 调用 |
| GPU 请求、分配和控制 | [baseline_requests.py](src/rsi_ml/baseline_requests.py)、[gpu_sched.py](control/kaggle19-baseline-20261024/gpu_sched.py)、[baseline_gpu_control.py](src/rsi_ml/baseline_gpu_control.py) |
| 实际远端 GPU 执行端 | [remote-runtime/](remote-runtime/README.md)，含作业程序、隔离程序和挂载配置示例 |
| 3LC 官方插件 | [baseline_3lc.py](src/rsi_ml/baseline_3lc.py)、[threelc_job.py](src/rsi_ml/threelc_job.py) |
| 原生会话、隔离和完整命令重放 | [ds41_runtime.py](control/housing-v3-ds41-20261023/ds41_runtime.py)、[ds41_namespace.py](control/housing-v3-ds41-20261023/ds41_namespace.py) |
| 冻结 P、空 M 与学习轮装载 | [baseline_m0.py](src/rsi_ml/baseline_m0.py)、[baseline_learning.py](src/rsi_ml/baseline_learning.py) |
| 准备、检查、登记与启动 | [pipeline.py](control/skills/kaggle-baseline-pipeline/scripts/pipeline.py)、[admit_and_launch.py](control/baseline-completion-20261026/admit_and_launch.py) |
| 文件 / Notebook 发布、提交、查分 | [runner.py](control/baseline-completion-20261026/runner.py)、[code_notebooks.py](control/baseline-completion-20261026/code_notebooks.py)、[publication_support.py](control/baseline-completion-20261026/publication_support.py) |
| 输出有效性 | [delivery_formats.py](control/baseline-completion-20261026/delivery_formats.py)、[delivery.py](control/baseline-completion-20261026/delivery.py) |
| 统一命令入口 | [rsi-host](rsi-host)、[host_cli.py](src/rsi_ml/host_cli.py) |

日期目录保持原名字以保留已有接口和测试关系；其 ROOT 已指向本目录，不导入原实验工程。源码来源及实际适配范围见 [SOURCE.json](SOURCE.json)。历史方法包随源码保留，新准备任务默认 P7.1。

## 安装与本地检查

需要 Linux、Python 3.12+；原生隔离执行还需要 unshare、mount、ip、允许的用户 namespace，以及实际 Claude CLI。GPU/远端执行另需相应 CUDA 环境、SSH/rsync 和资源配置。

从本目录执行：

```bash
uv sync --extra kaggle --extra web
uv run python rsi-host init
uv run python rsi-host check
uv run python -m unittest discover -s tests -v
```

init 仅创建空的本地登记表，不复制旧作业、不创建时钟、不覆盖已有记录。check 核对本地模块及配置是否存在，不调用模型、登录平台、探测 GPU 或声称外部服务已接通。Playwright 浏览器需在所用环境安装，或通过 KAGGLE_READ_CHROMIUM 指向现有版本。

按 [config.example.sh](config.example.sh) 设置解释器、模型端点、工作区存储和必要的外部资源。凭据只从已有存储或环境提供；原来的实验目录、其它项目的 .env 不作为隐式后备。公开下载沿用此部署的网络约定。

本目录从源码 checkout 运行；只安装 rsi_ml 的 wheel 不包含 control 树，不能替代完整源码部署。模型、数据、CUDA 训练环境和官方 3LC SDK/比赛插件不是仓库内的依赖副本。

## 给研究者提供工具

### 统一原生执行接口

原生 CC 通过终态 `result.is_error` 标记错误，Codex 通过 `turn.failed` 标记错误。Host 将错误保存在 `EXIT.json` 的 `native_error`，CC 提供的 API 状态码一并保留。调用方可结合原会话标识和剩余预算决定是否续接。

整组资源入口为`python rsi-host resource-scope --request GROUP.json`，`--describe`只展示实际启动命令。
GROUP指定普通用户uid/gid、cpu_count/cpus、memory_gib、wall_seconds、working_directory和现有command argv。
它使用临时systemd系统服务并以指定普通用户运行；服务内先验证内核实际CPU quota、CPU集合与内存上限，再执行原命令。
这样原控制器及所有继承的研究/计算/服务进程共享整组限制，不复制每角色额度。
调用者需要本机现有sudo/systemd权限；不会修改用户slice的控制器委托或其它任务。
非敏感路径可放environment；凭据只列inherit_environment中的变量名，由调用者既有安全存储装入环境，不能写值到GROUP。
native.cpu_slot为空时使用外层已限制的共享CPU集合，NUMBA/OMP等线程数仍由threads给出；固定cpu_slot保持原分槽行为。

需要固定均分时，resource-scope请求可用partitions给出互不重合、合计等于整组的CPU集合和内存。仅该任务的临时系统服务委托cpu/cpuset/memory，控制器移入control子组，Host在启动每个角色及其自有工具服务之前按native.cpu_slot进入对应子组，并检查实际内核限额。该角色的全部后代共同受子组限制；RLIMIT_DATA仅作为已有进程限额，不能代替合计内存上限。不配置partitions时保留整组共享方式，系统服务继续拥有整组生命周期和总限额。

`python rsi-host native-turn --request /absolute/REQUEST.json`或`rsi_ml.native_execution.run_request`复用原`ds41_runtime.run_turn`，统一CLI、namespace、环境、代理、截止/回执和日志；旧`turn`保持原合同。调用者提供prompt/session/deadline、native路径/资源、cli工具与JSON schema、已有MCP配置和required_servers。结构化结果由Host写回本工作区output_path，Host不承担研究派发或候选选择。

新接口必须提供调用者所有的`model_gateway:{port,owner}`，由其执行跨会话总账；Host只将namespace内model.rsi转到该网关，不生成新预算，也不把真实模型Key传入namespace。MCP通过显式config_path和required_servers连接，缺配置/未连接失败，不降为空服务。stdio客户端继承workspace，`RSI_NATIVE_DEADLINE_EPOCH`使客户端取更早的角色截止，不能延长原绑定。

`services`只启动已有研究/资源服务命令，包含name/command/heartbeat、可选binding、environment_file/pythonpath以及`credential_bindings:{CANONICAL_ENV:{file,variable}}`。凭据引用在Host服务进程局部解析，原件和全局环境不变，原生namespace仅有模型网关局部标记。复用同绑定活服务时不取得其停止所有权；本次新建服务与原生执行都由Host回收。`terminate_tree`按本轮已观察的本地后代回收，覆盖另起session的子进程，不终止外部复用服务。

启动前resource_references沿用原`restore_references`，RESOURCE_MOUNTS纳入同一只读namespace；已有副本保持原位置，是否加载/可执行另外验证。此接口不重写运行中新增资产迁移或原生会话续接体系。

证据包括HOST_REQUEST/HOST_VERSION、SERVICES、LAUNCH、namespace、PAYLOAD_EXIT、events、RESULT及EXIT；其中环境文件仅记录引用、不记录值。CLI/MCP连接、实际工具调用、真实模型行为和GPU/平台结果分别验收。

`native.executor=codex`与显式`native.codex`选择原生Codex，其余Host合同及CC默认路径不变。Host生成任务独有home与Responses provider配置，仅将本地网关标记传入namespace，禁用Codex内建搜索、记忆和自治子Agent；stdio MCP复用同一配置与宿主服务。完整提示（含本回合追加的Host资源事实）通过Codex标准输入传入，避免长反馈超过命令行参数限制，首次启动与resume采用同一方式。每调用保留独立final/schema/原生事件，实际thread ID与逻辑session分别留档；显式resume沿用实际thread ID，不覆盖之前的final。Codex的`configured_required`只表明必需配置，实际工具可达性以原生MCP往返和调用者网关工具schema为证；真实模型ID/用量以调用者Responses原件为证，未确认值保持未知。

已有工作区准备会安装 MCP server、HOST_SUPPORT 与请求合同。工具能力及 root 请求示例见 [HOST_SUPPORT.md](control/kaggle19-baseline-20261024/HOST_SUPPORT.md)。实际启动绑定工作区的服务：

```bash
uv run python rsi-host worker --workspace /absolute/path/to/workspace
```

worker 会处理研究者获准的真实下载、GPU/3LC 等请求；它不是只读查询。原截止、GPU 上限和权限来自该工作区的 control/BASELINE_SUPPORT.json，缺少绑定时不能仅写一个请求就执行。

新任务需要本地资产发现时，同时运行资源服务（不修改已冻结任务）：

```bash
uv run python rsi-host resources --workspace /absolute/task --registry /absolute/deployment/resources.json
```

登记文件由宿主维护 `roots`、`assets`（ID、类型、来源、版本及副本 locations）、`hosts`、`shared_roots`、`shared_store`，可附 `gpu_ledger` 与不含凭据的 `provided_apis`。目录扫描覆盖及深度会返回给研究者，比赛数据显式登记。服务绑定原截止并向工作区注册 `resources` 能力；主 Agent 的 MCP 客户端要求该服务心跳有效，不把客户端存在当成服务可用。

`search` 返回本地模型/数据的完整性与执行端接入方式，`prepare` 优先复用已有共享副本，否则暂存一次，并写 `control/RESOURCE_REFERENCES.json`、`control/RESOURCE_MOUNTS.json` 与 `artifacts/resources/INDEX.md`。远端部署使用本版 worker，按任务读取资源挂载，资源在执行端只读。模型完整不代表运行库兼容或效果已验证。

`write_context`沿用同一资源实现，生成`control/RESOURCE_CONTEXT.json`和Markdown短索引；`status`查询也刷新该视图。已绑定资源服务的native-turn在每次回合开始时把摘要附到真实提示，并在本回合证据目录固定原件。当前任务限额、GPU作业余量、资产完整性/执行端准备方式、目录覆盖和已挂载引用分开呈现；池占用省略其它任务身份。调用者可把该快照与研究者返回一起保留，模型加载、训练和收益仍需实际执行验证。

后继工作区可由宿主调用 `rsi_ml.resources.restore_references(workspace, registry, references)`，沿资产 ID 恢复视图，保持模型/数据原件与经验树分离；最终交付仍声明来源、许可和真实重放依赖。`request_budget` 只写待审批请求，不自动扩额。中断的资源请求以原 ID、原截止恢复，已暂存部分保留。

查看具体只读 / 下载入口的参数：

```bash
uv run python rsi-host read --help
uv run python rsi-host code --help
uv run python rsi-host assets --help
uv run python rsi-host pipeline --help
```

## 多任务GPU预留与控制恢复

`RSI_GPU_REMOTE_POOLS`可登记多个远程部署，JSON按label映射到host、base、indices，以及可选login_user、shared_workspace、local_base、path_mappings、data_view。每张卡及租约带实际主机和部署路径，状态、日志、停止与恢复沿原租约；单值环境供原有部署继续使用。授权indices属于本任务配置，不能把空闲但未授权的卡纳入。整卡租约还检查实时GPU利用率，显存足够但算力繁忙的卡不准入。

多工作区GPU作业时间使用Host已有请求入口，共同绑定gpu_budget_path和gpu_seconds_budget；gpu_budget_owner标识研究线，gpu_owner_seconds_budget是该线的上限。Host加锁预留与结算整组及分项，未知远端作业保留预留，恢复不重置额度，终态结算不重复收取停机时间。I固定均分，D由Director在派发时分配；COST分列作业墙钟与预留，不能称为实际GPU忙时。

可选gpu_job_threads_budget/gpu_job_memory_gib_budget限定远端GPU作业组的CPU/内存总预留；请求threads/memory_gib在同一账本内准入，I可绑定均分的owner上限。请求host选择gpu_hosts中的执行端，已有固定gpu_host绑定仍不能越过。原始显存和扣除2GiB池余量后的可租显存分别返回，避免异构机器照搬某张卡的额度。排队尚无卡的自有请求也可经gpu_control取消，不延长原截止。

同一GPU资源池的所有受管理控制端必须显式设置同一个GPU_SCHED_STATE和RSI_GPU_EVIDENCE_ROOT；不同批次可以使用不同工作区，但不能各写一套预留账本。已冻结部署不原地迁移。新任务绑定可设gpu_avoid_shared=true：分配时要求无其他计算进程和本池活动预留，并登记整卡租约；本池其他任务在租约释放前不会插入，即使首个程序尚未分配CUDA显存。它是协作式预留，不阻止绕过本池直接启动的外部进程，也不保证整机算力隔离。

排队沿用原截止，记录waited_seconds；队列等待不自动补时。远端GPU作业声明、命令、资源和原截止保存在其REQUEST.json，控制端重启先查询原job而不是重新start。相同请求可以收集已完成作业或重新监控运行中的作业；启动回执丢失时先查询状态，无法确认时保留预留并继续有界核对。更换命令或截止必须使用真正的新请求，不通过恢复延长工作。

研究worker在确认旧控制进程已退出后按原job_id和保存的请求截止接管GPU回执；仍活着的控制端不会重复执行。GPU作业停止、日志和释放继续由本任务身份限定。训练优化器检查点、模型恢复及跨卡迁移由实际训练程序支持，此处不提供通用模型迁移框架。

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

准确的请求与 Kaggle 交付合同见[工具文档](../docs/tools/kaggle.md)。外部账号、数据许可和实际机器条件仍需本次任务配置。本次迁移的离线测试与真实本地隔离重放，不等于重新执行了模型、GPU、3LC 或正式 Kaggle 提交。

## 记录位置与迁移范围

本目录的 control JSON、var、evidence、campaigns 与作业记录均为本地状态并被忽略。旧实验继续保留在原工程，迁入的实现不会自动接管或重启它们。比赛内的解法、模型、生成的实际 M 和历史原始轨迹也继续留在各自工作区。

原 Enveda/MABe 专用旧桥及 E01/E02 等固定批次调度不是当前通用宿主入口；其历史来源继续保留，本目录迁入的是可复用的研究、工具、装载与发布实现。四仓库运行边界保持明确：kaggle-auto 接入时外层拥有正式提交；使用本研究宿主时由其注册 runner 拥有原发布额度，不能两边同时提交同一个任务。

## 共同运行前检查

`check` 无参数仍执行原来的本地模块检查。多研究线可复用同一入口，读取架构的 CONFIG v1：

```bash
python rsi-host check --preflight /absolute/CONFIG.json \
  --workspace /absolute/new-prepared-workspace --native-probe \
  --import numpy --import scipy --output /absolute/PREFLIGHT.json
```

CONFIG的`task`、`budget`、`inputs`、`native`与主Agent接口一致；相对路径从CONFIG所在目录解析。`native.python`是实际研究用解释器或工作区的`artifacts/python`，`native.readonly_paths`包含它需要的共享运行库和资源。先按部署配置设置`RSI_HOST_ENV`等原生隔离依赖，仅使用新的已准备工作区；检查会在其artifacts下保存独立证据，不恢复旧研究时钟。

无`--native-probe`只检查配置与宿主文件存在性；有此参数则通过原`ds41_runtime`执行最多30秒的CPU命令，记录真实研究身份、只读挂载中的抽样文件访问及显式请求的依赖导入。缺预算不阻止这项合法CPU检查，但总状态仍为blocked。JSON的`status`为ready、blocked或untested，checks区分pass/fail/untested；blocked返回1，untested返回0且必须检查JSON状态。权重加载、推理、训练、模型后端和GPU作业全部保持untested；文件可读不能证明能运行。三组应使用同一份规则、资源说明及自检配置，评测时再对各自实际工作区核对。

共享GPU输入使用任务实际data_view，不要求JOB.case；远端作业将绝对workspace/data链接的目标只读挂入作业根。修改本地源码不自动更新远端worker，后续GPU使用前需在获准的新部署与预算中核验；CPU自检不构成GPU验收。
