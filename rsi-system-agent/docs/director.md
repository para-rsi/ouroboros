# Director 与独立研究实例

`rsi-agent-director` 是任务内的 S/I/D 入口：S 运行一个完整研究 Agent，I 按本轮 max_executors 运行互不交换发现的实例，D 由 Director 按真实返回决定下一步。现有 `rsi-agent` 单 Agent / kaggle-auto 入口保持可用。P/M 不在运行中更新，U 关闭。此入口不自动发布或提交平台，也不自动开展架构比较。

研究判断在 `director_role.md`、`executor_role.md` 和冻结 P/M 中。Main保留任务身份、反馈revision、总预算/截止、返回和最终候选，不内置路线/Selector/Reviewer。director_native仅通过显式Host CLI接口（`rsi-host native-turn` / `terminate-tree` / `implementation-snapshot` / `candidate-gains`）传递角色工具、schema、请求与快照校验，不直接导入Host内部Python模块或硬编码其源码目录；原ds41_runtime.run_turn统一CLI/namespace/环境/代理/回执/日志，Main不再维护第二份执行层。Director用Read/Bash查询，Executor用Read/Edit/Bash；普通命令不额外逐项限制，写入边界由Host namespace和任务授权承担。

## 启动

D的Executor以finish结束当前局部分配，把结果交回Director，不自动反复续接同一已完成路线；显式checkpoint或可恢复的执行中断仍可续接。S/I的整组固定窗口续接和Director整组固定截止保持不变。

新原生工作区使用任务名短前缀与已有会话UUID生成远端campaign ID，避免运行目录的大小写、下划线或长度导致远端拒绝；真实任务名和工作区对应关系保留在STATE中。已有工作区恢复时沿用原路径，不重命名或覆盖旧记录。Host在任何远端启动前识别的非法ID作为确定未启动处理，释放租约与预留，不进入未知作业轮询。

需要强公共起点时，先用显式Host的`rsi-host prepare-startpoint --request REQUEST.json`评价所选实际成品并产生manifest。请求给出`candidates:[{id,role:initial|public,candidate,startpoint}]`、`evaluation:{metric,mode,command,expected,known_results}`、原deadline、evidence和output。代码页分数可登记为未确认线索，实际最强有效成品决定起点。`CONFIG.startpoint_manifest`将选定目录绑定到共同task与独立任务，保留initial/public两个评分参照。

配置`evaluation`后，研究者返回的成品由Host的`evaluate-candidate`异步验分。command使用`{candidate}`、`{output}`、`{workspace}`占位符，输出必须含valid和主指标；expected绑定任务协议。known_results仅引用宿主调用者已核对、且与实际成品字节一致的旧重放，记录复用来源。选优统一读取Host回执，保留研究者原返回。RESULT.gains提供相对旧起点、公共基线的开发分差，来源归因仍依据真实实验记录。

起点manifest的frontiers分开记录reproduced_public_best、public_page_best、leaderboard_best，每项有value、metric、verified、verification及来源/核查时间。第一项只由Host已验分的public候选导出；页面标分和榜首是独立来源，未提供则明确unknown，不能把badge当复现分。冻结本轮已知视图，实时刷新应另留新来源，不能悄悄改写本轮参照。

续接的previous_checkpoint.research_progress包含：相对实际本轮起点的Host实测增益、距已知最好数字参照的差距、剩余研究秒数和时间占比、剩余请求及占比。I只统计本实例分配，D统计整组；没有Host测量不伪造增益。跨本地估计/平台协议的差值只作描述，页面或榜首参照保留自己的验证状态。新候选未交回时仍使用本线最好已存有效候选。

需要Host私有最终留出时，CONFIG.final_evaluation给出固定的Host私有evidence目录、private_paths及evaluation评分命令/协议。金标不进入P/M、起点、历史、资源登记或工作区；输入中只提供获准的无标签预测材料。选定成品需包含该任务要求的冻结预测，终评命令只评分，不追加训练或模型调用。控制器锁定最终候选、关闭原生进程后，才在原总截止内调用同一Host evaluate-candidate入口的scope=final；结果只留在结束后的RESULT.final_evaluation及Host私有回执，不用于选择或续接；终评墙钟计入原总截止，并在其后关闭研究账本。

final目录对该留出固定，不能每个候选另建一份。Host排除开发缓存，在评分前写FINAL_ATTEMPT；失败不重评，同一成功候选只读既有回执，不同候选不替换。恢复只可核对既有结果或在原窗口内完成尚未尝试的终评，不重开模型额度。私有路径若被输入、可写工作区或登记资源覆盖则在启动前拒绝。该机制不证明样本从未参与历史训练/选型，真实留出还必须有来源审计，缺失时不配置成已就绪。

RETURN.route_reviews承载研究者对不可行或无高收益方向的判断、实际查证/实验引用、与host_resource_facts的consistent/conflict/not_checked关系及未知项。D由Director据此决定改派；S/I用于事后核查。宿主不扫描这些文字决定选路或阻止候选，研究窗口和原总预算仍独立生效。

起点frontiers同时保存Host实际重放最好reproduced_best、官方榜首leaderboard_best和reported_references列表。每个参照带来源、指标、输入条件、划分、微调和精度及核实状态；缺项为unknown/null。API已执行与开放权重方法可离线、本机离线复现尚未完成分别记录。metric_family可声明本地与平台的同名指标族；跨划分差值仍只作描述，未知或未核实参照不用于确定的差距数值。

可选solution_api在同一既有模型网关下提供`http://model.rsi/task-api/models|forecast|call|cost`的POST接口；密钥留宿主，研究者用原生文件/Bash调用，不新增控制Agent。此任务接口按DS/GLMFlash范围接纳任务预测/数据生成，禁用工具代理；正式调用前登记样本/路数/最大请求及成本预估，调用按ID保存回执，重复查询不重放、未知中断保留。输入可使用已登记数据/自己工作区内图片fileURI，由宿主编码，图像预处理和推理参数仍由研究者决定。EXPERIMENT_API_COST及提供方原始usage与控制调用COST分账，推理窗口服从原研究/子任务截止，最终离线交付合同不变。

每次保存候选保留研究者的next_plan，后续plan_outcome与该候选ID成对写入现有candidates状态和candidate.followup事件；Host分数、原生记录、报告缺口和失败各有来源，旧返回缺少计划时不补造。D从已返回候选目录派发时记录实际code_parent_candidate_id；若仅继续其问题但从共同代码起步，可显式传followup_candidate_id，计划跟进与代码派生分别保存。CC主入口同样在原checkpoint/trace保存计划、实际报告和宿主终态快照。以上只是未来U的真实经历，不调用U。

Executor RETURN可加`action:checkpoint|finish`，旧返回缺省finish。checkpoint经验证保存后续接同一工作区、原生会话、原截止与请求账本。`research_stop_policy:fixed-deadline`配合`delivery_reserve_seconds`把研究期有效返回作为阶段候选，在研究截止选择已保存的最好候选；没有有效阶段候选时，S/I在原总截止内续接原会话，用文件工具整理已有成果并交付，不再启动研究服务或新实验。原生S/I/D对照统一要求fixed-deadline并明确原预算内收尾预留；agent-decides仅保留工程模拟fixture的控制流用法。Director也可checkpoint，固定窗口在研究阶段延续、closeout阶段最终选定。副本、评测回执、续接和失败留在本轮目录，输入与其它I实例保持只读隔离。时间预留不另增模型请求；请求耗尽仍可能导致无法交付。

S/I/D可声明非零`budget.gpu_seconds`，绑定相同的`mcp.binding.gpu_seconds_budget`、显存和现有GPU服务。各工作区通过Host在整组`control/GPU_BUDGET.json`中加锁预留、结算GPU作业墙钟，含排队；每条线分别记账，续接不重置。I固定均分，不转移余额；D在子任务`budget.gpu_seconds`中分配上限，未分配的线为0，Director不直接开展GPU实验。未花掉的时间仍属于整组，下一条获分配的线可使用。实际加速器忙时无法确认时，COST.gpu_seconds为null，作业墙钟和预留单列。

`max_executors`为本任务按实际资源登记的正整数容量，不再限制为2；I声明同样数量的独立任务。GPU工作区使用唯一平铺目录名，避免不同线因同名`workspace`误用同一远程身份。`native.workspace_root`可绑定既有GPU部署目录，`data_path`提供任务数据视图。Host的`RSI_GPU_REMOTE_POOLS`按机器登记SSH目标、base、授权indices、shared_workspace、local_base及必要的path_mappings/data_view；租约保存各卡的实际部署，恢复/查状态/停止沿原部署。`gpu_avoid_shared:true`要求无外部进程、无已有租约且GPU利用率为0，分配前再次检查。单值环境配置仍供已有部署使用；授权列表属于任务环境。

GPU请求可通过host选择已登记执行端，threads/memory_gib在已绑定GPU服务组额度内分配；共享账本预留CPU/内存至终态，I固定均分，D共享整组余量。研究CLI条件组与远端作业的CPU/内存应从同一总额分别划定，不能每条线各取得一份整组资源。原生路径、包ABI、原始空闲显存与扣除池余量后的可租显存分别呈现。排队请求可经已有gpu_control停止，后续真正的新工作另用请求ID和原截止。

从 [配置模板](../examples/director-native.json) 建立本任务配置。模板的预算和授权为空，不能直接启动；绝不借用旧实验额度。所有文件路径用绝对路径，模型 endpoint 不含凭据。`native.host_source` 必须是包含共同自检和原生隔离实现的 Host checkout；具体部署由操作者绑定，不隐式寻找旧实验树。

研究模型单次输出模板为8192 token，与实际量子三组设置一致；CC主入口未显式指定maxTokens时也使用8192，显式任务限额仍随合同绑定。原数学4096配置和其失败原件保留，不原地改写已冻结任务；新的研究配置采用8192。截断后的续接仍受该回合已绑定上限与原总账约束。

先用该 Host 的原入口运行共同自检：

```bash
python rsi-host check --preflight /absolute/CONFIG.json \
  --workspace /absolute/new-prepared-workspace --native-probe \
  --output /absolute/PREFLIGHT.json
```

预算、输入、实际 Host 必须匹配，CPU namespace 必须通过。无模型自检通常返回 `status:untested`；只要没有 blockers，它不阻止已获准的首次模型验证。模型路由、认证和权重执行的未知不会因此变成通过。

```bash
rsi-agent-director --config /absolute/CONFIG.json --run-dir /absolute/new-run
rsi-agent-director --run-dir /absolute/new-run --status
rsi-agent-director --run-dir /absolute/new-run --stop
rsi-agent-director --run-dir /absolute/new-run --resume
```

真实 key 只从 `KAGGLE_AUTO_API_KEY` 进入宿主网关，不写配置或传入研究 namespace。命令日志、实际 argv、原生版本、返回模型 ID 和原始提供方使用量保存在本轮目录。恢复继续原截止、账本、冻结输入和已有返回；原生进程仍活着时拒绝重启，先对原 run 停止。可识别的提供方断流和Codex输出长度截断保留失败记录，在剩余额度内续接原生会话，先核对产物与作业；长度截断回合提示拆短输出，不自动提高单次上限。认证与额度错误不作断流重试。已关闭账本不重开，其它无返回失败保留原件，重新派发需要新的任务ID。

## 共同MCP绑定

CONFIG.mcp可声明required、tool_capabilities、research_service_python、resource_service_python、resource_registry、host_environment_file、credential_bindings和既有resource_references。S/I/D使用同一配置来源；每实例都有独立workspace、BASELINE_SUPPORT、客户端、请求和回执，不共享可写目录。mcp_binding.prepare复用bridge.write_mcp_config，冻结现有tools.py到control/mcp-tools.py；服务仍是已有host_tools.service和Host resources，执行/服务生命周期由Host统一管理。

`native.executor`默认`claude`；显式`codex`时绑定`native.codex`，使用同一Host namespace与服务生命周期。Codex使用任务独有home、Responses模型网关、显式required MCP、JSON schema/每调用独立final文件；禁用内建web search、memories与multi_agent，不装入操作者登录态。原生实际thread ID与调用者逻辑session分别留档，同线程resume保留各次输出；它不替代控制器原有的中断恢复规则。CLI的`configured_required`回执只说明配置，真实工具schema/调用与provider模型ID分别从网关和原生事件核实。

Responses与Messages都经ModelBudget准入、限制单次输出、保存原始请求/响应及已知usage；原生重试每次重新准入。多个条件可通过`Controller(..., budget_parent=batch_budget)`使用同一个`ModelBudget`父账本；父账本先预留真实尝试，条件子额不能增加全批额度。父账本按`S/owner`、`I/owner`、`D/owner`汇总并指向各条件原始证据，子账只是该条件的视图；恢复保留未知请求，已关闭账本不重开，所有条件共用不延长的总截止。协议缓存字段保留原义；供应商账单未知时不编造，配置价表的保守金额与真实账单分开。研究服务使用具有完整依赖的项目解释器；`research_service_pythonpath`用于显式装入冻结源码。仅把另一环境的site-packages拼进不完整环境不算依赖验收，应实际导入并检查服务子进程读取，避免顶层模块可发现但传递依赖缺失。

stdio metadata使用标准serverName/transport/command/args，现有task.mcp_servers也可显式传入。配置MCP后，required服务器必须真实连接；任一必需服务/依赖缺失明确失败，不能静默用空MCP。凭据只引用Host私有文件/变量，例如credential_bindings:{DEEPSEEK_API_KEY:{file:/absolute/private.env,variable:REGISTERED_SEARCH_KEY}}；Host只在对应服务环境中映射，原件与全局环境不变，不给Agent实际Key或私有文件挂载。

已有同能力/范围绑定保留原期限，角色取更早截止，不重注册或延长。启动前既有resource_references由Host.restore_references恢复、RESOURCE_MOUNTS只读接入；不重复下载本地模型。发现、可访问、可加载和可执行分别记录。运行中新增资源映射仍遵循原Host协议，本接线不提供新的资产迁移框架。

S/I 使用 `independent_tasks`，每项有 `id, question, hypothesis, startpoint, metrics, rules, budget, return_conditions, boundaries`。S 一项；I 与 `max_executors` 一致，容量由本轮实际资源配置。每项 `budget.seconds` 在全局截止内截断。I 的 `model_requests`、`request_bytes` 各固定为全局总数整除实例数，不能转移未用额度；`selection:{metric,mode:min|max}` 只按开发指标选优，同分按任务 ID。S 允许在单 Agent 内多路线、分支和训练并行。

D 从共同起点开始；Director写DECISION.json或StructuredOutput，含id、based_on_revision、action、reason、evidence_refs，action为dispatch/stop/wait/finish。开线、继续、改派和整合都使用显式任务；整合必须指定返回候选目录及重验证要求。每项起点是共同输入或此前已返回候选目录，不能共享可写工作区。最终finish明确选择一个成功返回的文件，没有有效候选就是失败。

## 最新反馈与收尾预留

活动任务的反馈使用`status`和`execution`宿主事实；`return:null`，前一轮结果单独放在`previous_return`。自动续接的截断错误不冒充当前轮失败。Director看不到运行中工作区是隔离策略，不能据此认定任务或产物消失。全部执行槽空闲时，`director_idle_turn_seconds`（默认180秒）限定一次控制回合：到点先处理已保存的决定，否则保留原生会话续接并要求交出调度决定；全局截止、输出与账本不变。

Director提示只投影任务现状、结果标量与简短结论、候选和历史动作；完整记录仍在只读live状态与原始任务文件中，按task_id/decision_id定点读取。同一原生会话续接仅补当前事实，不重发全部初始上下文。

保存相同的冻结候选是幂等操作，不复制新检查点或增加反馈revision。无活动线时反复finish同一候选必须给idle_rationale，按明确等待处理；新证据仍会唤醒决策。提示仅携带当前revision/phase的准入错误，旧错误保留在账本中而不冒充当前阻塞。

源码副本未被当前Git库跟踪时，`code_commit`/`host_commit`记为null，不借用上层工作区的HEAD；任务仍保存实际源码副本、补丁、配置和implementation快照。真实checkout继续使用所属仓库版本校验，Host在版本拒绝时也写退出回执。

整组CPU/RAM限制由Host的`rsi-host resource-scope --request GROUP.json`交给systemd/cgroup执行。
该入口创建指定普通用户的临时系统服务，启动原控制器命令之前读取实际cpu.max、memory.max和CPU集合；
控制器、研究者、普通计算子进程及其自有MCP服务共同受一份上限约束。只写每个角色的线程/内存字段不代表整组限额。
共享组内，`native.cpu_slot:null`保留组的完整CPU亲和性，线程环境仍使用native.threads；
S和D可使用同一共享池，I沿原cpu_slot与每实例半额维持固定分配。共享模式须由显式整组限制入口启动。
CPU/内存配置检查和实际内核限制需分别记录，未委托CPU控制器的用户slice不能冒充CPUQuota已生效。

D 组的研究返回、执行位释放和阶段切换推进反馈 revision。CC 或 Codex 遇到已确认的模型连接中断后，控制器保留完整失败回执。若 Executor 没有新候选或评分，并已排队续接原任务与会话，当次事件标记为 `feedback_changed=false`，正在做决定的 Director 可以继续。发现候选、任务真正结束或进入收尾时仍按新 revision 审核决定。

Director 和 Executor 的连续传输重试从 2 秒开始退避，逐次翻倍，最高 60 秒。等待状态持久化到任务账本，其他执行位可以继续工作。重试沿用原截止、会话和预算。Director 的旧反馈失效时，控制器保留原始会话和已用成本，使用最新状态重新调度。每次原生调用单独保留证据目录。决定生效前再次核对 based_on_revision、截止和剩余预算，同一决定 ID 只执行一次。

Director的live/STATE.json及live/COST.json是持续更新的只读目录视图，包含当前反馈revision、任务状态、时间、总额、已用、剩余和阶段；COST视图标view_only，唯一账本仍为根COST.json，不得重复加和。目录挂载使原子替换的新文件可见。使用原生Read/Bash和--add-dir声明可读目录，普通cd/echo/date及管道可执行；只读写入边界由namespace实际执行，而不是假定命令前缀规则能够覆盖所有组合。

D配置closeout:{seconds:300,model_requests:8}表示从本轮总额内保留最后5分钟和8次请求。任何研究角色（包括研究阶段的Director）都不能消费保留请求；达到任一研究截止/请求边界便进入closeout，停止仍在研究的本轮任务并刷新Director。最终回合只能finish或停止已有工作，不能新派研究/整合。收尾优先晋升Director已保存的选择；若没有可用选择，配置了Host评分与交付门禁的任务使用既有合格候选队列（含T0）保底。用户停止不触发此回退；最终锁定或私有评测开始后不得换选。所有重试仍受原总截止及已配置的请求、字节上限限制。这不是额外预算，也不保证模型一定成功。S/I不使用Director专属closeout配置，固定窗口使用前述delivery_reserve_seconds与各自的完成合同；正式比较应另行固定公平条件。

## 边界与记录

各研究者使用现有Host的用户/挂载/网络/PID namespace；共同P/M/初始历史及已登记资源只读，I不挂载另一实例本轮结果。CPU槽、线程/内存和角色截止显式配置。Host配置MCP许可和真实启动确认；原生工具排除Agent/Task/Team，指令禁止Bash启动另一研究CLI。停止时Main只核对本轮helper身份并委托Host回收进程树，覆盖另起session的namespace/服务后代；外部复用服务不取得停止所有权。

`inputs/manifest.json`和原生提示明确给出P、M入口、参考、历史和实际起点路径。绑定prepare-startpoint后，prepared_startpoint同时提供Host验收的候选文件、指标、分数和来源覆盖，研究者可直接沿manifest核对，无需寻找隐藏评分信息。P/M入口正文按冻结原件原样传入，各角色相同，引用材料继续只读按需查；这改变装载接线，不修改P/M内容或启动U。实际传入内容可在提供方请求原件核对。角色指令director-executor-v13属于架构版本，独立记录。

绑定资源服务时，Host在每次原生回合前刷新`control/RESOURCE_CONTEXT.json`及Markdown短索引，实际CPU/内存合同、GPU池观测与本任务余量、完整/缺失的登记资产、执行端准备方式和已有挂载均进入上下文。目录扫描覆盖、加载/训练未知项保持明确，不预选研究路线。每回合原件保存到native证据目录；RETURN的host_resource_facts引用该回合快照，与研究者自己的判断分别保留，下轮再提供更新事实。I只取得自己的任务限额与引用，GPU池占用省略其它研究者的作业/工作区身份。资源查询本身也计在原时间窗口内。

全系统只有一个模型网关。Director、Executor、报告、整合、选优、辅助调用和重试使用同一模型、请求数、累计JSON字节和绝对截止；单次输出也在宿主截断。子任务可设更小上限，D的研究子截止还被原总额内收尾预留裁剪。S/I/D的GPU作业经显式Host绑定并计入整组作业墙钟总账；I固定均分，D在整组余量内分配。研究namespace本身不暴露GPU设备，实际计算通过已登记Host执行端和既有租约完成。没有新增交付窗口或延长预算，平台发布仍由外层显式安排。

`COST.json` 是唯一总账，`requests[].owner` 是分项，不能再与总账相加。请求数与字节来自 admission；中断但未确认的请求仍占用预算。控制与解题请求的提供方返回先保存在请求私有记录中，结束后在各自账本锁内一次写入；实时视图不会遍历仍被流式线程修改的用量字典。在途用量仍属未知，不把尚未结算的记录当零费用。tokens 按提供方原值保存：input 是否含缓存不统一归一，cache 字段原样保留；output 是否包含 reasoning 未知。没有实际账单或定价来源，`cost_usd:null`，不能当零；开发 chat 的费用不属于这份运行时账本，另行记未知。控制器异常事件保留收尾前的原始堆栈，便于区分具体失败位置。CPU 版本的 GPU 执行真实为0；该事实不代表已有 GPU 总账。

主要产物：`CONFIG.json`、`VERSIONS.json`、只读 `inputs/`、实现快照 `implementation/`、`STATE.json`、`events.jsonl`、`tasks/ID/{workspace/,RETURN.json}`、`director/`、`native/OWNER/`、`model/`、`COST.json`、`RESULT.json`。RETURN 保存结论、失败原因、证据层级、评价配置/结果、负面发现、产物和原始引用。最终选择在 `selected/` 保存只读字节及锁定时间；RESULT 沿用 engine v1 的状态/候选外形，候选路径相对 run，validation 指向开发评价。它不代表 Kaggle replay、平台验收或正式分数。

`backend:simulation` 只消费明确给出的任务/决策 fixture，可测试控制流。工程测试还可在真实 namespace 中运行合成 CLI 和本机合成 HTTP 提供方；这证明隔离与计量接线，不证明研究 Agent 或 Director 有效。当前 `RESULT.real_minimal_loop_verified` 保守为 false；真实模型闭环须另核验两条研究线、反馈后的决定、预算停止、失败、重复/中断和原始证据，验收记录独立保存。正式比较与 U 都不自动启动。

## 本地检查

```bash
python -m unittest discover -s tests -p 'test_director*.py' -v
RSI_TEST_HOST_SOURCE=/absolute/host/research-host \
  python -m unittest discover -s tests -p test_director_native.py -v
RSI_TEST_HOST_SOURCE=/absolute/host/research-host RSI_TEST_CLAUDE=/absolute/pinned/claude \
  python -m unittest discover -s tests -p test_director_native.py -v
```

这些检查不调用真实研究模型、不执行GPU。合成控制流验证晚到RETURN使旧回合停止、过期决定拒绝及收尾明确选择；实际namespace验证只读输入、双线隔离和共用账本。最后一项使用固定真实CLI加本机合成提供方，实际执行cd/echo/date/管道组合、读取启动后原子替换的新反馈/预算，并尝试写只读文件确认边界。可用RSI_NATIVE_TEST_OUTPUT、RSI_CLI_LIVE_TEST_OUTPUT分别保留原件。缺独立Host或固定CLI时只跳过相应显式集成检查，不能称真实模型闭环已通过。

Director首次派发前登记自主生成的directions候选池，包含各假设的预期收益、成本和依据；未派发的方向也留存。并行任务通过line_id区分假设，同假设接力沿用该身份，不作为新增研究线。有预算和空槽时wait需idle_rationale。宿主只校验这些搜索形状和资源合同，不评价模型/方法是否值得或指定实验顺序。research_capacity累计研究期的槽位秒与空槽秒，RESULT同时保留方向池和实际研究线，GPU利用率另计；这些记录供事后验收，不启动U。

## 开发候选与完整交付

`candidate.path`继续指向开发评分输入；`candidate.delivery_path`可另外提供完整交付包。配置`delivery_validation:{metric:delivery_valid,mode:max,command:[...],expected:{...}}`后，Host在开发评价后用同一入口做独立的`scope=delivery`公开资格检查。命令除原占位符外可用`{development_candidate}`读取已冻结的开发文件，必须核对交付包内的开发预测与其一致，并按任务合同验证测试覆盖、代码/资产和真实离线回放。通过时报告`valid:true,delivery_valid:1`；不完整或回放失败保留开发分及拒收记录，不作为最终可交付候选。通用层不规定CSV行数或必须使用GPU。

`delivery_path`支持本线完整目录和已有归档。Host在唯一评分入口将目录按稳定顺序冻结为ZIP，再执行相同交付验证；重复调用核对实际内容，目录变更不能沿用旧回执。目录缺文件、路径缺失或越过工作区时，拒绝的是交付资格，合法开发文件仍进入Host评分。

D组终态线的工作区对后继Executor只读可见，含失败半成品；活跃线不共享，I组仍保持实例隔离。后继修订复制到自己的工作区，不能改写前线文件。无需增加任务字段或共享可写目录。

每次最终返回、分配耗尽、失败或明确停线后，控制器通过既有Host清理该owner的原工作区及同owner回放工作区；仅该线的资源会释放。checkpoint被续接为pending时保留作业。清理回执随返回保存，未知远端状态仍保留预留并明确报告；整轮收尾保留同一幂等清理作为兜底。

Host回执的`delivery`保存资格、完整包快照和收据；控制器以此覆盖研究者自报字段。最终选择仍用开发`candidate.path`标识，锁定输出的是其关联完整包；无合格包不能因开发分高而结束交付。S/I按原开发指标在合格池选优，D明确选择；拒绝的决定返回最新反馈，不扩预算。准备起点时同样可传`delivery_validation`及每项`delivery_path`，Host已验收的起点自动登记为可选保底，只有API历史分的参照不冒充离线保底。

交付资格不读取独立金标，也不替代`final_evaluation`；后者仍只在最终锁定后执行一次，不能把私有终评命令拿来为每个候选预筛选。

新任务可在delivery_validation配置`coverage_policy:{minimum_usable_fraction:0.95}`。只读任务评分器从真实重放和逐行证据计算各策略在development/test的eligible、attempted、parsed、usable及fallback；eligible须在模型响应可见前确定。Host按usable/eligible核对，changed=0不代表策略未执行，成品行数齐全也不能掩盖新增策略未执行。该合同与回执绑定，旧资格不能替代新覆盖核验。阈值来自具体任务合同，不写入P作为跨任务定律。

原生Executor上下文提供save_candidate命令和请求格式。研究者在全量预测脚本末尾登记已有开发文件及完整目录/归档，Host写RETURN.json与CANDIDATE_CHECKPOINT.json，不代跑模型、不代写科研结论。原生退出异常、报告截断或进入收尾时，只恢复明确登记、身份及路径有效的检查点并走原Host评分；没有登记的目录不猜选。用户停止或总截止已到时不再启动新验收。选优复用已通过的Host资格，依次尝试前三名及已合格共同起点，缺失交付可顺延；最终锁定后不能因私有终评分数或失败换另一个候选。

每份规范化返回附outcome_group、reason_code、tag_source和usable_for_u。Host资格、覆盖拒收、配额拒绝、原生退出、收尾与用户停止分别标记；不从研究者总结中的“OOM/泄漏”等词猜根因。自主修复后通过Host的最终结果不会被旧故障覆盖。usable_for_u只表示未来可检视的证据资格，SCI_REPORTED_RESULT仍是研究者报告，不能直接晋升成通用规则；U继续由独立授权控制。历史记录通过另存派生索引补标签，不覆盖旧事件、评分与账本。

## 时间预算与可选的共同美元上限

新的native任务必须绑定原绝对截止、收尾预留、单次输出和机器资源；`model_requests`、`request_bytes`与`api_usd_limit`可省略，请求与字节上限也可显式为null。三项都未设置时只按时间准入，请求与token继续记账，不用虚构的大额度代替“未设上限”。反馈中的null表示未设置上限，不能解读成零余额；I也不再需要分配不存在的请求或美元份额。研究、协调、重试、测试预测及验收全部计入同一墙钟窗口。旧运行保持其原有上限，不原地改预算。此模式的S/I/D结论限于同墙钟及同整组机器资源的表现；API消耗可能不同，不能称为同美元或同token成本的架构净收益。

有已核实价格时仍通过`api_pricing`记录美元估算；无价格的请求保留原始token记录、不编造美元数，不因价格缺失中断只按时间的任务。模型可用范围仍由已绑定的solution_api资源决定。若明确设置`budget.api_usd_limit`，必须按请求模型ID登记`input_usd_per_million`、`output_usd_per_million`、`max_input_tokens`、`max_output_tokens`、`usage_semantics:total_tokens`及有出处的`source`，控制模型的登记输出上界不得低于本轮研究输出设置。价表与上限随任务冻结，恢复不改价格或扩额。

设置美元上限时，现有ModelBudget网关同时为控制与solution_api做金额准入，先按登记输入上界和本次输出上限预留，再按完整提供方usage结算，按未缓存输入费率保守计价。并发在途请求共同占额，解法API不额外增加控制请求计数。未知/中断请求保留全额预留；同ID读取既有结果不重新扣额，真正重试使用新ID。缓存与reasoning细项不重复加总；实际usage超出登记上界时保留事实并停止后续金额准入。未设置美元上限时这些金额只作计量，不触发收尾。

模型价表可附经核实的`request_input_bound:{overhead_tokens,image_tokens,source}`。网关按本次完整JSON的文本UTF-8字节上界、协议余量和逐图token上界预留，图像编码不当作文本重复计数；服务器侧历史、文件或其他媒体继续使用模型完整上下文上界。每笔金额记录本次实际输入包络，502无usage仍保留该笔未知费用，不直接清零。实际用量若超过本次包络，同样停止后续付费准入。单个解法请求因过大而触及收尾预留，只拒绝该请求；不会让仍有研究额度的其他线提前结束。

`COST.json`及live预算视图中的`api_dollars`区分priced_usage_usd、reserved_usd、committed_usd、remaining_usd和unknown_requests；provider_bill_usd仍为unknown。逐请求金额原子记录在同一运行的`api-cost/<index>.json`，`live/API_DOLLARS.json`为只读汇总，避免批量50,000条时逐次重写完整金额数组。它们仍由同一个网关和准入锁维护，不新增计费服务。研究者不能修改这些文件。

解法API的可用模型声明和已核实的`api_pricing`必须一起绑定；仅在提供方目录或全局价表出现，不代表本次冻结任务已接通。未核实型号留在`unverified_models`，其计价准入拒绝应记录为接线缺口，不能当作模型负结果。接入另一模型须使用该模型的上下文和输出边界，不复制其他模型的图像token估计；没有已验证的图像估计时沿用完整上下文的保守预留。冻结运行不热改价表，配置切换保留旧账本、已合格候选、原绝对截止与累计费用。

声明了美元上限时，I按实例数固定均分，控制和解法调用占本人的同一份额；D可用task.budget.api_usd_limit给局部线设更小上限，未指定时共享整组余额。此模式下D有收尾请求预留时，还须明确closeout.api_usd（在总额内）；研究调用不能动用预留，触及时进入现有closeout流程。只按时间的任务仅用closeout.seconds，不允许另加单线美元预算或无总请求上限的请求预留。

`api_usd_cap`不是合同字段，派发会明确拒绝并提示使用`api_usd_limit`，避免口头额度未进入硬账本。研究收尾及控制器退出时，在关闭本地worker后调用已有Host的`close-gpu-jobs`，核实并停止本轮工作区的遗留GPU作业，再结算GPU秒数、CPU/内存与整卡租约；未知远端状态保留预留及失败回执。此清理允许原研究截止已到，但不允许发起新作业或延长原额度。

原生Executor的美元限额包含控制模型，因此不能派发`api_usd_limit:0`的“无解法API”研究线；可省略单线限额或给正额度。单线美元不足返回HTTP402及owner范围，RETURN附`budget_denial`原始原因与整组余额，避免误认全局限流。已知原生502 Bad Gateway沿既有传输中断路径续接同一会话、工作区和原截止，保留未知费用及失败原件，不重置预算。

美元余额还区分inflight_reserved_usd与unknown_reserved_usd。只因在途调用暂时占额时，解法API返回queued_not_started供原ID重查，控制请求在原期限内等待结算；没有发起提供方请求就不计费、不增加请求数，也不触发整组提前收尾。只有已结算金额及不能自行释放的未知费用触及收尾边界，才进入原closeout流程。等待期间断开的连接和到期owner不再发起模型请求。
