# Director 与独立研究实例

`rsi-agent-director` 是任务内的 S/I/D 入口：S 运行一个完整研究 Agent，I 运行最多两个不交换本轮发现的实例，D 由 Director 按真实返回决定下一步。现有 `rsi-agent` 单 Agent / kaggle-auto 入口保持可用。P/M 不在运行中更新，U 关闭。此入口不自动发布或提交平台，也不自动开展架构比较。

研究判断在 `director_role.md`、`executor_role.md` 和冻结 P/M 中。Python 只管理任务身份、工作区、截止、请求预算、返回和最终候选；不内置研究路线、Selector 或 Reviewer。Director 使用 Read 和受限 Bash 导航（ls/find/rg/cat/head/tail），不授权主线实验命令；Executor 使用 Read/Edit/Bash。固定 CC 2.1.299 的真实工具集合不含此前声明的 Glob/Grep/Write/WebFetch，不能把启动 argv 中的名字当成实际能力。当前接口未附加公网检索或 MCP 服务；需要资料、资源或平台工具的任务须先显式接线。

## 启动

从 [配置模板](../examples/director-native.json) 建立本任务配置。模板的预算和授权为空，不能直接启动；绝不借用旧实验额度。所有文件路径用绝对路径，模型 endpoint 不含凭据。`native.host_source` 必须是包含共同自检和原生隔离实现的 Host checkout；具体部署由操作者绑定，不隐式寻找旧实验树。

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

真实 key 只从 `KAGGLE_AUTO_API_KEY` 进入宿主网关，不写配置或传入研究 namespace。命令日志、实际 argv、原生版本、返回模型 ID 和原始提供方使用量保存在本轮目录。恢复继续原截止、账本、冻结输入和已有返回；原生进程仍活着时拒绝重启，先对原 run 停止。中断无返回会保存失败，需要真正的新任务 ID 才能改派。

S/I 使用 `independent_tasks`，每项有 `id, question, hypothesis, startpoint, metrics, rules, budget, return_conditions, boundaries`。S 一项；I 与 `max_executors` 一致，最多两项。每项 `budget.seconds` 在全局截止内截断。I 的 `model_requests`、`request_bytes` 各固定为全局总数整除实例数，不能转移未用额度；`selection:{metric,mode:min|max}` 只按开发指标选优，同分按任务 ID。S 允许在单 Agent 内多路线、分支和训练并行。

D 从共同起点开始；Director 写 `DECISION.json`，action 为 `dispatch/stop/wait/finish`。开线、继续、改派和整合都使用显式任务；整合必须指定返回候选所在目录作为起点和重新验证要求，不能共享可写工作区。每项任务的起点是共同输入或此前已返回候选的目录。最终 `finish` 明确选择一个成功返回的文件，没有有效候选就是失败。

## 边界与记录

各研究者使用现有 Host 的 Linux 用户、挂载、网络和 PID namespace；共同 P/M/初始历史只读，I 不挂载另一实例的本轮结果。CPU 亲和性按槽分配，线程/内存上限来自显式配置。原生工具列表排除 Agent/Task/Team；提示同时禁止从 Bash 启动另一研究 CLI。此限制面向项目合作研究者，不声称阻止恶意绕过原生命令工具。

`inputs/manifest.json` 和每次原生提示明确给出 P、M、历史和实际起点的可见路径；任务的原始起点引用与 namespace 内副本分开。Director 每次决策可见总限额、已用量和剩余请求/字节/时间，不把累计已用量字段误称剩余预算。

全系统只有一个模型网关。Director、Executor、报告、整合、选优、辅助模型调用和重试使用同一模型、请求数、累计请求 JSON 字节与绝对截止；每次请求的输出上限也在宿主截断。子任务可设更小请求/字节上限。总 GPU 用量的跨实例接入**尚未实现**，当前明确拒绝 `gpu_seconds != 0`，namespace 不暴露 GPU，也不接入旧 GPU 服务。研究截止就是全局截止，不另发交付窗口或延长预算；需要平台发布预留的任务应在外层合同中显式安排。

`COST.json` 是唯一总账，`requests[].owner` 是分项，不能再与总账相加。请求数与字节来自 admission；中断但未确认的请求仍占用预算。tokens 按提供方原值保存：input 是否含缓存不统一归一，cache 字段原样保留；output 是否包含 reasoning 未知。没有实际账单或定价来源，`cost_usd:null`，不能当零；开发 chat 的费用不属于这份运行时账本，另行记未知。CPU 版本的 GPU 执行真实为0；该事实不代表已有 GPU 总账。

主要产物：`CONFIG.json`、`VERSIONS.json`、只读 `inputs/`、实现快照 `implementation/`、`STATE.json`、`events.jsonl`、`tasks/ID/{workspace/,RETURN.json}`、`director/`、`native/OWNER/`、`model/`、`COST.json`、`RESULT.json`。RETURN 保存结论、失败原因、证据层级、评价配置/结果、负面发现、产物和原始引用。最终选择在 `selected/` 保存只读字节及锁定时间；RESULT 沿用 engine v1 的状态/候选外形，候选路径相对 run，validation 指向开发评价。它不代表 Kaggle replay、平台验收或正式分数。

`backend:simulation` 只消费明确给出的任务/决策 fixture，可测试控制流。工程测试还可在真实 namespace 中运行合成 CLI 和本机合成 HTTP 提供方；这证明隔离与计量接线，不证明研究 Agent 或 Director 有效。当前 `RESULT.real_minimal_loop_verified` 保守为 false；真实模型闭环须另核验两条研究线、反馈后的决定、预算停止、失败、重复/中断和原始证据，验收记录独立保存。正式比较与 U 都不自动启动。

## 本地检查

```bash
python -m unittest discover -s tests -p 'test_director*.py' -v
RSI_TEST_HOST_SOURCE=/absolute/host/research-host \
  python -m unittest discover -s tests -p test_director_native.py -v
```

前者使用模拟控制流和本机合成 HTTP，后者以合成 CLI 验证真实 namespace、只读输入、双线隔离、结构化返回及穿过 Host 代理的共用账本。两者都不调用真实研究模型、不执行 GPU。可用 `RSI_NATIVE_TEST_OUTPUT` 指向一个不存在的新目录保留第二项完整原件。缺独立 Host 时只跳过该显式集成测试。
