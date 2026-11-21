# 当前系统架构

主线是 **CC（Claude Code）执行器调用任务指定的 DeepSeek 模型，按 Markdown Skill 研究并交付候选**。Kaggle-auto 管任务预算与正式平台操作；本仓的适配器负责把这两端接起来。

这是一套自主研究 Skill 加工程工具。P/M/U 的研究判断保留在文本中，工程代码处理实际调用、冻结、恢复和回执。方法细节及论文来源见 [P/M/U 方法](method.md)。

## 两个 Skill 与工具

通用研究入口为 skills/rsi-agent/SKILL.md，P/M/U 的按需参考仍归同一个 Skill。共享依赖 0.3 提供唯一的平台入口 rsi-kaggle-ops；不再提供表格配方、技能路由或组合研究流程。主线与可选 DSH 都冻结这两个入口和必要的 task-guide.md，并由实际目录生成发现提示。

搜索、Discuss、代码/资产获取、GPU/MID 客户端、Notebook 与正式交付能力保持各自归属。平台 Skill 不替 Agent 选研究路线，也不承诺未部署的服务。历史冻结任务不更新，旧版共享库仍由旧任务的固定依赖与快照读取器使用。

## 先分清四层

| 层 | 负责什么 | 当前代码归属 |
| --- | --- | --- |
| 任务与平台 | 比赛输入、允许的工具/资源、原预算、Notebook 调试、正式提交与查分 | 外部 kaggle-auto |
| 执行适配 | 接收任务，冻结 Skill/M，启动执行器，续接原会话，保存候选与过程 | 本仓 bridge.py、artifacts.py |
| 自主研究 | 阅读 P/M 与按需平台技能，调研、写代码、实验、评价并修改当前解法 T | 原生 CC＋DeepSeek，方法在 skills/rsi-agent/ |
| 工具能力 | 文件与命令执行，公开资料、Discuss、源码和资产；外部计算请求 | CC 原生工具、本仓 MCP 客户端与研究服务、已登记资源服务 |

**DeepSeek 是控制研究 Agent 的模型，CC 是给它文件、命令和会话能力的执行器。** 工作区训练的分类器、检测模型等属于当前解法 T，与这个研究模型是两件事。

## 当前主线怎样调用

```mermaid
flowchart TD
    K["kaggle-auto<br/>任务、模型配置、原预算"] --> A["本仓 CC 适配器<br/>启动、冻结、恢复、候选"]
    A --> C["CC＋DeepSeek<br/>自主调研、实验、评价和改进 T"]
    P["冻结 P＋本次 M<br/>Markdown Skill"] --> C
    S["rsi-kaggle-ops<br/>平台操作、按需读取"] --> C
    C --> T["本仓 MCP / 命令客户端"]
    T --> R["本仓研究服务<br/>搜索、Discuss、代码、资产"]
    T -. "已登记时" .-> G["外部 GPU / MID 服务"]
    C --> N["kaggle-auto 工具<br/>Notebook 调试与输出"]
    C -->|"有效候选＋本地验证"| A
    A -->|"交付候选"| K
    K --> Q["Kaggle 正式提交与评分回执"]
```

S/E/O 分别是解题、评价和改进职责：研究者解题、检查结果，再决定怎样改 T。当前主线由一个研究 Agent 承担这些职责。rsi-system-workflow 是另一套独立引擎，只有操作者选择它时才运行，不属于这条调用链。

解法模型、外部训练数据、训练方式和新构造由研究Agent自主选择；部署方明确授权资源池、任务上限和可用请求渠道。历史实验额度不是新任务默认值，扩大资源也不能靠修改研究提示绕过宿主。

公开研究服务提供事实和资产，不替研究者生成解法。公开方案是否复现、组合或自行构建，由 P 和当前证据决定；服务不存在或读取失败不能当成方法不可执行的证据。

## 一轮任务的实际过程

1. **任务进入。** kaggle-auto 提供任务合同、模型路由、Key 变量、原截止和允许的工具。适配器生成本次冻结输入与原生会话；M 未指定时使用空视图。
2. **Agent 研究。** CC 使用本次模型和原生工具，读取通用研究 Skill，按需读取 M 与 Kaggle 操作 Skill，调研并修订 T。工具连接、计算、模型训练和失败都占用本次预算。
3. **形成候选。** Agent 写 solver-result.json，提供真实文件或经过工具调试的 Notebook 操作 ID。适配器固定文件字节并交付，保留原生事件、实验修订与候选。
4. **平台验收。** kaggle-auto 按已授权额度执行正式提交，保存 submission ID 并查分。本地验证、引擎完成、平台接收和正式得分分别记录。

恢复直接接续原会话、已完成产物和原截止。安装新代码、读到新 M 或工具失败都不会自动获得新预算。适配器维护会话和进程，不单独提供整机文件/网络沙箱；实际资源隔离由部署提供。

CC的停止规则属于执行合同。普通任务默认自主完成；固定时长比较使用 fixed-deadline 描述并明确交付预留。研究截止等于原总截止减去该预留，保存候选后正常回合会续接原session，到研究截止才交出最后有效候选。认证、配额或提供方硬故障单列为中断，候选仍保留；.engine/research-window.json记录规则、截止和实际调用次数。客户端与本仓研究服务遵守同一研究截止，外部GPU服务须由部署方绑定。该规则只控制时间和交付，不替P选择研究路线；不会把旧实验改写成完整固定时长结果。使用方式见[CC接入](../integrations/kaggle-auto/README.md#会话原截止和交付)。

## P/M/U 怎样接在这套工程上

| 对象 | 当前实际位置 | 在研究任务中怎样工作 |
| --- | --- | --- |
| P | skills/rsi-agent/SKILL.md 及研究参考 | 启动时冻结，指导自主选路 |
| M | 随包空索引或 task.research_memory 指定的研究视图 | 启动时复制并冻结；本轮经历 H 仍可追加 |
| U | references/learning.md | 单独获准的学习任务读取，不在研究适配器中自动执行 |
| T / H | 当前工作区代码、RUN_STATUS、EXPERIMENTS、原生事件与真实结果 | T 可随合法反馈变化，H 保留失败和费用 |
| R | 一次实际更新与验证的记录 | 由获准学习/比较任务产生，继续留在工作区 |

```mermaid
flowchart LR
    PM["冻结 P＋M"] --> H["研究 T → 经历 H／真实结果"]
    H -. "另行授权学习，读取父 P/U" .-> U["按 U 提出候选 P/M"]
    U -. "实际比较后决定采用" .-> NEXT["下一任务显式绑定新版本"]
```

正式分由平台层记录，只在本次合同允许的时点向相应研究或学习任务释放；其他组成绩与封存结果不自动进入研究上下文。

第二张图是基本研究与经验更新循环。U 自修改还要使用真实更新经历 R，并比较新旧 U 产生的后继；完整要求见[方法说明](method.md)。**本仓提供方法文本和 M 装载，尚未实现自动调度完整学习闭环的控制器。** 可以在获准的原生 Agent 会话中按 U 复盘，再把批准的研究 M 视图装入新任务；写出候选不等于已经验证有效。

## 执行方式的定位

可选 `rsi-agent-director` 在同一主仓提供任务内 S/I/D 实例控制：D 的 Director 根据返回在本轮配置容量内动态派发自主 Executor；S/I 复用相同的实例和隔离入口。它复用独立 Host 的 namespace，冻结 P/M 与角色指令，用全系统网关限制模型请求，并保存派发、返回、选择和未知成本。它不替代现有单 Agent 入口，不自动触发学习、平台提交或正式比较。Host可准备已验分起点、异步评价实际候选并保存回执；阶段候选可在原会话、原预算内续接，指标不依赖研究者自报字段。S/I/D共用显式Host GPU作业墙钟总账；I固定均分，D在整组额度内分配，各卡携带执行主机和部署路径。模拟控制流和真实 namespace 的合成 CLI 检查不能证明真实研究闭环。具体格式、入口和限制见 [Director 与独立研究实例](director.md)。

Director 以反馈 revision 判断决定是否仍然适用。新研究结果、执行位释放或阶段变化会使旧决定过期，决定生效前再次核对 revision 与预算。Executor 遇到连接故障并自动续接原会话时，失败回执和成本仍完整记录。只读 live 目录提供持续刷新的状态、时间和剩余额度。D 在原总额内为收尾保留时间和请求，并在收尾阶段从已有结果中选优。收尾优先采用 Director 已保存的选择，也可根据 Host 评分与交付门禁选择已验收的候选或 T0。用户停止或最终锁定后保留原选择。

| 方式 | 实际入口 | 当前定位 |
| --- | --- | --- |
| CC＋DeepSeek | rsi-agent / rsi-agent-claude → bridge.py | 默认主线；对接 kaggle-auto 文件协议 |
| DSH＋DeepSeek | rsi-agent-dsh → dsh_bridge.py | 可选原生 headless；单独生成描述，保持自己的会话语义 |
| Pi＋任务模型 | rsi-agent-pi → pi_bridge.py | 可选原生 CLI；同一工具绑定转换为 Pi MCP，保持原会话及总截止 |
| Codex＋Astra | integrations/codex/native_codex.py | 独立单回合对照助手；需要已准备工作区与登录态，不是可直接替换的 kaggle-auto 引擎描述 |
| Codex＋任务指定模型 | rsi-agent-director → Host native-turn | 可选S/I/D使用同一Responses网关和MCP；显式绑定native.executor=codex，不改变默认CC入口，需对具体模型/服务另作真实联调 |

选定的执行器属于任务条件。恢复已有任务不切换执行器；可选功能不会自动参与 CC 主线。详见 [CC 接入](../integrations/kaggle-auto/README.md)、[可选 DSH](../integrations/kaggle-auto/dsh.md)、[Codex 对照](../integrations/codex/README.md)。

## 每一部分代码在哪

安装包名 rsi_agent 通过 pyproject.toml 映射到 integrations/kaggle-auto/；下面的路径是同一份实现，不是两套代码。

| 位置 | 单一职责 |
| --- | --- |
| skills/rsi-agent/ | 主 Skill、研究/公开调研/记忆/学习/评价/执行参考，纯 Markdown |
| memory/INDEX.md | m000 空经验模板；实际学习所得 M 留在任务目录 |
| rsi-skills/ | 以 submodule 锁定的单一 Kaggle 操作 Skill 与读取器 |
| [bridge.py](../integrations/kaggle-auto/bridge.py) | CC 主线引擎协议、任务冻结、会话恢复与候选 |
| [dsh_bridge.py](../integrations/kaggle-auto/dsh_bridge.py) | 可选 DSH 的原生调用和事件语义，复用共享冻结/候选能力 |
| [pi_bridge.py](../integrations/kaggle-auto/pi_bridge.py) | 可选 Pi 的原生调用、MCP 启用及会话恢复，复用共享冻结/候选能力 |
| [artifacts.py](../integrations/kaggle-auto/artifacts.py) | 原生事件、实验索引、提交清单与摘要视图 |
| [tools.py](../integrations/kaggle-auto/tools.py) | MCP/命令客户端、稳定请求 ID 与历史回执读取 |
| [host_tools/service.py](../integrations/kaggle-auto/host_tools/service.py) | 处理本工作区的公开读取/下载请求，遵守原截止 |
| host_tools/discussions.py | 官方 SDK 的规则、Discuss 列表/正文/评论；唯一实现入口 |
| host_tools/web.py | 需要浏览器会话的公榜与代码列表 |
| host_tools/code.py、sources.py | 代码全文/版本/依赖及按需来源快照；读取不冒充复现 |
| host_tools/search.py、assets.py | Search/Fetch API 与版本化资产下载/缓存 |
| integrations/codex/ | 可选登录态对照助手及其隔离执行支持 |

## 部署边界与安装模式

| 能力 | 本仓提供 | 部署方还需提供 |
| --- | --- | --- |
| CC / 可选 DSH 执行 | 原生启动、冻结、事件与恢复适配 | 对应客户端、模型路由、训练环境与资源 |
| 公开资料与资产 | 客户端和实际研究服务源码 | Kaggle/Search/HF 的获准账号、网络及所需浏览器 |
| 远程 GPU | 请求、查询与控制客户端 | 已登记 GPU worker / 资源服务 |
| 中途正式反馈 | MID 暂存和本组反馈读取客户端 | 明确名额及实际交付服务 |
| Kaggle 正式提交 | 候选合同与 kaggle-auto 接入 | kaggle-auto 控制器、凭据、比赛许可与额度 |
| M/U 学习 | 纯文本方法、显式 M 装载 | 获准经历、学习任务及后继验证预算 |

源码部署优先读取仓库的 skills-config.json 与锁定子模块。安装 wheel 后，默认读取实际安装的 rsi-skills 包；显式 --skills-config 具有优先权，文件缺失会报错。生成描述会固定技能和实现身份；恢复使用原冻结副本。配置生成本身不调用研究模型。

工具部署和调用见[工具目录](tools/README.md)；正式提交与状态恢复见[Kaggle 交付](tools/kaggle.md)。

## 验证范围

单元测试检查协议、原截止、恢复、工具边界与真实可达的错误。安装包测试在独立临时环境中安装两份本地 wheel，再以模拟原生执行器完整验证配置生成、Skill 冻结和候选交付。它们不调用研发模型或写 Kaggle，不证明比赛收益。

运行记录、候选、模型、实际 M、成绩及原始分析留在任务工作区；Git 只保存实现、方法、说明、测试与空模板。修改本仓源码不替换运行中的冻结实验。
