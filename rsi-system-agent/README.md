# RSI Agent

## 四仓库架构与兼容性

```mermaid
flowchart TD
    K[kaggle-auto：比赛、外层预算、提交与查分] --> A[rsi-agent：任务内自主研究]
    K --> W[rsi-workflow：流程、评分与阶段内选择]
    K --> G[goal：独立基线]
    A --> S[rsi-skills：完整技能目录、按需加载]
    W --> S
```

箭头表示调用 / 依赖方向。框架仓库分别为 [rsi-system-agent](https://github.com/para-rsi/rsi-system-agent)、[rsi-system-workflow](https://github.com/para-rsi/rsi-system-workflow)；对外引擎名为 `rsi-agent` / `rsi-workflow`。共享方法由 [rsi-skills](https://github.com/para-rsi/rsi-skills) 维护，平台入口由 [kaggle-auto](https://github.com/para-rsi/kaggle-auto) 维护。

| 接口边界 | 规范的维护者 | 兼容性验证 |
| --- | --- | --- |
| 技能库 → 两个框架 | rsi-skills 的公开 API、配置、完整目录与冻结快照 | 整库临时安装、发现与按需读取、哈希防篡改、恢复测试 |
| 框架 → 平台入口 | kaggle-auto 的引擎协议 v1：descriptor、TASK、result / candidate | 同一运行时校验器 + check_engine 真实适配器离线执行 |
| 各层运行产物 | 各自产出；kaggle-auto 维护公共产物合同 v1 检查 | manifest、trace、实验索引、提交文件路径 / 哈希 / 身份关联 |
| Workflow 内部 | rsi-workflow 的 Pydantic 模型与导出 JSON Schema | Task / Plan / Execution / Evaluation 校验及 schema 同步检查 |

两个框架**各自**以 `rsi-skills/` submodule 锁定完整库提交，`skills-config.json` 只声明 `library_path: ./rsi-skills` 和 `selection: auto`；uv.lock 锁 Python 依赖。使用独立 Python 环境，允许锁定不同技能版本；对比实验应统一技能提交。先看完整名称 / 描述，再按任务或流程阶段加载正文，不固定技能白名单。框架拥有原生检查点，kaggle-auto 拥有外层原预算和正式 submission_id；`goal` 不依赖 RSI。

原输出目录保持不变，以 manifest 映射身份、版本和证据路径。commit_id 是批次身份，代码 SHA 另记。产物包括 trace、实验索引、提交清单和摘要；未知值、未上报实验、历史缺口须明确标记。恢复沿用原身份、原版本、原截止，升级不替换正在运行的冻结快照。

四库的每次 push / PR 都触发跨仓库 CI，测试当前提交的准确 SHA，结果直接显示在原仓库的 PR。校验实现集中在 kaggle-auto，各库只维护触发入口；上游入口以完整 SHA 锁定校验实现。`pinned` 将当前改动放进固定消费者组合，`candidate` 将当前改动放进候选组合（默认其他库 main）。技能库改动会同时注入两个框架；其余 pinned 检查保留框架各自的技能 gitlink。记录全部实际 SHA，临时覆盖不改正式依赖。稳定汇总检查名为 `RSI compatibility`，任一组合失败即失败；强制阻止合并还需在仓库分支保护中将它设为 required。结构或离线测试通过不代表真实模型、平台网络或比赛效果已经验证。

详细合同及验证命令统一见 [kaggle-auto 兼容性说明](https://github.com/para-rsi/kaggle-auto/blob/main/docs/compatibility.md)。各仓库只维护自己拥有的接口，不复制一套公共协议实现到技能正文。


用 Markdown 组织自主研究、跨任务经验学习和更新器自修改，让成熟 Agent 复用已有工具完成真实实验，并用任务结果判断方法是否值得保留。

本项目将 ExpeL、ACE、A-MEM、SkillOpt-Lite、VERSE、Skill-V、GSO 和 STOP 的部分思想组合成一个文本 Skill。主要工作是明确这些机制怎样衔接、读写哪些材料、如何比较新旧版本，以及怎样在长任务中继续执行。各部件的来源与改写范围见下文，不将组合本身作为原创算法或已验证的能力提升。

仓库：[para-rsi/rsi-system-agent](https://github.com/para-rsi/rsi-system-agent)，由 para-rsi 组织维护。

| 当前对象 | 状态 |
| --- | --- |
| Skill 包 | `0.3.0`，一个入口、五份参考，全部为 Markdown |
| 研究方法 / 更新方法 | `p002 / u002`，人工设计修订 |
| 经验库 | `m000`，活动条目数为 0 |
| 已有验证 | 文本结构、版本、链接及合成情境审阅 |
| 效果证据 | 本版真实研究收益、经验迁移和更新器自修改效果尚待实验验证 |

## 它怎样组织研究

一个研究任务中，Agent 需要理解数据、设计实验、执行代码、判断结果、分配预算并交付可评价的方案。任务结束后，还需要区分：哪些只是这道题的具体解法，哪些经验值得带到下一题，哪些失败暴露了研究方法本身的问题。

本 Skill 将这些内容放在三个可维护对象中：**P 管研究方法，M 存跨任务经验，U 管怎样更新 P/M，以及怎样改进更新方法本身。** 执行与评分由已有底座 K 提供。

| 记号 | 含义 | 保存在哪里 |
| --- | --- | --- |
| **P — 研究方法** | 如何提出假设、设计实验、解释证据、使用经验和安排资源 | [research.md](skills/rsi-agent/references/research.md) |
| **M — 经验库** | 带条件和来源的案例、研究经验及索引 | [memory/](memory/INDEX.md) 或任务明确绑定的经验目录 |
| **U — 更新方法** | 如何从真实经历诊断问题、提出和验证 P/M 修改，并提出自身后继 | [learning.md](skills/rsi-agent/references/learning.md) |
| **K — 执行与评价底座** | 文件与命令工具、后台作业、预算、恢复、独立评分和版本验收 | 使用者已有的 Agent 与任务项目 |
| **T — 当前任务策略** | 根据当前问题、P 和所选 M 形成的假设、实验路线和具体解法 | 当前任务记录 |
| **H — 任务经历** | 实际动作、使用过的经验、T 的调整、产物、结果和成本 | 当前任务日志与产物索引 |
| **R — 更新经历** | 一次更新的起点、提出者、证据、修改、预测、比较结果、成本和决定 | 当前更新工作区 |

例如，某任务的列名、模型参数和输出路径属于 T；满足特定条件时应怎样验证数据划分，可以成为 M 的候选经验；怎样选择有区分力的实验属于 P；怎样判断一个经验候选是否过度泛化属于 U。

P/M/U 在一次固定版本评价中冻结，T 可以根据当前任务允许的反馈正常调整。新经验和方法修改先进入候选位置，接受后供后续任务使用。

## 每个部件借鉴了什么

下面区分**论文提供的机制**和**本仓库对机制的转写**。这里的“借鉴”表示采用设计思想；原论文的代码、训练过程、搜索算法和实验结果分别有自己的范围。

| 本仓库的部件 | 论文来源 | 借鉴的机制与本仓库的改写 | 对应文件 |
| --- | --- | --- | --- |
| 从 H 提炼案例和研究经验，供新任务使用 | [ExpeL][expel] | 借鉴从成败经历提炼文字知识，并在新任务中使用规则与案例。这里用 Markdown 条目和现有文件工具组织经验，未复制其向量检索与完整任务管线。 | [memory.md](skills/rsi-agent/references/memory.md)、[learning.md](skills/rsi-agent/references/learning.md) |
| 对 M 做增量维护 | [ACE][ace] | 借鉴将上下文维护为逐步积累、修订的经验手册。这里由 U 提出有来源的条目修改，不要求独立部署原文的生成、反思、策展角色或程序合并器。 | [memory.md](skills/rsi-agent/references/memory.md) |
| 经验的索引、关键词、标签和关联 | [A-MEM][amem] | 借鉴结构化记忆笔记及有意义的关联。这里采用短索引、独立 Markdown 和相对链接；没有实现其嵌入检索、动态连边及完整记忆演化系统。 | [memory/INDEX.md](memory/INDEX.md)、[memory.md](skills/rsi-agent/references/memory.md) |
| U 按问题直接读取轨迹并提出局部修改 | [SkillOpt-Lite][skillopt]，§3.2 | 借鉴用成熟 Agent 和原生文件工具探索磁盘上的轨迹、定位共同问题、提出小范围修改并运行验证。这里保留单案例与跨案例证据的区别，不强制凑出跨任务共识。 | [learning.md](skills/rsi-agent/references/learning.md) |
| U 检验诊断、试用修改并记录回归 | [VERSE][verse]，§3.1 | 借鉴修改前的执行验证、失败重放、关键步骤干预，以及修复和回归记录。这里仅在已有工具支持且预算合适时执行，不自带原文的重放、轨迹缩减或干预工具。 | [learning.md](skills/rsi-agent/references/learning.md)、[evaluation.md](skills/rsi-agent/references/evaluation.md) |
| 检索之后判断适用条件，并修订旧经验边界 | [Skill-V][skillv]，§3.2–3.4 | 借鉴适用条件过滤，以及用结果反例修订已有知识的操作边界。这里将其转成文本判断与经验维护规则，没有实现原文的可执行 rubric、确定性修订验证或策略训练。 | [memory.md](skills/rsi-agent/references/memory.md) |
| 由通用指南 P 为当前任务生成 T | [GSO][gso]，§4 | 借鉴保留“怎样写任务技能”的指南、再为每个任务生成具体技能的思路。这里将具体产物表达为可调整的任务策略 T，并结合所选 M；未照搬原文六段 metaskill、单次重试及接受公式。 | [research.md](skills/rsi-agent/references/research.md) |
| U 修改自身，再用它产生的后继评价更新能力 | [STOP][stop]、[VERSE][verse] | STOP 提供“改进器也作为改进对象、以下游改进效果评价”的思路；VERSE 提供执行验证与优化器自演化的结合。这里将可改对象收为 U 文本，并明确新旧 U 从共同 P/M 起点生成后继的比较。 | [learning.md](skills/rsi-agent/references/learning.md)、[evaluation.md](skills/rsi-agent/references/evaluation.md) |
| 可选的反思式提示搜索 | [GEPA][gepa] | 作为利用执行反馈提出、测试和选择提示修改的参考与可选后端。这个仓库不捆绑 GEPA 引擎；一次反思提案也不等于完成了 GEPA 搜索。 | [learning.md](skills/rsi-agent/references/learning.md)、[execution.md](skills/rsi-agent/references/execution.md) |

### 哪些属于本项目的组合与约定

**P/M/U/K/T/H/R 的命名和衔接、S/E/O 的研究职责划分、按目的加载参考文件、候选与活动版本的分离，以及长任务恢复记录**，是本项目的组织方式。它们结合已有研究和实际任务需求，不主张这些概念或工程做法由本项目首创。

经验的**合并、替代和撤回**也在这里作为维护操作规定，不能全部归给 Skill-V。Skill-V 原文附录 A 明确将显式技能删除列为额外机制；这里的撤回是从新版本活动索引移出、保留历史记录，同样不等于复现了一个自动删除算法。[原文限制][skillv]

**共同检查点、允许读取的材料、开发与独立确认分离、完整成本和失败计入**，在这里组成统一比较约定。GSO 对开发收益能否迁移的研究、STOP 对下游更新效果的评价和 VERSE 的验证机制为它提供了参考；本仓库没有将这套约定归为某一篇论文的完整协议。

因此，当前交付可以理解为：**将这些研究中的部分机制，转写为一个由成熟 Agent 执行的研究、经验维护与更新验证工作流。组合是否带来额外收益，仍需要真实对照实验。**

## 完整循环

```mermaid
flowchart TD
    A[当前 P / M / U] --> B[P 结合当前问题与 M 形成 T]
    B --> C[调用已有工具研究任务，得到 H]
    C --> D[U 读取获准经历，提出 P / M 候选]
    D --> E[冻结候选，与更新前配对做真实比较]
    E --> F[采用或保留 P / M，记录 R]
    F --> G{R 是否支持改进 U}
    G -->|继续使用当前 U| A
    G -->|提出 U 后继| H[新旧 U 从共同 P / M 起点各自更新]
    H --> I[比较两个后继与不更新的检查点]
    I --> J[分别决定 P / M 配对和 U]
    J --> A
```

循环推进到哪一层由本次任务和预算决定。只开展研究时交付 H；只整理经验时交付候选；允许真实更新时，才执行相应比较并记录 R。

### P：怎样做当前研究

P 内部用三种职责组织判断，可以由同一个 Agent 完成：

| 职责 | 关注的问题 | 典型行动 |
| --- | --- | --- |
| S — Solver | 当前假设是什么，怎样取得能区分解释的证据？ | 检查数据、实现方案、训练、诊断和交付 |
| E — Evaluator | 执行和产物是否有效，结果可否比较，结论支持到哪里？ | 核对预测、指标、数据与预算差异，保留替代解释 |
| O — Optimizer | 剩余预算下，哪个行动最值得做？ | 继续、复验、换方向、组合候选或停止交付 |

这些职责按当前问题切换，不要求固定 S→E→O 顺序。P 也不规定固定论文数、实验次数或连续失败次数；实验选择应对应当前不确定性和实际成本。

### M：怎样积累和使用经验

经验分为案例、研究经验和更新经验。P 读取任务允许的案例与研究经验；U 的更新经验保存在 R 或单独视图中。

每条经验应能找到结论与行动、成立条件、已知反例、来源证据、版本、采用状态及验证范围。具体字段见 [memory.md](skills/rsi-agent/references/memory.md)；活动条目通过 [INDEX.md](memory/INDEX.md) 导航。

使用时，先按当前问题查索引和候选条目，再核对完整条件。条件成立才采用；部分成立时限制用途；不成立时放弃；关键条件未知且便宜诊断会影响行动时，先补证据。找到相似经验、实际改变行为和最终获得收益，分别记录。

例如，“陌生训练配置先测资源成本”可以作为人工先验候选：适用于模型、输入或硬件发生实质变化且完整成本未知的情况；若已有同条件测量，可以直接复用。这个例子只说明条目怎样表达，当前 `m000` 没有因此增加任何已学习经验。

### U：怎样更新研究方法和自身

U 先从真实经历找具体问题，再选择修改对象：通用研究原则进入 P，条件知识进入 M，当前任务参数留在 T。紧密相关的 P/M 变化可以联合提出，但结果只支持实际验证过的配对。

修改前写明预计改变什么行为、什么结果会削弱诊断，以及可能影响哪些已有能力；根据已有工具和预算选择试验。候选冻结后，在相同任务与资源条件下和更新前比较，接受、拒绝及失败都写入 R。

U 自修改的评价还多一层：新旧 U 必须从**同一当前检查点 `(P*, M*)`**、相同获准经历、可改范围和总预算出发，各自产生并选择后继，再完整执行共同目标任务，同时保留不更新的检查点对照。

如果新 U 比旧 U 好，但两个后继都低于检查点，只能说明相对优势；有用的原 P/M 仍可保留。U 的采用和 P/M 配对的采用分别决定。仅写出新版 U，不构成更新能力提升或持续递归改进的证据。

## 框架与共享技能的边界

本仓库发布为 `rsi-agent`，主技能入口为 `skills/rsi-agent/SKILL.md`，保留 P/U、经验视图与原生执行/恢复。通用任务方法通过正式依赖 `rsi-skills>=0.2.1,<0.3` 提供，Skill 正文和脚本不在两个仓库各维护一份。

- 主 Agent 决定当前问题、方法选择和下一步；`rsi-agent` 继续保留在本仓库。
- rsi-skills 提供验证设计、建模、错误分析、实验比较、产物检查和 Kaggle 方法。按需读取，不创建第二个主研究循环。
- 每次运行分别冻结本框架方法、绑定的经验视图和整库共享技能；恢复沿用原副本。共享库的读取器记录实际加载事件，复制文件不等于已使用。
- kaggle-auto 分别启动 rsi-agent、rsi-workflow 或独立 Claude Code goal 基线，拥有平台提交和外层截止。

本仓库的 `rsi-skills/` Git submodule 引用完整共享库，由 gitlink 锁定提交；uv source 绑定子模块，uv.lock 固定 Python 依赖解析。根目录 `skills-config.json` 保存 `library_path: ./rsi-skills` 和 `selection: auto`，不重复手写版本。安装和生成配置不调用模型、启动研究或写全局技能目录。

```bash
git submodule update --init --recursive
uv sync --locked
uv run rsi-agent --write-engine-config /tmp/rsi-agent-engine.json
uv run python -m unittest discover -s tests -v
```

部署可使用构建好的 rsi-skills 和 rsi-agent wheel；此时用 `--skills-config /绝对路径/skills-config.json` 指向部署目录的完整库配置。主规则随 rsi-agent 包发布；经验初始视图仍为本仓库 m000，真实任务经历留在任务工作区。

## 快速开始

### 1. 获取文件

```bash
git clone --recurse-submodules https://github.com/para-rsi/rsi-system-agent.git rsi-agent
cd rsi-agent
```

Skill 入口是 [skills/rsi-agent/SKILL.md](skills/rsi-agent/SKILL.md)。可将这个目录交给支持读取 Skill 文件的 Agent，或在任务中明确要求 Agent 读取入口，并按当前目的加载参考文件。经验库另行绑定根目录和版本。

本仓库的文本无需 Python 依赖；实际实验所需的模型访问、环境、数据、计算资源和评分工具由任务项目提供。

### 2. 说明本次任务与允许推进的层次

开始前提供目标与交付、允许使用的数据和反馈、实际工具、P/M/U 版本、可修改对象、绝对截止时间及剩余预算。已有项目记录包含的信息可直接复用。

下面是自然语言调用示例。方括号内容需替换为实际任务信息；这些文字不是本仓库的命令行参数。

**只开展研究：**

```text
读取 [仓库路径]/skills/rsi-agent/SKILL.md，按研究与恢复部分继续工作。
目标：[任务、指标、交付接口]。
数据与反馈：[允许的训练、开发材料及独立评价边界]。
工具与预算：[实际环境、执行/评分入口、资源上限和绝对截止时间]。
使用 P=p002、U=u002，M 绑定 [经验目录及冻结版本]；空库可用 m000。
本次只研究任务，P/M/U 保持冻结；保存 T、H、最好有效方案和成本。
```

**从已有经历提出方法或经验更新：**

```text
按 Skill 的更新、经验与评价部分，读取 [获准 H 清单与结果索引]。
从 [当前 P/M 配对] 出发，分析 [具体问题]，可改范围为 [P、M 或两者]。
先核对可比较案例和反例，将修改放在独立候选位置。
本次 [只交付提案 / 在指定任务和预算内真实比较]。
记录来源、预期行为、限制、费用和采用决定；未执行部分保留待验证。
```

**评价更新器自修改：**

```text
读取 [已验证的 P/M 更新经历 R]，提出 U 的后继候选。
新旧 U 从同一 [P*, M*]、同一获准 H/R、可改范围与总预算出发，
各自产生并选定后继。冻结后，在 [共同目标任务] 完整运行两组后继
及不更新检查点，分别评价 U 的相对效果和 P/M 更新的实际收益。
按 [预定接受规则] 保存决定，所有搜索、诊断、失败和评价计入成本。
```

### 3. 核对实际加载与恢复能力

入口按当前目的路由到参考文件：研究主要读取 research/execution，使用 M 时再读 memory；更新主要读取 learning/memory/evaluation。任务研究上下文不加载 U 的选版对话、更新经历 R 或其他比较分支的产物。

只接收 `solver_prompt` 的旧接口不能自动读取完整包和 M。接入时需要核对执行者能否访问冻结索引、获准条目和文件工具，并记录实际版本；只导出 P 的适配应明确记录为 P-only。

长任务使用已有作业管理和状态工具。恢复先查询原作业、已有结果与剩余预算，再继续未完成步骤。Skill 提供记录和恢复指导，聊天关闭后的调度与模型唤醒由实际运行器决定。[execution.md](skills/rsi-agent/references/execution.md) 中的 `rsi-ml` 等入口属于原任务项目，未包含在此仓库。

### 4. 接入 kaggle-auto

[接入包](integrations/kaggle-auto/README.md) 提供独立引擎适配器与配置生成入口，由 Claude Code 加载冻结的完整 RSI Skill 和 m000 索引，按 kaggle-auto v1 协议交付候选、继承原预算并恢复原生会话。无需修改 kaggle-auto 核心；当前只运行 P/M 研究，P/M/U 保持冻结。适配器已做离线协议验证，真实模型启动及比赛联调尚未执行。

## 怎样判断它是否有效

不同结论需要不同对照：

| 要回答的问题 | 主要固定条件 | 实际比较对象 |
| --- | --- | --- |
| 加载初始 Skill 是否有用 | Agent、任务、工具、总预算及明确的记忆起点 | 无该研究 Skill 与冻结初始 P/M |
| 经验 M 是否有用 | 同一 P、任务、工具和总预算 | 空/旧 M 与候选 M |
| P 或 P/M 更新是否有用 | 相同起点、合法输入和研究条件 | 更新前与实际后继配对 |
| U 是否更会更新 | 同一 P/M 检查点、经历池、可改范围和总预算 | 新旧 U 产生的后继，并保留不更新对照 |

开发中反复用于修错或选版的任务，属于开发资料。独立确认使用未参与相应设计与选择的评价单元；确认结果一旦用于后续更新，对下一代就成为开发材料。跨任务家族的主张还需要相应来源与目标隔离。

检索、经历整理、诊断、所有候选、失败、复验和最终任务执行都计入成本。工程检查通过、开发接受、独立确认和实际后继使用分别报告。详细规则见 [evaluation.md](skills/rsi-agent/references/evaluation.md)。

当前 [验证记录](docs/validation.md) 只支持文本结构与所审阅合成情境中的规则一致性；本仓库尚未提供本版的真实任务收益、跨家族迁移或 U 自修改实测结果。原论文的成绩不作为本项目的成绩。

## 仓库结构与阅读顺序

```text
rsi-agent/
├── skills/rsi-agent/
│   ├── SKILL.md                 入口与按目的加载规则
│   └── references/
│       ├── research.md          P：研究职责、实验决策与任务策略 T
│       ├── memory.md            M：表达、检索、适用判断与维护规则
│       ├── learning.md          U：取证、诊断、P/M 更新和自身后继
│       ├── evaluation.md        比较对象、独立确认、成本与接受规则
│       └── execution.md         实际工具、长任务记录与恢复边界
├── memory/
│   └── INDEX.md                 研究者可读的初始经验索引，m000 空库
├── integrations/kaggle-auto/     可选 Claude Code 引擎适配器、配置与接入说明
├── tests/                       离线接入协议验证，无模型或平台调用
├── docs/
│   ├── design.md                当前完整设计
│   ├── validation.md            已完成的验证及证据范围
│   └── history/                 原设计快照
├── AGENTS.md                    仓库维护约定
└── README.md
```

想理解设计，先读 [design.md](docs/design.md)；要交给 Agent 使用，从 [SKILL.md](skills/rsi-agent/SKILL.md) 进入；要整理经验，读 [memory.md](skills/rsi-agent/references/memory.md) 和 [索引](memory/INDEX.md)；要判断现有证据支持什么，读 [validation.md](docs/validation.md)。

`memory.md` 保存经验管理规则，`memory/` 保存实际经验。T/H/R、运行输出、模型、数据和原始轨迹留在各任务工作区。原 Skill 五份 Markdown 保存在基线提交 `df53008`，历史方案见 [原设计快照](docs/history/2026-10-16-rsi-long-task-skill-design.md)。

## 参考论文

以下版本用于说明当前文本的来源；2026-10-21 核对了论文元信息、摘要及上文重点采用机制的相关方法段落。来源核对不等于完整复现。

- [ExpeL: LLM Agents Are Experiential Learners][expel] — arXiv:2308.10144，引用 v3。
- [Agentic Context Engineering: Evolving Contexts for Self-Improving Language Models][ace] — ACE，arXiv:2510.04618，引用 v3。
- [A-MEM: Agentic Memory for LLM Agents][amem] — arXiv:2502.12110，引用 v11。
- [SkillOpt-Lite: Better and Faster Agent Self-evolution via One Line of Vibe][skillopt] — arXiv:2607.03451，引用 v1。
- [VERSE: Verified Self-Evolving Optimizer for Agent Harnesses][verse] — arXiv:2610.02616，引用 v1。
- [Skill-V: Verifiable Self-Evolving Skill Library for Interactive Agents][skillv] — arXiv:2610.11781，引用 v1。
- [Do Self-Evolving Skills Generalize to Held-Out Tasks?][gso] — 提出 GSO，arXiv:2609.39148，引用 v2。
- [Self-Taught Optimizer (STOP): Recursively Self-Improving Code Generation][stop] — arXiv:2310.02304，引用 v3。
- [GEPA: Reflective Prompt Evolution Can Outperform Reinforcement Learning][gepa] — arXiv:2507.19457，引用 v2；作为可选搜索参考。

[expel]: https://arxiv.org/abs/2308.10144v3
[ace]: https://arxiv.org/abs/2510.04618v3
[amem]: https://arxiv.org/abs/2502.12110v11
[skillopt]: https://arxiv.org/html/2607.03451v1
[verse]: https://arxiv.org/html/2610.02616v1
[skillv]: https://arxiv.org/html/2610.11781v1
[gso]: https://arxiv.org/html/2609.39148v2
[stop]: https://arxiv.org/abs/2310.02304v3
[gepa]: https://arxiv.org/abs/2507.19457v2


## CI 的私有依赖权限

CI 并列检出固定提交的 rsi-skills，按 uv.lock 安装并执行离线测试。仓库需配置 RSI_REPO_READ_TOKEN，仅授予 para-rsi/rsi-skills 的 Contents: read；checkout 不持久化凭据。仓库策略禁止 deploy key，保持该策略。缺少依赖读取凭据时 CI 明确失败。

共享库升级在本框架功能分支更新子模块提交，执行测试并提交 gitlink 与 uv.lock；rsi-workflow 独立决定是否升级。对比实验应统一两个 gitlink，记录框架提交、共享库提交及快照指纹。新版本只用于新任务，恢复保持原快照与读取事件。kaggle-auto 可通过 `--framework-python` 使用各框架独立环境，goal 基线不加载 RSI 技能。
