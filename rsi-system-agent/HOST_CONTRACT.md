# Kaggle Gen 2 Host 契约

Host 负责裁判真值隔离、费用与权限风控、GPU 与容器租约及截停、T0 保底和最终交付。科研选线、失败归因和轮后提炼归 Agent 技能。平台回执与本地评分各保留原始口径。

## 启动与只读输入

- 24020 和 [Runner](scripts/gen2_run.py) 共用 `gen2-profile/v1`。看板的 `asset_policy=auto` 解析为所选赛题的私有策略文件路径，再写入 Profile。禁用测试号终选时显式设 `submission.allow_test_account_final=false`，已授权 MID 仍按配置执行。
- 实盘使用 `--profile`。旧裸 CLI 在赛题允许网页检索时必须显式配置 L1 检索与 L2 出口，或分别用 `--disable-search`、`--disable-egress` 关闭，遗漏即拒绝预检和启动。发车后核对 `RUN_MANIFEST.json` 与 `LAUNCH_POLICY.json`。
- 容器内 `/inputs/gen2/OPENING.md` 是开局单一事实源，预检和启动共用渲染。当前 TREE 同级的 `readonly_notes_bundle/` 存在时只读挂到 `/inputs/gen2/prior-notes/`。
- 实盘默认加载冻结的 `rsi-skills-2.0.2`。仅启用实盘公开研究时注入 `/inputs/tools/prior-art/data/discussions2026.sqlite`，只读挂载。独立 `rsi-research` 考场物理零挂载。
- 网页工具默认开放 `chatgpt_dr`、`chatgpt_pro`、`gemini_dr`、`gemini_chat` 四档，`auto` 使用本轮默认通道。两个 DR 档用于联网调研，其余用于盲问。Gemini 固定 `4 Neon`、高思考及网关自动清理。追问必须使用本轮账本中同通道的会话，显式收尾不占推理配额。

## 轮内资产

- 启用自动准入的 Kaggle 实盘，由 Agent 自行发起 `rsi asset request`。Host 按黑名单拒绝非商业、ND、私有及赛题明令禁止的条款或资产，自动核验公开来源、固定版本、发布时间和防泄漏证据。远程拉取启用时，可经 GPU16 公网下载代理申领本地未缓存的 HF 固定版本。Host 在拉取前核验元数据并预留配额。
- 默认每资产 64 GiB、每轮 192 GiB、单个 Companion 1 GiB。当轮通过共享只读 `/assets/<slot>` 交付，容器无需重启。Type C 可新增 Kaggle 原生大源，由 Host 核验固定版本、原件和提交账号可见性。交付声明须绑定实际用到的资产。
- 批量 LLM 默认关闭。实盘显式开启后，Host 只读写容器工作目录的 JSONL，按请求、token 和 Host 计价封顶，并记录批次账本。输入行使用 `prompt` 及可选 `id`，输出行记录 `text` 或逐行错误。
- 模型遥测双写本轮用量账和 `/mnt/zt/disk4/.telemetry/pi-sessions/`。四端对账要求上游用量、Relay 逐笔记录、`COST_SUMMARY.json`、Pi 会话导出对齐，同口径的输入、输出、缓存读写误差均为零。

## 四类异常分支必须保留

1. [模型 Relay](integrations/gen2_thin/model_relay.py) 对 429 退避并保留结构化失败。订阅低配额仅按授权回退，回退不可用时明确拒绝。
2. [Kaggle 桥](integrations/gen2_ops/kaggle_bridge.py) 在推版或提交超时后先查版本和平台状态。操作者手选的终选仍须回读核验平台 selection 与回执。仅平台证明未生效时可由 [运维桥](integrations/gen2_harness/ops_wiring.py) 解除待决上传绑定。
3. [代理门禁](integrations/gen2_ops/proxy_guard.py) 对每个重定向重新验 URL 和解析 IP，DNS 异常或私网、回环、宿主机地址一律拦截。GPU16 公网出口经 `127.0.0.1:17891`。
4. [续跑锁](integrations/gen2_thin/profile.py) 核对冻结策略，拒绝权限、预算或提交策略漂移。远端容器清理遇 SSH 255、超时或 Docker 异常时保留容器标识，核实已移除后才能释放状态并续跑。
