# Kaggle Gen 2 Host 契约

Host 负责裁判真值隔离、费用与权限风控、GPU 与容器租约及截停、T0 保底和最终交付。科研选线、失败归因和轮后提炼归 Agent 技能。平台回执与本地评分各保留原始口径。

## 启动与只读输入

- 24020 和 [Runner](scripts/gen2_run.py) 共用 `gen2-profile/v1`。看板的 `asset_policy=auto` 解析为所选赛题的私有策略文件路径，再写入 Profile。禁用测试号终选时显式设 `submission.allow_test_account_final=false`，已授权 MID 仍按配置执行。
- 实盘使用 `--profile`。旧裸 CLI 在赛题允许网页检索时必须显式配置 L1 检索与 L2 出口，或分别用 `--disable-search`、`--disable-egress` 关闭，遗漏即拒绝预检和启动。发车后核对 `RUN_MANIFEST.json` 与 `LAUNCH_POLICY.json`。
- 容器内 `/inputs/gen2/OPENING.md` 是开局单一事实源，预检和启动共用渲染。当前 TREE 同级的 `readonly_notes_bundle/` 存在时只读挂到 `/inputs/gen2/prior-notes/`。
- 实盘默认加载冻结的 `rsi-skills-2.0.4`（可通过 `RSI_SKILLS_DIR` 或 `--default-skills-dir` 一键回退至 `rsi-skills-2.0.2`）。仅启用实盘公开研究时注入 `/inputs/tools/prior-art/data/discussions2026.sqlite`，只读挂载。独立 `rsi-research` 考场物理零挂载。
- 网页调研开放 `chatgpt_dr`、`chatgpt_pro`、`gemini_dr`、`gemini_chat` 四档，`auto` 使用本轮默认通道，硬禁 GPT `instant`。Gemini 固定 `4 Neon`、高思考及网关自动清理。用 `--keep-open` 留会话，以 `--conversation-url` 在本轮同通道追问，最后用 `rsi dr finish` 收尾且不占推理配额。默认每轮 L1 200 次、alt-worker 10 次（硬上限 30）、DR 10 次。

## 轮内资产

- `#259` 二期。Kaggle 实盘自动准入由 `rsi asset request` 发起。`allow_remote_fetch` 允许 Host 经 `17891` 核验并下载未缓存的公开 HF 固定版本至 `/mnt/zt/disk4/public-asset-cache`。适用许可黑名单、时间边界、盲测防泄漏和 64 GiB/资产、192 GiB/轮配额。通过只读 `/assets/<slot>` 原子发布，容器免重启。研究线请求返回 403。
- Type C 由 Host 核验 Kaggle 原生固定版本、原件和提交账号可见性。单个 Companion 上限 1 GiB。交付声明须绑定实际用到的资产。
- `#274` 批量合成与打标使用 `rsi batch-llm`，默认 `enabled=false`，关闭时不下发容器工具指引，推理端点返回 403。研究线始终禁用。实盘显式开启后，Host 在容器工作目录读写 JSONL，输入 `prompt` 和可选 `id`，输出 `text` 或逐行错误。按请求、token 和费用封顶并记账。
- 模型遥测双写本轮用量账和 `/mnt/zt/disk4/.telemetry/pi-sessions/`。四端对账要求上游用量、Relay 逐笔记录、`COST_SUMMARY.json`、Pi 会话导出对齐，同口径的输入、输出、缓存读写误差均为零。

## 四类异常分支必须保留

1. [模型 Relay](integrations/gen2_thin/model_relay.py) 对 429 退避并保留结构化失败。订阅低配额仅按授权回退，回退不可用时明确拒绝。
2. [Kaggle 桥](integrations/gen2_ops/kaggle_bridge.py) 在推版或提交超时后先查版本和平台状态。操作者手选的终选仍须回读核验平台 selection 与回执。仅同一操作取得明确平台未生效证明（`status="absent"`、`quota_consumed is False` 且来源与操作元数据匹配）时，方可经 `scripts/gen2_run.py --reconcile-platform <RUN_ID> --release-pending-upload <ITEM_ID>` 调用 `KaggleBridge.release_pending_upload()` 解除待决上传绑定；空列表、未命中、在途、截断、缺 `ref`、额度未知或已生效一律拒绝解绑且不重发。
3. [代理门禁](integrations/gen2_ops/proxy_guard.py) 对每个重定向重新验 URL 和解析 IP，DNS 异常或私网、回环、宿主机地址一律拦截。GPU16 公网出口经 `127.0.0.1:17891`。
4. [续跑锁](integrations/gen2_thin/profile.py) 核对冻结策略，拒绝权限、预算或提交策略漂移。远端容器清理遇 SSH 255、超时或 Docker 异常时保留容器标识，核实已移除后才能释放状态并续跑。
