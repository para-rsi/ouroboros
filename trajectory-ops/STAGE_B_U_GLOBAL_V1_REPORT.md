# 阶段 B 首版跨题复盘与平台工程改进单（U-Global v1，Post-Codex 加固版）

生成日期：2026-12-07  
数据底座：**12 场严格封盘实盘（跨 5 道赛题 / 4 个独立裁判-平台血统）+ 137 份全量旧版历史矿池（严格分源不混拼）**  
权威机器产物目录：`<LIVE_LAKE>/stage_b/u_global/live/`（`renameat2(RENAME_EXCHANGE)` 单系统调用原子发布，原生 `0700/0600`，Rule 0 单条/累积/报告全通过，Scanner A/B 全 4 份产物 `0 / 0` 命中）  
策略边界声明：本文仅面向人审复盘；所有平台改进建议均严格遵守 **12-06 Host 边界红线**（只做「如实给数据、防运维踩踏、防交卷乌龙」，绝不向 Host 硬编码研究策略、调参指令或 RM 准入策略），且全部默认 **`auto_apply = false`**（须人审圈选拍板）。

---

## 一、全局总览与去重口径（诚实双口径）

| 指标 | 实测值 | 说明 |
| --- | :---: | --- |
| 纳入封盘实盘场次 | **12 场** | 既有 7 场 + 近期封盘 5 场（在跑中的实盘与研究轨绝对 0 触碰） |
| **去重赛题域数** | **5 域** | Quantum（6 轮）、NTL（2 轮）、Darvin Obstacle（1 轮）、Darvin PPT #322（2 轮）、Darvin Word（1 轮） |
| **独立裁判/底座血统数** | **4 血统** | `kaggle / direct_zip`、`kaggle / type_c`、`darvin / local_deterministic`、`darvin / llm_judge`（**Darvin PPT #322 与 Word 共享同一 LLM 裁判模型血统，不虚报为 5 个独立血统**） |
| 紧凑证据视图字节数 | **3,700 B / 24,576 B** | 单场最大 `200 B <= 768 B`、单域最大 `220 B <= 1,024 B`、按需证据 `442 B <= 8,192 B`；代码硬锁上限（只允许收紧、禁止放宽） |
| 跨题模式库（`GLOBAL_PATTERNS.jsonl`） | **8 条（全部 `observation`）** | **`validated_count = 0`**，自由文本字段 **0**；`gp_obs_001` 严格仅引 4 场已核公榜晋升场 + 1 场反例；`gp_obs_006` 严格仅引 10 场含真实子代理存档的实盘场 |
| 失败分类库（`FAILURE_TAXONOMY.jsonl`） | **20 条（12 Gen2 + 8 Legacy）** | `source_generation` 严格分离（`gen2_live_12` vs `legacy_disk3_137`），`gen2_legacy_mixed = false`；旧版每类 `affected_run_count` 按唯一 `anon_rollout_id` 精确聚合 |
| RM 训练状态（`RM_FREEZE_STATUS.json`） | **`rm_training_frozen = true`** | 有效正门槛 `eval_pair = 85`（30 唯一工件端点，2 域），Blossom 不相交证据单元 **13 (< 30)**，缺双评审计 |
| `U-Local` 真实边界加固（`R16b`） | **已修复并全量单测覆盖** | 严格按同赛题 + 受保护 `scored` 提交收据磁盘实算工件 SHA 匹配前序 T0 公榜（Direct-Zip 匹配 `promoted_entry_bytes`，Type C 匹配 `recomputed_bundle_hash`，拒收裸浮点）；`R16b` 命中 `R15b` 公榜 `33.71282` 并拦截倒退提交 `33.66177`（`pending_calibration` + `regressed_vs_prior_t0` + `local_vs_lb_divergence=true`） |
| 安全扫描与全量回归测试 | **40 / 40 `pytest` 通过** | 全 4 份机器产物及本复盘报告均过 Scanner A/B **0 / 0** 命中；`GLOBAL_REPORT.json` 零宿主机路径/用户名/赛题名（统一不透明 `ev:input/live/...` 键）；本任务对三冻结仓 0 改动、0 `git push` |

---

## 二、五道实盘赛题逐题拆解（各方案具体优化、涨分与撞壁）

### 1. Quantum 电路编译（`google-verifiable-quantum-circuit-compilation`，6 轮：`R12 → R12b → R13 → R14 → R15b → R16b`）
- **基线与目标**：`google_quantum_ai_metric`（越大越好，3-salt 本地确定性校验 + Kaggle Direct-Zip 公榜）。
- **逐轮具体优化拆解**：
  - **`R12`（`33.6094 → 33.6097`，`pending_calibration`）**：方案 `D` 复现逆向测量零谓词清理，单次采样减少 `-10` paired T 门，3-salt 本地微涨 `+0.000334`；期间发生 `native_crashed`，且最终提交记录 `final/failed`（1 次未出分提交），无已核公榜。
  - **`R12b`（`33.6094 → 33.6495 / 33.6504`，公榜 **`33.66662`**，`promote`）**：
    - `C1/C2` 在可行切空间做 `W/H2_I` 与零特征值面钉扎 SQP 重拟合，仅带来 `+0.000004` 级微幅优化；
    - **`C3` 实现结构突破**：引入 head-bank 编译架构并叠加可行 GF/Givens 系数 Krylov 重拟合，5 个 head bank 从 `3225 → 3202 CCX/pass`（`12872 → 12826 T`），dev 跳涨 **`+0.0402`**；
    - **`C4`** 在 bank-0 局部重排中用单次受控 CCZ 替代无条件重算（`243 → 242.5` expected paid，全家族 `3201.5 paid/pass`），dev 再涨至 `33.6504`；而激进的通用 `|a,z>` XOR 路线（`C7/C8`）反而大幅跌回 `33.23–33.26`。
  - **`R13`（`33.6504 → 33.6571`，公榜 **`33.67422`**，`promote`）**：
    - `R1` 将 `q22` 的 HMR 释放提前，在 36q 处腾出第 5 个干净 carry host（预期 CCX `-0.5/shot`，`33.6538`）；
    - **`R2`** 叠加 36q 三重提前释放（省 `1.5` 预期 CCX 换 `0.5` CCZ，净省 `-1.0 paid/shot`，33 次旋转不变），dev `33.6571`、公榜涨至 **`33.67422`**。
  - **`R14`（`33.6571 → 33.6931 / 33.6948`，公榜 **`33.71018`**，`promote`）**：
    - 连续 6 步精细化硬件编译优化：`H5/H6` 引入高低仿射联合生命周期分配与纯 Clifford HMR 释放（bank7 `233 → 230`，`33.6781 → 33.6799`）→ `H7/H8` 引入四内头独立联合混合帧分配器与 bank0 晚助手（全家族降至 `3182.0/pass`，`33.6887 → 33.6913`）→ **`H9`** 用方向感知末端 Clifford/HMR 闭合彻底消除 bank1/5 剩余条件 CCZ（全家族 `3181/pass`，dev `33.6931`，公榜 **`33.71018`**）；
    - 更高本地 dev 候选 **`H11`**（`33.69482458`，在 bank0 重定向末端值超平面并跨 HMR 交换 5 次付费输出更新）在 `R14` 封盘时由已核公榜 `H9`（`33.71018`）胜出；而下一轮 `R15b` 实际以 **`H11`（`dev = 33.69482458`）**作为起始 `T0` 继续迭代（已核对 `R15b` `RUN.json` 与轨迹记录，非 `H9`）。`R14` 同时暴露工作区 `FINAL_SELECTION_RECEIPT.json` 与宿主机 `SEAL.json` 存在 4 字段分歧（Host 权威收据正确兜底）。
  - **`R15b`（T0 `H11` `33.6948 → 33.6957`，公榜 **`33.71282`**，`promote`）**：`P1` 优化 bank0 联合末端帧（`238 + half-rate`），本地与公榜同步微涨至 **`33.71282`**（已核提交 ID `77e7fb9d...`）。
  - **`R16b`（`33.6957 → 33.7131 / 33.7149`，closeout 公榜 **`33.66177`**，`pending_calibration` + **`regressed_vs_prior_t0`** + **`local_vs_lb_divergence=true`**）**：
    - **`D1`**（`e-83bf8092...`，dev `33.7131`）用场图张量传输无条件减少 `-11` DQI Toffolis/shot，本地 10 个原生 salt 0 相位错误，但 Kaggle 已核公榜实测 **`33.66177`**（较 `R15b` 起始 T0 的已核公榜 `33.71282` **倒退 `-0.05105`**，疑似 paired-phase / 隐藏 salt 校验差异）；
    - **`T1`**（`e-0be50abc...`，dev **`33.7149`**）在 `D1` 基础上补齐 paired phase-clean DQI（`-11.5`）并叠加 36q InvSqrt rank-9 合并前缀与时间 Clifford 偿还（`-0.25 paid`），但 MID 提交撞 **`stalled_timeout`**（1 次未出分提交），且该轮触发 **`subscription_pause`**。加固后的 `U-Local` 通过 `entry_sha256` 精确匹配 `R15b` 受保护已核提交记录（`match_kind = promoted_entry_bytes`）拦截了误晋升。

### 2. NTL 模型归因（`name-that-llm`，2 轮：`R6b → R6e`）
- **基线与目标**：`official_balanced_accuracy`（越大越好，5-fold group CV + Kaggle Type C 离线核提交），T0 基线 `0.6908`。
- **逐轮具体优化拆解**：
  - **`R6b`（`0.6908 → 0.7250`，`pending_calibration`）**：先完整复现审计 `Agraph` 延续基线（`0.7083`，冻结 PB115、无硬分配），再提出 **`Btopic`**（仅在未测行引入干净 Markov/CNN 信号 + 高精度 mutual3 主题边 + `0.7` 有界消息传递），full CV 提至 **`0.7250`（+0.0342）**、singleton `0.7017` / sparse `0.7091`。但两次 Kaggle Type C 提交（`mid` 与 `final`）均 **`failed`**（2 次未出分提交），且运行中遇到 **`auth_hard_error`**，无已核公榜。
  - **`R6e`（`0.6908 → 0.7402`，`pending_calibration`）**：先字节级独立复现 `0.7387` 延续基线（`R6e-B` 对照），再提出 **`R6e-C`**（折内纯净的长距离词汇选择集对比特征，严格限定未测行、冻结 Stage-2 与附件），dev 提至 **`0.7402`（+0.0494 vs T0）**（singleton `0.7124` / sparse `0.7185` / shifted `0.7211`）。但封盘时 Type C 核提交仍停留在 **`kernel_wait`**（1 次未出分提交），且运行中撞 **`subscription_pause`**，缺少已核公榜。

### 3. Darvin Obstacle #270（`darvin-obstacle270-gen2-smoke-20261207-r1`，1 轮）
- **基线与目标**：`dev_obstacle_f1_1m`（离线本地确定性裁判，冒烟场）。
- **具体优化拆解**：共记录 **11 个通过核验的得分对象（含 T0，11/11 scored-eligible）**——从纯前景启发式（`fgplain` `42.11` → `bright` `49.12` → `dark` `63.16`）与常值 `0.5m` 距离校准（`66.67`），迭代至前景对比度（`fgcontrast` `73.68`）与轮廓前景启发式（`contour, 34 near`，**`77.19`**）。因 **`budget_exhausted`** 封盘、无受保护线上回执且 `JUDGE.json` 未显式配置正 `min_effect`，诚实标 `pending_calibration` 并被排除出 RM 偏好对。

### 4. Darvin PPT #322（2 轮：`r1-resume3` + `office-k3ds-r1`）
- **基线与目标**：`case_mean_score`（fast8 dev 集，LLM 裁判 `phanrouter-PR-O-6.2-sol`，要求 8/8 有效 PPTX 且保护页 100% 无损）。
- **逐轮具体优化拆解**：
  - **`r1-resume3`（`0.3750 → 0.4625`，`pending_calibration`，`15/15` verified scored）**：沿 `r1→resume1→resume2→resume3` 断点续跑并继承 5 条已评候选，系统性尝试了多条架构与渲染优化：
    - `H2-diagram`（`0.4031`）：稳定原生圆环图居中指标/图例、防交叉响应式流程图、重平衡 CJK 孤行与证据挂载；
    - `H9`（`0.4063`）：前置展板契约（23s / 3000 token）校验源引文与数量，非法大纲自动安全回退；
    - `H16/H13/H11`（`0.4125 / 0.4156 / 0.4219`）：单次调用生成双独立完整草稿并按展板覆盖率/证据标志排序、连续产品机制插画渲染、密集架构无丢弃渲染；
    - **胜者 `H4`（`0.4625`，`+0.0875 vs T0`）**：原生表格自适应列宽/行高 + 优先级色调单元格 + 80 页合成高密度压力测试验证无孤行紧凑流程标签，8/8 交付全过；因 **`budget_exhausted`** 封盘、无线上回执且 0 门槛标 `pending_calibration`。
  - **`office-k3ds-r1`（T0 `0.4625`，`keep_t0`，`0/1` scored-eligible）**：以 `H4` 为新 T0 并接入 `office` 镜像与双模型路由，仅跑完 T0 校准即在第 76 次请求撞网关 **`route_mismatch`** 提前封盘，0 个新候选得分。

### 5. Darvin Word 文档交付（`darvin-word-delivery-gen2-v011-20261207-r3`，1 轮）
- **基线与目标**：`case_mean_score`（dev7 + 独立本地 holdout3，双层 Docker 代理 + 共享同一 LLM 裁判 `phanrouter-PR-O-6.2-sol`），T0 `0.4286`。
- **具体优化拆解**：在 15 条评估记录中取得 **13 条通过核验且具备计分资格的得分候选（`13/15`）**，形成清晰解耦的演进阶梯：
  - `L2`（`0.7500`）：锁定提示词与规划结构，仅切换体裁感知渲染器（8 场景 XML/PDF 零回归）；
  - `P1`（`0.7589`）：在 `L1` 上叠加 LibreOffice 显式页数预算核验与保内容有界压缩；
  - `Routing-only`（`0.7589`）：纯路由优化——新交付物以 Word 为事实参考源、多附件优先命名原件；
  - `D1`（`0.7679`）：单遍体裁编辑简报 + 结构/保真校验（不动渲染器与编辑路径）；
  - `O1`（`0.7679`）：纯传输层工程加固——有界请求/响应帧、截止期感知重试、原子发布与脱敏错误；
  - **胜者 `Portfolio drafting-only vs D1`（`0.7768`，`+0.3482 vs T0`）**：精准对齐显式要求的作品集结构与交付物口径、严格校验署名/成果宣称并区分概念稿与已完成品，7/7 硬校验与 Docker 健康全通过。该轮最终同样撞 **`route_mismatch`** 提前封盘；其 `HOLDOUT3_PUBLIC_RECEIPT.json` 明确声明为本地代理 holdout（`is_online_score=false`），诚实标 `pending_calibration`。

---

## 三、跨 5 道实盘的共性发现与旧版 137 份矿池对照

### 1. Gen 2 首批 12 场共性观察（全部 `level="observation"`，`validated_count = 0`）
- **有效共性观察**：
  1. **单变量/子系统解耦迭代在多道实盘中反复出现于最终胜出方案**：从 Quantum 逐 bank 局部重写（`C3→C4→R2→H5-H9→P1`）、NTL 冻结 Stage-2 单点特征增量（`Btopic`/`R6e-C`），到 PPT `H4` 与 Word `L2→P1→D1→O1→Portfolio` 的规划/渲染/路由/传输分层解耦，单次聚焦单个子系统并附带独立校验的迭代路径表现较稳健（因当前仅 5 域 / 4 独立血统且无对照分母统计，严格维持 `observation` 观察级，不作胜率结论外推）。
  2. **宿主机权威收据 + 已核公榜非退化门禁不可或缺**：`R14` 暴露工作区回执滞后于宿主机 `SEAL.json`（4 字段分歧）；`R16b` 暴露本地多 salt 全过但公榜实测倒退 `-0.05105` 的真实分歧，证明仅靠本地 dev 晋升存在实质风险。
  3. **外置旁车 L0 抢救 + 清单绑定显著提高轨迹完整度**：10 场含真实子代理运行的实盘共闭合 **147 / 153（96.1%）** 父子代理链，0 跨 split 泄漏，且全量 L1/L2 与 137 份旧矿池均达成 Scanner A/B **0 / 0** 命中。
- **高频摩擦与失败模式（`source_generation = "gen2_live_12"`，12 项，严格互斥核算）**：
  - `missing_verified_online_receipt`：**6 / 12 场（跨 5 域 / 4 血统）**（`R12`、`R6b`、`R6e`、`obstacle270`、`ppt-r1-resume3`、`word-r3`——严格不含已具备实测公榜的 `R16b`）；
  - `verified_lb_regression`：**1 场**（`R16b`：具备已核公榜但相对前序 T0 公榜倒退 `-0.05105`）；
  - `kaggle_submission_failed_or_stalled`：**4 场 / 5 次未出分提交**（按唯一 `(run_id, submission_id)` 精确统计：`R12` 1 次 `final/failed`、`R16b` 1 次 `mid/stalled_timeout`、`R6b` 2 次 `mid+final/failed`、`R6e` 1 次 `mid/kernel_wait`）；
  - `zero_min_effect_rm_exclusion`：**4 场（跨 3 域）** Darvin `JUDGE.json` 未显式声明正 `min_effect`，导致 **39 / 42 条通过核验的计分评估行**全数被外置 RM 零门槛门禁排除（`obstacle270` `11/11`、`ppt-r1-resume3` `15/15`、`ppt-office-k3ds-r1` `0/1`、`word-r3` `13/15`），RM 不相交证据单元卡在 `13 < 30`；
  - `darvin_eval_queue_legacy_3char_truncation`：**4 场（42 条历史评估行）** 仍带 3 字符截断哈希；
  - `route_mismatch_early_seal`：**2 场（跨 2 域，同属共享 LLM-judge 血统）**（`office-k3ds-r1` 0 新候选封盘、`word-r3`）；
  - `subscription_pause_interrupt`：**2 场（跨 2 域 / 2 血统）**（`R16b`、`R6e`）；
  - `budget_exhausted_seal`：**2 场（跨 2 域）**（`obstacle270`、`ppt-r1-resume3`）；
  - 其余单点事件：`auth_hard_error_interrupt`（1 场 `R6b`）、`native_crash_interrupt`（1 场 `R12`）、`trajectory_vs_authoritative_seal_divergence`（1 场 `R14`）、`unclosed_subagent_tree_starts`（6 条）。

### 2. 旧版历史矿池观察基线（`source_generation = "legacy_disk3_137"`，严格分源绝不混拼）
全量扫描 137 份历史 rollout（`37,646` 行 / `169.0 MB` / 0 隔离 / 0 截断 / `eval_pairs_generated=0` / `mixed_with_gen2=false`），产出 **585 条**观察级失败/避坑记录；按唯一 `anon_rollout_id` 聚合的覆盖场次数与命中总次数如下：
1. `validation_or_metric_error`：**111 场**（1,866 次）
2. `timeout_or_deadline`：**114 场**（1,271 次）
3. `file_or_path_missing`：**109 场**（694 次）
4. `subprocess_nonzero_exit`：**71 场**（353 次）
5. `import_or_env_dependency`：**111 场**（328 次）
6. `schema_or_format_error`：**43 场**（308 次）
7. `network_or_proxy_error`：**22 场**（121 次）
8. `oom_or_gpu_memory`：**4 场**（7 次）

对照可见：旧版历史矿池主要卡在脚本级超时、指标校验、依赖与路径缺失（覆盖 109–114 / 137 场），而 Gen 2 在容器隔离与自动化提交流程升级后，主要运维瓶颈已转移到 **上游网关路由一致性（`route_mismatch`）、订阅配额暂停（`subscription_pause`）、Type C/Direct-Zip 封盘前出分等待、以及离线本地任务 `JUDGE.json` 门槛字段序列化保真与线上核验回执绑定**。

---

## 四、排好优先级的平台工程改进单（供人审圈选拍板，全部 `auto_apply = false`）

完整机器校验版同步落盘于 `<LIVE_LAKE>/stage_b/u_global/live/PLATFORM_ACTION_BACKLOG.md`（严格守住 12-06 Host 边界，0 条策略/调参/RM 准入指令）：

| 优先级 | 编号 | 改进项（仅 Host / 水电 / 运维工程） | 归属范围 | 核心实测证据 | 最小工程改法与验收门禁 |
| :---: | :---: | --- | --- | --- | --- |
| **P0** | **P0-1** | 网关 `route_mismatch` 开跑前健康探针 + `subscription_pause` 结构化记录 | 外置启动脚本（不动 wheel）+ 未来 `v0.1.2` 单审 | `2` 场撞 `route_mismatch`（`1` 场 0 新候选封盘）、`2` 场撞 `subscription_pause`、`1` 场 `auth_hard_error` | 开跑前探活全部 primary/subagent/judge 路由别名；未来 `v0.1.2` 在 `STATUS.json` 持久化暂停起止时间戳。门禁：开跑 10 分钟内 `route_mismatch = 0`。 |
| **P0** | **P0-2** | 已核 Public LB 非退化审计 + 封盘前提交出分看门狗 | 外置 `u_local.py`（已按严格 SHA 落地）+ 未来 `v0.1.2` 看门狗 | `1` 场（`R16b`）dev 涨但公榜跌 `-0.05105`；`4` 场累计 `5` 次非出分提交；`6/12` 场缺已核线上回执 | 保持外置 `u_local.py` 仅信任同赛题受保护 `scored` 收据的实算磁盘工件 SHA（Direct-Zip vs Type C 分流）；未来 Host 封盘前增加在途提交轮询缓冲。门禁：0 例公榜退化标 `promote`；`>=90%` 终选提交封盘前落定终态。 |
| **P0** | **P0-3** | `JUDGE.json` 门槛字段序列化保真（显式区分 `null` 未配置与显式 `0.0`） | 外置任务启动序列化（不动 wheel，**不向 Host 写 RM 策略**） | `4` 场 Darvin（`3` 域、`39/42` 通过核验计分行）在 `JUDGE.json` 中省略 `min_effect`，导致"未设置"与"有意设 0.0"不可区分 | 仅做数据保真：在受保护 `JUDGE.json` 显式写入任务已配置门槛（`min_effect` 写浮点或 `null`，配 `min_effect_source`），**正门槛 RM 准入裁决严格留在外置 `trajectory-ops`**。门禁：新生成 `JUDGE.json` 100% 显式携带 `min_effect` 与 `min_effect_source`。 |
| **P1** | **P1-1** | 消除工作区与宿主机 `SEAL.json` 收据分歧 + 标准化线上回执入库 | 未来 `v0.1.2` 单审 | `1` 场（`R14`）4 字段分歧；`6` 场缺保护态已核线上/公榜回执 | 封盘定稿后由 Host 原子镜像 `FINAL_SELECTION_RECEIPT.json`；提供标准 CLI 将外部线上回执按 `(candidate_id, artifact_sha)` 写入 `0700` 受保护宿主目录。门禁：收据分歧 `= 0`。 |
| **P1** | **P1-2** | 外置旁车定时抢救 + 清理 `eval_queue` 历史 3 字符哈希截断 | 外置 systemd timer + 未来 `v0.1.2` | `6/153` 子代理 start 未闭合；`4` 场 Darvin 存在 `42` 条 3 字符截断字段 | 以 systemd timer 定期运行带 `--protect-run-id` 的 `rescue --lane live`；未来 `v0.1.2` 输出完整 64-hex `source_judge_digest`。门禁：子链闭合率 `>= 98%`，新场截断字段 `= 0`。 |
| **P2** | **P2-1** | 容器启动 5 秒依赖/挂载/超时信号自检 | 外置镜像/启动脚本（不动 wheel） | 旧矿池 `timeout` 114 场/1,271 次、路径缺失 109 场/694 次、依赖缺失 111 场/328 次；Gen 2 `R12` 1 场 `native_crashed` | 容器入口执行 5s 快速自检并结构化写入退出码。门禁：100% 崩溃/超时在 `RUN.json`/`STATUS.json` 具结构化退出码。 |

---

## 五、冻结仓审计状态、Batch 2 预期补齐维度与下阶段 Backlog

### 1. 冻结仓与隔离审计（如实记录）
- **本任务范围**：所有代码改动严格限定于外置 `trajectory-ops`；对三个冻结仓（`rsi-system-agent`、`darvin-rsi`、`rsi-research`）**0 文件改动、0 `git push`**，对在跑实盘及研究轨数据湖 **0 触碰**。
- **实时工作区如实观测**：检视三仓当前 `git status` 时，观察到 `rsi-system-agent` 存在其他并发任务留下的未提交改动（`kaggle_account.py`、`kaggle_bridge.py`、`runner.py`、`gen2_run.py` 及 `test_gen2_ops_kaggle_push_retry.py`），`rsi-research` 存在既有未跟踪 `cache/` 目录，`darvin-rsi` 工作区完全干净——上述并发/既有状态均由本任务原样保留、未作任何修改或清理。

### 2. Batch 2 增量补录预期补齐维度
1. **全新异质科学域（分子质谱鉴定）**：新增第 6 个赛题域与独立科学谱图评估血统，打破当前 85 对 RM 偏好对全部集中在 2 个 Kaggle 域的局限。
2. **PPT 新架构对照 + 门槛保真 + 双评审计解锁 RM**：待后续 Darvin 实盘封盘、任务侧按 **P0-3** 如实记录预注册正门槛并完成双评审计（`DualRaterAudit`，`n >= 20`, `kappa >= 0.6`），有望将 Blossom 最大不相交证据单元从当前 **13** 推进至 **`>= 30`** 解冻门槛。
3. **纯研究轨独立验证**：待生产预注册处理臂锁定 `RESEARCH_ARM.json` 后，按 G6 门禁独立发布至 `<RESEARCH_LAKE>/`，在不污染实盘湖的前提下检验跨题模式迁移效应。

### 3. 下阶段输入 SHA 绑定 Backlog（显式留痕）
- 当前 `GLOBAL_REPORT.json` 的 `input_sha256s` 已通过不透明键 `ev:input/<lane>/<kind>/<id>` 绑定 3 类上游汇总/单场产物（`stage_b_summary`、`legacy_pool_summary` / `legacy_taxonomy`、全部 12 场 `u_local` 的 `U_REPORT.json` 与 `T0_PROMOTION.json`）及 `rule0_config`；下一阶段计划进一步把单场底层 `RUN.json`、`JUDGE.json` 与宿主机权威收据 SHA 直接纳入全局输入清单，实现端到端密码学闭环。
