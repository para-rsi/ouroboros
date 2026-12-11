# 第一步落地实测报告（Post-Codex 13 条 Must-Fix 加固收口版）：方案 A（客观技术记忆整理员 + 只读脱敏笔记包）与低优先级自动搬运/7 天验真清理守护任务

生成日期：2026-12-08  
开发目录：`<TRAJECTORY_OPS_REPO>/`（完全独立于三冻结仓与 `experiment-board`，0 `git push`）  
隔离真文验证目录：`<LIVE_LAKE>/_scheme_a_verify/`（全新重建、原生 `0700/0600`，既有 `<LIVE_LAKE>/{l0,stage_b}` 原样不动）  
定时任务模板目录：`<TRAJECTORY_OPS_REPO>/systemd/`（已过 `systemd-analyze --user verify`；本机 `0 unit files listed`，**未激活常驻 timer**）

---

## 一、安全红线与边界审计总览

| 安全红线 | 实测核验结果 | 证据摘要 |
| --- | :---: | --- |
| 三冻结仓 + `experiment-board` 零改动 | **通过** | 所有代码与测试严格限定在 `trajectory-ops/`；对 `rsi-system-agent`、`experiment-board`、`darvin-rsi`、`rsi-research` 0 改动、0 `git push` |
| 0 触碰在跑实盘 & 0 删真实源盘 | **通过** | 真实只读 `housekeep --lane live --dry-run --cleanup-dry-run` 自动保护 **20 个**活跃/未封盘目录，`eligible_count = 0`、`deleted_count = 0`、`already_absent_count = 0` |
| 保留既有已落盘资产不动 | **通过** | 方案 A 真文验证与干跑回执全部落于隔离目录 `<LIVE_LAKE>/_scheme_a_verify/`，`<LIVE_LAKE>/{l0,stage_b}` 零改写 |
| 全量交付件门禁零放松（G2 / G5 / P0-3 / G6 / `renameat2`） | **通过** | 全量 **54 / 54 `pytest -v`** 通过；4 场真实封盘全部文件 + `HOUSEKEEPER_STATUS_DRYRUN.json` + `CLEANUP_AUDIT_DRYRUN.jsonl` + 本报告均过 Scanner A/B **`0 / 0`** 与 G5 **`0 / 0`**，权限全 `0700/0600` |

---

## 二、1 轮 Codex 审查 13 条 Must-Fix + 1 条 Quick-Fix 逐项闭环清单

| 编号 | 类别 | 修复落点与闭环行为 | 专项回归验证 |
| :---: | :---: | --- | --- |
| **MF #1** | 7 天硬下限 + 严格带时区时间 | `auto_housekeeper.py` 与 `cli.py` 硬锁 `cleanup_min_age_days >= 7.0` 且有限（拒绝 `NaN`/`Infinity`/`<7.0`）；`archived_at_utc` 必须为带显式时区的完整 ISO-8601 时间戳（拒收纯日期与无时区时间） | `test_mf1_hard_7day_floor_and_strict_tz_archived_at` |
| **MF #2** | 删源范围 1:1 严格等价 | `ARCHIVED.json` 必须绑定 `source_host` 与规范 `source_scratch`；拒收缺失/空 `subagents`；`sidecar.py` 扫描回传顶层多余条目、`subagents` 多余条目与 job 内非普通条目，仅当源端与共享盘已验真归档 **1:1 精确相等**时才允许清理 | `test_mf2_and_mf3_exact_source_equivalence_binding_and_ancestor_symlinks` |
| **MF #3** | 逐级拒符号链接 + 规范重验 + 宿主身份 | 本机、远端源目录与共享盘 L0 目录均自 `/` 起逐级校验无符号链接；规范 `realpath` 后重验白名单与全部禁区黑名单；`LocalAndSshTransport` 通过 `detect_local_host_key()` 识别真实宿主（不再盲猜 `gpu16`）；`install_housekeeper_timer.sh --install` 核验 `gpu16*` 宿主 | `test_mf2_and_mf3_exact_source_equivalence_binding_and_ancestor_symlinks` |
| **MF #4** | 活跃占用全探测 + 先保护后读 + 锁内复验 | 活跃探测覆盖 `docker inspect` 容器实际 `Mounts[].Source` 与宿主机 `/proc/*/cmdline` + `cwd` + `fd`（探测失败 fail-closed）；先按轨道与实时占用生成保护名单再读任何 `RUN_MANIFEST.json`；真删除前在规范源锁内立即复查容器挂载与进程占用 | `test_mf4_5_6_7_mounts_strict_proof_two_phase_audit_and_already_absent` |
| **MF #5** | 收紧强证契约 | `SEALED_READY_FOR_RESCUE.json` 要求固定 `schema=="sealed-ready-v0.1.2"`、`ready is True`、`run_id` 与 `writer_exited_at` 精确一致且可定位容器缺席；closeout JSON 拒收无结构散落文件与错绑 `run_id`；`superseded_and_stopped` 清理分支重核 `box_stopped=True` 与容器身份 | `test_mf4_5_6_7_mounts_strict_proof_two_phase_audit_and_already_absent` |
| **MF #6** | 全局规范源锁 | 真删除统一在共享 `cleanup_lock_root` 下按 `sha256(f"{host}:{canonical_scratch}")` 获取持久化 `flock`，不依赖调用方 `--lake-root`/`--lock-path` | `test_mf4_5_6_7_mounts_strict_proof_two_phase_audit_and_already_absent` |
| **MF #7** | 先写意向再删再写终态 | 删除前先追加并 `fsync` `event="delete_intent"` 至 `CLEANUP_AUDIT.jsonl`，删后再追加 `event="delete_result"`（`deleted` / `already_absent` / `uncertain_needs_verify` / `failed`）；`already_absent` 独立计数，严禁计入 `deleted_count` | `test_mf4_5_6_7_mounts_strict_proof_two_phase_audit_and_already_absent` |
| **MF #8** | 全输入文件名与挂载路径/用户名 G2 | `candidate_diffs/` 非认证 `eval_id` 文件名一律投影为 `diff_NNN_<tag>.diff`（零原始文件名流出）；`redactor.py` 及独立 Scanner A/B 补齐全部绝对挂载路径（清除 R14 两份 diff 第 445 行挂载路径）与本机用户名检测；单条违规 diff 独立隔离跳过 | `test_mf8_and_mf9_mount_path_username_raw_diff_name_unit_numbers_and_bundle_g5` |
| **MF #9** | 带单位数字 + 无自报遮蔽 + 附件同口 G5 | `u_local.py` 与 `note_synthesizer.py` 拦截全部带单位数值（如 `31s`、`128MB`、`2.5x`、`50%`，彻底清除 Word `TECH_MEMORY.json` 残留 `31s`）；移除候选模块名/锚点对自由文本数字的遮蔽；`readonly_notes_bundle/` 全部文本（含 `NOTES_REDACTED.md` 与 `diffs_redacted/*.diff`）统一过 G5 策略脱敏（替换 `[REDACTED_STRATEGY_DIRECTIVE]` 并计数，Word `NOTES_REDACTED.md` 命中 2 行全部拦截） | `test_mf8_and_mf9_mount_path_username_raw_diff_name_unit_numbers_and_bundle_g5` |
| **MF #10** | 历史继承路径约束 + 显式 `lane` + 先复扫再去重 | `--prior-u-local-dir` 严格约束在本轨 `allowed_prior_roots` 内并逐级禁符号链接；要求前序 `U_REPORT.json`、`TECH_MEMORY.json`、`CERTS.jsonl` 显式携带 `lane == expected_lane`（缺失即拒）；所有继承条目先过 G2 + G5 + 数值复扫再执行去重 | `test_mf10_12_13_prior_isolation_overlap_publish_identity_and_llm_slow_drip_fallback` |
| **MF #11** | 状态/审计/报告零原文回带 + 全量发布件终扫 | `HOUSEKEEPER_STATUS.json`、`CLEANUP_AUDIT.jsonl` 与 CLI 输出移除全部绝对宿主机路径与原始异常字符串；`u_local.py` 净化 G5 回执（仅留计数与规则名）；发布前对暂存目录内全部文件与 housekeeper 状态/审计执行 Scanner A + 独立 Scanner B `0/0` 终扫 | `test_mf4_5_6_7_*` + 4 场实测 + 实机 dry-run |
| **MF #12** | LLM 墙钟总时限 + 响应上限 + 无条件降级 | LLM HTTP 改为 `deadline` 墙钟总时限逐块分片读 + `512 KiB` 响应上限（击破慢滴拖死）；空输出/全拒收/任意整理或附件异常均自动平滑降级为确定性或纯 Host 交付，绝不阻塞 `u-local` | `test_mf10_12_13_prior_isolation_overlap_publish_identity_and_llm_slow_drip_fallback` |
| **MF #13** | 禁覆盖历史目录 + 发布锁身份核对 + 同代共享锁读 | 强制拦截 `output_dir` 与任一 `prior_u_local_dir` 重叠；`publish_directory_generation` 在发布锁内校验既有 `U_REPORT.json` 的 `(run_id, lane)` 一致性；读取 `--prior-u-local-dir` 持同目录共享发布锁 `LOCK_SH` 保证跨文件同代一致 | `test_mf10_12_13_prior_isolation_overlap_publish_identity_and_llm_slow_drip_fallback` |
| **QF #1** | 报告附件列口径清晰 | 下表已显式标注「不含 manifest / 含 manifest」（如 R14/R15b/PPT/Word 完整为 `12/13`、`3/4`、`17/18`、`17/18`） | 见下节实测表 |

---

## 三、修复后全量测试与真实历史端到端复验结果

### 1. 自动化测试全量结果（`pytest -v`）
- **总计：`54 passed, 0 failed`**（耗时 `54.18s`，覆盖既有 40 项 + 方案 A 5 项 + housekeeper 4 项 + Codex 13 条 Must-Fix 回归专项 5 项）：
  - `tests/test_scheme_a_note_synthesizer.py`（5 项全绿）
  - `tests/test_auto_housekeeper.py`（4 项全绿）
  - `tests/test_step1_codex_mustfix_regressions.py`（5 项全绿，覆盖全部 13 条 Must-Fix 非空心负例/正例）
  - 既有 7 套 Stage A / Stage B / G1 / G2 / G3 / U-Local / U-Global 回归（40 项全绿）

### 2. 四场真实已封盘实盘全新重建实测（`<LIVE_LAKE>/_scheme_a_verify/u_local/`）

| 实盘 `run_id` | 赛题线 | 前序继承源 | 客观改动 | 累计死路（继承） | `readonly_notes_bundle` 文件数（不含 manifest / 含 manifest） | 附件 G5 脱敏行数 | Brief & Tree & 附件 G5 命中 | 全目录 Scanner A / B（全文件数） | 权限 |
| --- | --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `gen2-quantum-r14-20261207-0331` | Kaggle Quantum | 无 | 11 | 2（0） | **12 / 13**（含 10 份 diff） | 0 | `0 / 0 / 0` | **`0 / 0`**（20 文件） | 全 `0700/0600` |
| `gen2-quantum-r15b-20261207-1218` | Kaggle Quantum | `R14`（链式） | 4 | **2（2）** | **3 / 4**（含 1 份 diff） | 0 | `0 / 0 / 0` | **`0 / 0`**（11 文件） | 全 `0700/0600` |
| `darvin-ppt322-gen2-v011-20261207-r1-resume3` | Darvin PPT #322 | 无 | 19 | 9（0） | **17 / 18**（含 15 份 diff） | 0 | `0 / 0 / 0` | **`0 / 0`**（25 文件） | 全 `0700/0600` |
| `darvin-word-delivery-gen2-v011-20261207-r3` | Darvin Word | 无 | 18 | 2（0） | **17 / 18**（含 15 份 diff） | **2** | `0 / 0 / 0` | **`0 / 0`**（25 文件） | 全 `0700/0600` |

- **逐项定点核查全部清零**：
  - R14 全 10 份 `diffs_redacted/*.diff` 中绝对挂载路径残留 `= 0`；
  - Word `TECH_MEMORY.json` 中未核 `31s` 残留 `= 0`；
  - Word `readonly_notes_bundle/NOTES_REDACTED.md` 中策略词命中 `= 0`（原有 2 行命中已脱敏为 `[REDACTED_STRATEGY_DIRECTIVE]`）；
  - 全 4 场总计 81 份产物文件均过独立 Scanner A/B `0 / 0`、本机用户名命中 `= 0`、权限 100% `0700/0600`。

### 3. 真实主机只读 `housekeep --lane live --dry-run --cleanup-dry-run` 与 `systemd` 复验
- **4 台 Worker 机探活（含 `docker inspect` 挂载探测）**：`gpu16`、`gpu03`、`gpu52`、`gpu81` 全部在线（`unreachable = []`），耗时 `2m03s`，`status = ok`、`errors = 0`；
- **动态活跃保护**：自动保护 **20 个**活跃/未封盘目录（live 轨 19 个 + research 轨 1 个），0 读/0 写/0 锁；
- **干跑搬运与方案 A 计划**：发现 12 个强封盘根（10 个含子代理、147 个 job、约 `2.76 GB`），计划为 12 场封盘实盘补跑方案 A 并自动衔接同题前序继承链；
- **7 天清理干跑**：评估 31 条 live 轨记录，**`eligible_count = 0`、`deleted_count = 0`、`already_absent_count = 0`、`total_freed_bytes = 0`**；
- **状态与审计双扫 0/0**：`HOUSEKEEPER_STATUS_DRYRUN.json` 与 `CLEANUP_AUDIT_DRYRUN.jsonl`（31 行）权限均为 `0600`，**零绝对宿主机路径、零本机用户名、Scanner A/B 均为 `0 / 0`**；
- **`systemd` 模板核验**：`install_housekeeper_timer.sh --verify-only` 退出码 `0` 通过，`systemctl --user list-unit-files 'trajectory-housekeeper*'` 返回 `0 unit files listed`（保持未激活）。

---

## 四、第二步待办清单（4 项留痕，供后续迭代安排）
1. `auto_housekeeper.py`：按前序关系拓扑排序回填多轮 `u-local`，并持久化 Stage B 失败重试状态；
2. `note_synthesizer.py`：收紧确定性死路判定规则，避免将 PPT 预期拒绝非法输入的成功压力测试误标为失败死路；
3. `systemd/install_housekeeper_timer.sh`：升级为预验证临时单元后再原子替换、安装失败自动回滚、卸载时核实服务完全停止；
4. `tests/test_auto_housekeeper.py`：对齐 marker 与续跑准入条件，并在隔离场景覆盖真实远端删除器分支。
