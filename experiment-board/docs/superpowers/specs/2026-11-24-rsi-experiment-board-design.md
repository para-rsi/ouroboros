# RSI 实验动态看板（RSI Experiment Board）设计规范

- **日期**：2026-11-24
- **目录**：`/mnt/disk1/zengzhitao/rsi-lab/experiment-board/`（独立本地 Git 仓库，无 remote）
- **定位**：独立、只读、零第三方依赖的 RSI Director 实验实时监控 Web 看板

---

## 1. 背景、目标与边界

### 1.1 背景与痛点
当前在 GPU16 上通过 `systemd --user` 常驻并发运行多路 RSI Director 实验（例如 `rsi-v3-sprint-20261123` 下的 `climx_r3_u007`、`ob_r4_u007`、`gemma4_r4_opendata` 等），历史实验目录已超过 200 个。每次查看进度、报错、公榜回执或对比多轮涨分都需要重新开启会话手动查盘。本系统提供一个持续在线、免登记自动发现的动态看板，让浏览器随时可读全部在跑与近期实验状态。

### 1.2 核心目标
1. **免登记自动发现**：每次通过 `systemd --user` 新开跑的 RSI Director 实验，或在扫描根目录下新生成的 `run/STATE.json`，无需任何手动配置即可在数秒内自动出现在看板。
2. **实时运行总览与异常告警**：一眼看清所有在跑与近期实验的生命周期、剩余预算、本地最优分 vs 基线、公榜分与提交额度、费用/HTTP 报错及 GPU 槽位；自动置顶标红/标黄进程退出、卡死、持续报错、快到期无有效交付等异常。
3. **单实验深度下钻**：点击任意实验进入详情，查看并行 Executor 任务线状态与当前动作、本地/公榜分演进曲线、候选列表与 `delivery_validation` 校验明细、Director 决策时间线以及日志尾行。
4. **同赛题多轮次演进对比**：按比赛自动归组（如 `obscura` 的 R1 → R2 → R3 → R4），横向对比各轮起点、最优本地分、最优公榜分、`P/M` 版本与耗时。
5. **内网 + Tailnet 随时访问**：作为独立 `systemd --user` 服务监听 `0.0.0.0:24020`，可通过内网（`http://172.28.4.16:24020`）与 Mac Tailnet（`http://100.97.229.70:24020`）直接打开，完全独立于 `rd-cockpit`。

### 1.3 显式非目标与约束
- **严格只读**：不提供停止/重启服务、编辑配置、触发提交或任何写入实验目录的接口；绝不通过 SSH 访问远端 GPU 机。
- **聚焦 RSI Director 实验**：不纳管非 Director 实验（如 `u-ablation-*` 脚本、ASR 训练任务、单卡临时 `rsi-3lc-*` 作业）。
- **零外部依赖与无构建链**：后端仅使用系统 `/usr/bin/python3`（3.10.12）标准库，不新建 `.venv`；前端使用原生 HTML/CSS/ESM JS 与内联 SVG，零外网 CDN、零 Node/Vite 构建链。
- **严守 Type A / B / C 汇报口径**：本地 CV/OOT 分数与 Kaggle Public LB 分数始终分栏、分图展示，绝不对两者做未校准的加减或名次换算。

---

## 2. 总体架构与模块职责

```text
/mnt/disk1/zengzhitao/rsi-lab/experiment-board/
├── board/
│   ├── __init__.py
│   ├── config.py        # 配置解析（端口、扫描根目录、告警阈值、Cockpit 地址）
│   ├── discovery.py     # 双源自动发现（systemd --user + 磁盘目录扫描）与主键合并
│   ├── parser.py        # 只读解析 STATE/CONFIG/live-COST/COST尾部/MID_FEEDBACK/PUBLIC_HISTORY/gpu-sched/logs/native动作
│   ├── anomalies.py     # 6 条确定性异常检测规则
│   ├── grouping.py      # 按 competition 归组与跨轮次排序对比
│   ├── cache.py         # (mtime_ns, size) 摘要缓存 + 后台/TTL 刷新（systemd、磁盘、Cockpit GPU）
│   └── server.py        # ThreadingHTTPServer：静态前端与 JSON REST API
├── web/
│   ├── index.html       # 单页入口（零外部 CDN）
│   ├── styles.css       # 明暗自适应高密度科研看板样式
│   └── js/
│       ├── main.js      # 路由（hash）、全局轮询调度与顶栏状态
│       ├── api.js       # Fetch 封装与错误处理
│       ├── format.js    # 时间、分数、百分比、状态标签与 XSS 安全转义
│       ├── charts.js    # 轻量内联 SVG 折线图（单实验演进 / 跨轮次对比）
│       ├── overview.js  # 视图 1：运行总览 + 异常横幅 + 筛选列表
│       ├── detail.js    # 视图 2：单实验深度下钻 + 日志查看器
│       └── compare.js   # 视图 3：同赛题多轮次演进对比
├── tests/
│   ├── test_parser.py
│   ├── test_anomalies.py
│   ├── test_discovery_and_grouping.py
│   └── test_server_api.py
├── run_server.py        # CLI / systemd 启动入口
├── systemd/
│   └── rsi-experiment-board.service
└── docs/superpowers/specs/
    └── 2026-11-24-rsi-experiment-board-design.md
```

**数据流向**：
1. 浏览器定时轮询（默认 10s，后台标签页自动暂停）请求 `GET /api/overview` / `GET /api/runs/{run_id}` / `GET /api/compare`。
2. `BoardStateStore`（`cache.py`）先查 TTL 缓存的 `discovery` 结果（systemd 列表 TTL=5s、磁盘目录列表 TTL=15s），再对每个实验检查关键文件的 `(mtime_ns, size)`：
   - 签名未变直接复用内存摘要对象；
   - 签名变化时调用 `parser.parse_run_summary()` 重算并更新缓存；若遇实验并发写入导致 JSON 解析失败，保留上一份有效摘要并附加 `parse_warning`（首次即损坏则返回降级占位条目）。
3. 异常检测（`anomalies.py`）在每次摘要返回前基于当前墙钟时间即时计算（确保 `STALLED` 和 `DEADLINE_NO_GAIN` 随时间推移准确触发，即使文件没有新写入）。
4. 单实验详情（`GET /api/runs/{run_id}`）与日志（`GET /api/runs/{run_id}/logs`）按需读取对应 `run_dir` 的完整 `STATE.json`、各 task 的 `native/<task>/events.jsonl` 尾部、`director/*/DECISION.json`、以及指定日志文件尾部，不在全局总览阶段全量加载。

---

## 3. 双源自动发现（`discovery.py`）

### 3.1 源 1：本机 `systemd --user` 服务
1. 执行 `systemctl --user list-units --type=service --all --no-pager --plain --no-legend`。
2. 过滤规则：保留 unit 名称包含 `rsi` 的服务，排除临时单卡训练单元（`rsi-3lc-*`）和基础设施服务（无对应 Director `run/` 目录时自然跳过）。
3. 批量调用 `systemctl --user show <units...> --property=Id,Description,ActiveState,SubState,MainPID,WorkingDirectory,ExecStart,ActiveEnterTimestamp,InactiveEnterTimestamp`。
4. 定位 `run_dir`：
   - 优先检查 `<WorkingDirectory>/run/STATE.json` 或 `<WorkingDirectory>/run/CONFIG.json`；
   - 若无，尝试从 `ExecStart` 参数中提取指向已存在目录的路径，检查其 `<dir>/run/STATE.json` 或 `<dir>/STATE.json`。
5. 命中即生成一条带实时 systemd 元信息（`unit_name`、`description`、`active_state`、`sub_state`、`main_pid`、`active_enter_ts`）的记录。该机制保证未来即便在 `/mnt/disk2` 或任意新路径启动实验，只要通过 `systemd --user` 运行就能零配置自动发现。

### 3.2 源 2：磁盘根目录扫描
1. 默认根目录列表 `RSI_BOARD_ROOTS=/mnt/disk3/zengzhitao`（逗号分隔支持追加多个根目录）。
2. 扫描每个根目录下名称匹配 `rsi-*` 的顶层目录，向下遍历深度 ≤ 3（使用 `os.scandir` 手动控深，避免进入海量工作区目录拖慢扫描），跳过子目录名在排除集合中的分支：
   `{"native", "live", "workspaces", "gpu-runtime", "gpu-evidence", "probe", "smoke-runs", "candidates", "evaluations", "inputs", "pythonpath", ".git", "__pycache__", "node_modules"}`。
3. 当目录内同时存在 `STATE.json` 和 `CONFIG.json`（或目录名为 `run` 且含 `STATE.json`）时登记为候选实验。

### 3.3 主键合并与稳定 `run_id`
- 使用 `os.path.realpath(run_dir)` 去重合并双源（同时存在时附带 systemd 状态）。
- `run_id` 采用可读且 URL 安全的短标识：`<batch>--<name>`（若路径不满足两级结构或发生冲突，则附加 6 位路径短后缀）；同时 `BoardStateStore` 维护 `run_id -> run_dir` 内存索引，绝不接受客户端传入任意文件系统路径。

---

## 4. 只读数据解析与性能优化（`parser.py` & `cache.py`）

### 4.1 关键输入文件与读取策略

| 文件 | 典型大小 | 读取时机 | 提取字段 |
| --- | --- | --- | --- |
| `<run>/CONFIG.json` | 4–12 KB | 摘要 & 详情 | `condition`, `u_enabled`, `model`, `director_model`, `executor_tiers`, `selection.{metric,mode}`, `budget.{deadline_epoch,gpu_seconds}`, `started_epoch`, `inputs.{p_version,m_version}`, `mid_submissions.{enabled,competition,feedback_path,mid_cap}` |
| `<run>/STATE.json` | 50–450 KB | 摘要（mtime缓存）& 详情 | `status`, `phase`, `revision`, `director_invocations`, `director`, `tasks`, `candidates`, `decisions`, `director_history`, `mid_quota` |
| `<run>/live/COST.json` | ~1.2 KB | 摘要 & 详情 | `spent.{model_requests,input_tokens,output_tokens,cost_usd}`, `gpu_job_wall.{limit_seconds,charged_seconds,reserved_seconds}`, `remaining.seconds`, `research_deadline_epoch` |
| `<run>/COST.json` | 2–34 MB | **仅尾部 256 KB 切片**（运行中摘要 & 单实验详情） | 近期模型请求列表与 `http_status` / 错误统计；若 `live/COST.json` 缺失则读头部 8 KB 提取顶层统计字段，**绝不全量加载 34 MB JSON** |
| `<run>/live/MID_FEEDBACK.json` & 外部 `PUBLIC_HISTORY.json` | 1–20 KB | 摘要 & 详情 | `items[]`（`task_id`, `candidate`, `phase`, `submission_ref`, `public_score`, `submission_status`, `updated_epoch`）、`used_mid`/`max_mid`、`quota.{daily_limit,used_today,remaining_today}` |
| `<exp>/SERVICE_ENV.json` & `gpu-sched.json` | 2–10 KB | 摘要 & 详情 | `RSI_GPU_REMOTE_LABEL`, `RSI_GPU_ALLOWED_INDICES`, `RSI_GPU_REMOTE_POOLS`, 当前 `reservations` |
| `<run>/native/<task>/[round-*/]events.jsonl` | 10 KB–5 MB | 摘要阶段仅对运行中任务做 `stat()` 更新 `last_activity_epoch`；**内容尾部 64 KB 仅在单实验详情读取** | 提取每个 Executor 最近一次工具调用/文本输出/报错（如 `429 Too Many Requests`）作为「当前最新动作」 |
| `<run>/events.jsonl` & `<exp>/director.{stderr,stdout}.log` | 可大 | **仅日志接口**（尾部按行/字节截断） | 返回最近 `tail` 行（默认 120，上限 500） |

> **敏感字段脱敏**：读取 `SERVICE_ENV.json` 时**只白名单提取** `RSI_GPU_REMOTE_LABEL`、`RSI_GPU_ALLOWED_INDICES`、`RSI_GPU_REMOTE_POOLS`（仅保留 host 标签与 indices，去除用户名/路径以外的无关字段），绝不读取或透传任何 `API_KEY`、`TOKEN`、`PROXY` 凭据。

### 4.2 核心派生口径
1. **有效状态（`effective_status`）**：
   - 若 `STATE.status == "running"` 且绑定了 systemd unit 且 `active_state == "active"`：视为主控存活（即使 Director 当前处于轮次间空闲 `director.status == "completed"`），若 `phase == "closeout"` 则为 `closeout`，否则 `running`。
   - 若 `STATE.status == "running"` 但绑定 systemd unit 已非 `active`（或未绑定 systemd unit），再只读探测 `director.pid`、运行中任务的 `tasks[].pid`（`os.kill(pid, 0)`）以及最近 120 秒是否有新写入；若均已无存活迹象，则标记为 `crashed`（高危异常）。
   - 否则沿用 `STATE.status`（`completed` / `failed` / `unknown`）。
2. **赛题名称归一（`competition`）**：
   - 优先级：`CONFIG.mid_submissions.competition` → `CONFIG.task.competition` → 从 `name` 按已知前缀映射（如 `ob_*` → `obscura`、`climx*` → `climx-main-track`、`eeg*` → `low-cost-motor-imagery-decoding-for-rehab-cross-subject`、`gemma4*` → `gemma-4-developer-agent`、`memecoins*` → `memecoins-pump-or-dump`、`smart_buildings*` → `neurips-2026-smart-buildings`、`sc_*`/`sharechat*` → `sharechat`、`santa*` → `santa-2026`、`quantum*` → `quantum`）→ 兜底取实验目录首段。
3. **成绩提取与最优比较**：
   - 按 `selection.mode`（`min` 越小越好，`max` 越大越好）统一比较所有 `evaluation.results.valid == True` 且指标值为有限浮点数的候选；
   - 基线分 `baseline_score` 取 `source == "host_qualified_startpoint"` 或 `family == "baseline"` 的首个有效候选；
   - 同时计算 `best_local_score`（全部有效候选最优）、`best_deliverable_score`（额外满足 `delivery_validation.valid == True` 的最优）和 `delta_vs_baseline`（正值始终表示相对基线改进方向，UI 同时标注绝对值与改进标记）；
   - 候选时间戳链：`return.saved_epoch` → `return.host_evaluation`（`RECEIPT.json`）文件 `mtime` → 匹配 `events.jsonl` 中对应 `return` 事件的 `epoch` → 若均缺失则按候选顺序编号。
4. **公榜成绩来源**：
   - 合并 `<run>/live/MID_FEEDBACK.json` 与 `CONFIG.mid_submissions.feedback_path`（外部回分服务写入的 `PUBLIC_HISTORY.json`，若存在且可读），按 `submission_ref` 去重；按 `selection.mode` 取最优已出分 `best_public_score`。
5. **可选 Cockpit GPU 实时补充**：
   - 后台/TTL=15s 通过 `urllib.request.build_opener(ProxyHandler({}))` 直连 `http://172.28.4.16:4016/api/simple/machines`（超时 1.5s），按 `(host_label, gpu_index)` 匹配显存占用与利用率补充到实验的 `gpu_binding` 与顶部集群栏；若 Cockpit 不可达或超时，静默返回 `cockpit_gpu_available: false`，不影响核心看板。

---

## 5. 异常检测规则（`anomalies.py`）

每次读取总览或详情时即时评估以下 6 条规则，输出结构化告警列表 `[{code, severity, title, detail}]`（`severity ∈ {"critical", "warning"}`）：

| `code` | `severity` | 触发条件（精确判定） |
| --- | --- | --- |
| `SERVICE_DEAD` | `critical` | `effective_status == "crashed"`（`STATE.status == "running"` 但 systemd 非 active 且本地 Director/Task PID 均已退出） |
| `RUN_FAILED` | `critical` | `STATE.status == "failed"` 或绑定 systemd unit 的 `active_state == "failed"` |
| `STALLED` | `critical` | `effective_status ∈ {"running", "closeout"}` 且 `now - last_activity_epoch > stall_threshold_seconds`（默认 1200s / 20 分钟；`last_activity_epoch` 取 `STATE.json`、`events.jsonl`、`live/COST.json`、活跃 task 的 `native/<task>/events.jsonl` 与 `director.stderr.log` 的最大 mtime） |
| `HTTP_ERRORS` | `warning` | `effective_status ∈ {"running", "closeout"}` 且从 `COST.json` 尾部解析的最近 30 条已完成请求中，存在 `>= 3` 条 `http_status >= 400`（如 429/5xx）或最近 1 条已完成请求即报错 |
| `DEADLINE_NO_GAIN` | `warning` | `effective_status ∈ {"running", "closeout"}`、存在 `deadline_epoch`、剩余时间 `< 2700s`（45 分钟），且尚无任何满足 `delivery_validation.valid == True` 且优于 `baseline_score` 的非基线候选 |
| `ALL_TASKS_BLOCKED` | `warning` | `effective_status == "running"` 且 `phase == "research"`、已有 `>= 2` 条非基线任务、其中无 `running`/`pending`/`completed` 任务且全部为 `blocked`/`failed` |

---

## 6. 同赛题多轮次分组对比（`grouping.py`）

1. 将所有已发现实验按归一化后的 `competition` 分组。
2. 组内按 `started_epoch`（缺失时用 `last_activity_epoch`）升序排列，形成自然演进链（如 `ob_v3_final` → `ob_r2_u005` → `ob_r3_paradigm` → `ob_r4_u007`）。
3. 每组聚合：
   - 赛题名、主指标名与方向（`metric_name`, `metric_mode`）、在跑数、历史总轮次数；
   - 跨轮次全局最优本地分（及对应 `run_id`）与全局最优公榜分（及对应 `run_id`）；
   - 每轮对比行：`run_id`、`name`、`batch`、`effective_status`、`started_epoch`、`elapsed_seconds`、`p_version`、`m_version`、`u_enabled`、`baseline_score`、`best_local_score`、`best_deliverable_score`、`best_public_score`、`cost_usd`、`model_requests`、`anomalies_count`。
4. 组间排序：有正在运行实验的赛题优先置顶，其次按组内最新活跃时间倒序。

---

## 7. HTTP API 契约（`server.py`）

全部只读 `GET`，响应 `application/json; charset=utf-8`（静态资源由 `/web/` 根路径提供，`Cache-Control: no-cache`）：

| 路径 | 查询参数 | 返回核心结构 |
| --- | --- | --- |
| `GET /api/health` | 无 | `{ok, generated_at, run_count, active_count, cockpit_gpu_available}` |
| `GET /api/overview` | `window=7d\|30d\|all`（默认 `7d`） | `{generated_at, summary: {active_count, critical_count, warning_count, total_discovered, visible_count, active_requests, active_cost_usd, gpu_allocations}, alerts: [...], runs: [...], gpu_machines: [...]}`（`runs` 始终包含所有活跃/高危实验，加上命中时间窗的历史实验，按「活跃优先 → 高危优先 → 最近活跃倒序」排列） |
| `GET /api/runs/{run_id}` | 无 | `{generated_at, run: <完整摘要>, config_meta: {...}, tasks: [...], candidates: [...], score_series: [...], public_submissions: [...], decisions: [...], recent_http_errors: [...], available_logs: [...]}` |
| `GET /api/runs/{run_id}/logs` | `source=events\|stderr\|stdout`（默认 `events`），`tail=120`（上限 `500`） | `{run_id, source, path_label, total_bytes, lines: [...]}` |
| `GET /api/compare` | `window=all\|30d\|7d`（默认 `all`） | `{generated_at, competitions: [{competition, metric_name, metric_mode, active_count, best_local, best_public, runs: [...]}]}` |

**错误处理**：
- 未知 `run_id` 返回 `404 {"error": "run_not_found"}`；
- 非法 `source` 返回 `400 {"error": "invalid_log_source"}`；
- 静态资源路径严格用 `Path.resolve()` 校验位于 `web/` 目录内，防止目录穿越。

---

## 8. 前端三视图与交互设计（`web/`）

采用高信息密度深/浅自适应科研仪表盘风格（默认跟随系统配色，顶栏提供亮/暗切换），无任何外部 CDN 请求：

1. **固定顶栏**：
   - 应用标题 + 3 个主视图切换 Tab（`实时总览`、`多轮对比`、以及进入某实验后显示的 `实验详情`）；
   - 全局统计胶囊（在跑数、高危/告警数、占用 GPU 摘要、在跑总请求/费用）；
   - 自动刷新倒计时（10s 周期，`document.visibilityState === "hidden"` 自动暂停，切回立即刷新）+ 手动刷新按钮。
2. **视图 1：实时运行总览（`#/`）**：
   - **异常横幅**：按红/黄分组列出当前全部异常条目，点击直达对应实验详情；
   - **在跑实验网格**：展示所有 `running / closeout / crashed` 实验的高密度卡片——含状态徽章、赛题与轮次名、`P/M` 版本与 `u_enabled` 标识、时间/GPU 预算进度条、基线 → 最优本地分（标出 `Δ` 与 `delivery_valid`）、公榜分与 mid 额度、Executor 状态统计（运行/完成/阻塞）、GPU 槽位（附可选实时显存/利用率）及最近活跃距今时间；
   - **近期/历史实验表**：支持时间窗切换（`7 天` / `30 天` / `全部`）、按赛题/状态过滤与关键字搜索。
3. **视图 2：单实验深度下钻（`#/run/<run_id>`）**：
   - 顶区：返回按钮、完整状态/元信息条、异常提示条、预算与费用进度；
   - 图表区（内联 SVG）：
     - 左图：本地分演进图（全部有效候选散点 + 历史最优阶梯包络线 + 基线水平虚线，实心点=`delivery_valid`，空心点=未过交付校验）；
     - 右图（若有公榜提交）：公榜分独立时序图与 mid 额度条（与本地分严格分图）；
   - Executor 任务线卡片/表：按 `running → pending → blocked → failed → completed` 排序，展示 `task_id`、`family`、`tier`、`deanchor`、本地分、`reason_code` 及最新动作/报错摘要；
   - 候选与公榜表：支持仅看 `delivery_valid` 筛选，显示父本谱系与主要子指标；
   - Director 决策时间线（按倒序可折叠展示每轮 `action`、`reason`、派发任务）+ 日志尾行面板（Tab 切换 `events.jsonl` / `stderr` / `stdout`，独立刷新按钮）。
4. **视图 3：同赛题多轮次演进对比（`#/compare`）**：
   - 每个赛题一张可折叠大卡片，显示该题当前在跑数、历史最优本地分与最优公榜分；
   - 卡片内左侧为跨轮次最优分 SVG 折线图（若同时有公榜分则提供独立双小图，绝不混轴），右侧为多轮横向对比表（点击任意轮次跳入 `#/run/<run_id>`）。

---

## 9. 部署与运维配置

- **运行环境**：`/usr/bin/python3`（3.10.12），不依赖 conda 或 `.venv`。
- **服务配置**：`systemd/rsi-experiment-board.service` 安装至 `~/.config/systemd/user/rsi-experiment-board.service`：
  - `ExecStart=/usr/bin/python3 /mnt/disk1/zengzhitao/rsi-lab/experiment-board/run_server.py`
  - `Restart=always`、`RestartSec=3`
  - 环境变量默认值：`RSI_BOARD_HOST=0.0.0.0`、`RSI_BOARD_PORT=24020`、`RSI_BOARD_ROOTS=/mnt/disk3/zengzhitao`、`RSI_BOARD_COCKPIT_URL=http://172.28.4.16:4016`
- **访问入口**：
  - 内网：`http://172.28.4.16:24020`
  - Mac Tailnet：`http://100.97.229.70:24020`

---

## 10. 测试与验收方案

1. **单元测试（合成 fixture，完全离线确定性）**：
   - `test_parser.py`：验证 `STATE/CONFIG/live-COST/MID_FEEDBACK/PUBLIC_HISTORY/SERVICE_ENV` 解析、`min/max` 方向最优分与 `delivery_valid` 区分、34MB 级别大 `COST.json` 尾部切片解析性能与 HTTP 错误提取、半写入损坏 JSON 容错、敏感环境变量过滤（绝不泄露 key/token）。
   - `test_anomalies.py`：逐条验证 6 条异常规则的正例触发与反例不误报。
   - `test_discovery_and_grouping.py`：验证双源合并去重、噪声目录过滤、赛题归组与多轮时间排序。
2. **HTTP API 集成测试**：
   - `test_server_api.py`：在随机本地端口启动真实 `ThreadingHTTPServer`，验证 `/api/health`、`/api/overview`、`/api/runs/{id}`、`/api/runs/{id}/logs`、`/api/compare` 的 HTTP 状态码、数据结构、404 处理以及静态资源路径穿越拦截。
3. **真实环境只读验收**：
   - 针对真实 `/mnt/disk3/zengzhitao/rsi-*` 与当前活跃 `rsi-v3-*` 服务启动服务并实测：
     - 全部当前在跑实验自动检出、200+ 历史实验加载延迟 < 500ms（热缓存 < 50ms）；
     - 启用 `rsi-experiment-board.service` 并确认 `172.28.4.16:24020` 与 `100.97.229.70:24020` 均可正常响应页面与 JSON API。
