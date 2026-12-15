# Gen 1 只读历史归档与安全切换指引

## 1. 旧 `rsi-gen1-archive-v1` 摘要快照缺口与完整归档承载

旧摘要快照（未带 `details_dir`）仅含 `runs[]` 摘要与 `discovered[]` 路径指针，详情/日志/研究报告/实验明细仍需回退读原件。完整归档（`archive_mode="complete"`）在同级 `<stem>_details/<run>.json` 懒读承载：

| 消费端点 | 仍需的原始文件 | 完整归档懒读字段 |
| --- | --- | --- |
| `/api/run`、`/api/runs/<id>` | `CONFIG.json`、`STATE.json`、`COST.json`、`live/MID_FEEDBACK.json`、`control/MID_LEDGER.json`、`live/board/BOARD.md`、`inputs/GOAL.md`、`director/*/DECISION.json`、`evaluations/*/RECEIPT.json`、`native/<task>/*/events.jsonl`、`events.jsonl` | `detail` |
| `/api/run/logs`、`/api/runs/<id>/logs` | `events.jsonl`、`director.stderr.log`、`director.stdout.log` | `logs.{events,stderr,stdout}`（末 500 行） |
| `/api/run/research` | `live/research/*.md` | `research_reports_content[filename]` |
| `/api/experiments/detail` | `STATE.json`、`evaluations/*/{RECEIPT,ERROR}.json`、`control/MID_LEDGER.json` | `legacy_records`（请求时动态核对平台 `confirmed`） |

## 2. 已退出扫描路径与仍存兼容消费者

- **已退出常规实时扫描（加载有效归档后零执行）**：`BoardStateStore._refresh_discovery_locked`（`discover_systemd_runs`/`discover_disk_runs`）、`_build_all_summaries`（`compute_summary_signature`/`parse_run_summary`）、`get_run_detail`/`get_run_logs`/`get_run_research_report`、`experiments.py` 独立 `_runs`/`_phase` 与 `experiment_records.legacy` 原始目录扫描。
- **显式保留最小兼容**：归档未配置/缺失/损坏或单轮详情缺损时，通过 `gen1_archive.status` 与 `warnings` 明确告警并保留最小按需回退，绝不静默丢史；跨模块消费者 `board/benchmarks.py`（`_scan_owned`/`scan_submitted_bundle_fingerprints`）、`board/mlebench.py`（`_scan_held_trials`/`_read_batch_handoff_snippet`）和 `board/summaries.py`（`run_dir_map`）仍保留现有只读接口。

## 3. 离线导出、核验与安全切换（先写隔离新路径，严禁直接覆盖在线归档）

> 警告：严禁将 `--output` 直接指向当前线上正在消费的 `gen1_runs_snapshot.json`；必须先导出到独立隔离目录核验通过后再切换。全过程对历史原件严格只读。

```bash
STAGE_DIR="/tmp/gen1-archive-staging-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$STAGE_DIR" && chmod 700 "$STAGE_DIR"

# 1. 导出到隔离新路径（索引 + 同级 gen1_runs_snapshot_details/）
PYTHONPATH=. python3 -m board.gen1_archive export \
  --roots /mnt/disk3/zengzhitao,/mnt/zt/disk4 \
  --output "$STAGE_DIR/gen1_runs_snapshot.json" \
  --no-systemd

# 2. 离线完整性与实盘对照核验（退出码 0 且 cutover_ready=true 才可进入切换）
PYTHONPATH=. python3 -m board.gen1_archive verify \
  --archive "$STAGE_DIR/gen1_runs_snapshot.json" \
  --roots /mnt/disk3/zengzhitao,/mnt/zt/disk4 \
  --compare-live \
  --no-systemd
```

## 4. 切换条件与回滚

1. **切换条件**：`verify --compare-live` 退出码 `0`（`status=="complete"`、`corrupt_detail_run_ids==[]`、`missing_detail_run_ids==[]`、`live_comparison.missing_in_archive==[]`），且隔离端口看板核对 `gen1_archive.status=="complete"`、`live_scan_compat==false`、各端点列表/详情/日志/研究报告与直连原目录一致后，再将隔离产物发布到新版本目录并切换 `RSI_BOARD_GEN1_ARCHIVE_PATH`。
2. **回滚**：原历史目录始终未改动；出现异常时将 `RSI_BOARD_GEN1_ARCHIVE_PATH` 切回旧归档路径或设为 `live` 并按常规运维流程重启即可。
