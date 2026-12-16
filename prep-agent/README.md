# Prep-Agent (`prep-agent`)

面向任意 Kaggle 赛题的通用赛前开场备料与客观调研模块（对称于 `e-agent/` 与 `u-rsi-agent/`）：零新引擎、零硬编码 Workflow、零单题特例，将“赛前确定性情报抓取 + 隔离只读外部调研 + Rule 0 安全门禁”收拢为可复用 5 件套。

## 分工边界

- **`Prep-Agent`（本仓）**：赛前只读拉取 Kaggle 实时公榜、讨论区全量主帖/回复与公开 Notebook（自动发现关联独立 Dataset 下代码），并在 0-GPU 断网隔离箱内汇总纯客观赛题底稿与公开研究线索，**严禁**替 `Solver` 选型或下达策略指挥。
- **`E-Agent`**：独立建尺、锁箱验真与开奖前防泄漏评审（与本仓严格物理隔离）。
- **`Solver` (`rsi-system-agent`)**：赛中自主探索、实验与交付。
- **`U-RSI` (`u-rsi-agent`)**：跨题终局复盘与系统层自演进。

## 文件清单

- [`fetch_kaggle_intel.py`](fetch_kaggle_intel.py)：纯标准库只读 Kaggle API 抓取工具，自动识别并合并竞赛关联独立 Dataset 下的公开 Notebook，产出公榜快照、讨论区归档、公开源码、离线检索脚本 `lookup.py` 与 SHA-256 `FETCH_MANIFEST.json`。
- [`SKILL.md`](SKILL.md)：极薄中文开场调研技能（Rule 0 零策略指挥，无固定流水线）。
- [`guard.py`](guard.py)：纯 Python 3.10+ 标准库 Fail-Closed 门禁，检查产物完备性、零凭据泄露、零锁箱/盲测真值污染、零 Kaggle 提交记录与 Rule 0 策略指挥。
- [`prep_run.py`](prep_run.py)：极薄同源启动器，直接复用 `rsi-system-agent/integrations/ouroboros_core`（`Docker`、`gen2-dev:full`、`pi-1.10.0`、`ModelRelay`、`DeepResearchManager`、`ReadOnlyAdvisor`、`telemetry_export`），支持 `--fetch-only`、`--preflight-only`、`--turn0-smoke` 与正式启动并在退出后自动跑 `guard.py`。
- [`tests/test_prep_agent.py`](tests/test_prep_agent.py)：全离线 `pytest` 单测套件。

## 常用命令

```bash
# 1. 单独执行确定性只读 Kaggle 情报抓取（走 17891 代理）
python3 fetch_kaggle_intel.py \
  --slug <competition-slug> \
  --out /path/to/fetched \
  --owned-receipts-dir /mnt/zt/disk4/owned-submission-receipts

# 2. 离线检索已抓取情报
python3 /path/to/fetched/public_intel/lookup.py summary
python3 /path/to/fetched/public_intel/lookup.py search <keyword>
python3 /path/to/fetched/public_intel/lookup.py topic <topic_id>
python3 /path/to/fetched/public_intel/lookup.py notebook <owner/slug>

# 3. 零消耗预检（校验镜像、Pi 1.10.0、宿主机服务与硬隔离边界）
python3 prep_run.py \
  --slug <competition-slug> \
  --run-dir /path/to/prep_run \
  --skip-fetch --fetched-dir /path/to/fetched \
  --preflight-only

# 4. 校验 prep_out 产物（通过返回 0，阻断返回 1）
python3 guard.py --prep-dir /path/to/prep_run/work/prep_out --fetch-dir /path/to/fetched --json

# 5. 运行全量离线单测
pytest -q tests
```

## 安全与隔离红线

- **0 GPU / `NetworkMode=none`**：容器不挂 GPU、不挂 `egress.sock`，全部外部调研仅经宿主机 Unix Socket 代理。
- **零凭据进容器**：Kaggle 凭据、Search/DR/Advisor 密钥仅在 Host 侧读取，严禁挂载、打印或落盘明文。
- **`platform=false` / `submission=false` / `eval=disabled`**：阻断任何 Kaggle 提交、评测锁箱访问或资产下载请求（`rsi asset search` 仅只读查目录）。
- **Rule 0**：通用层零单题硬编码，所有输出纯客观事实与出处溯源，`guard.py` Fail-Closed 拦截策略指挥。
