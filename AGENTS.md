# RSI Lab 实盘边界

本工作区承载 Kaggle Gen 2 实盘与配套工具。Darvin 服务交付和离线科研分别归独立仓管理。改代码前先读所属仓的 `AGENTS.md`、`HOST_CONTRACT.md`、`MODULE_MAP.md`（以仓内实际存在为准），并核对 Git 状态。

## 现役模块

- [rsi-system-agent](rsi-system-agent/) 维护 Gen 2 底座与 [Kaggle 执行入口](rsi-system-agent/scripts/gen2_run.py)。
- [experiment-board](experiment-board/) 提供启动、预检与运行看板，监听 `127.0.0.1:24020`，由 `rsi-experiment-board.service` 提供服务。
- [trajectory-ops](trajectory-ops/) 负责轨迹沉淀、U-Local 与 `trajectory-housekeeper.timer`。
- [e-agent](e-agent/) 独立建尺、验证评测与交付契约。
- [kaggle_delivery](rsi-system-agent/integrations/kaggle_delivery/) 内置 Kaggle 评测与提交交付核心（`rsi_ml`，替代已退役的 `rsi-research-host`）。
- [u-rsi-agent](u-rsi-agent/) 负责跨题系统自演进诊断与 `guard.py` 安全门禁。

保持工作区根目录干净，禁止散建脚本、平铺临时目录或复制整仓衍生赛题。仓内历史归 [`_archive_legacy/`](_archive_legacy/)。

## 存储、环境与凭据

- 共享产物放 `/mnt/zt/disk4/`。新赛题统一按 `/mnt/zt/disk4/competitions/<slug>/` 归档立项，历史归 `/mnt/zt/disk4/archives/`。`/mnt/disk3/` 只作旧档读取。
- 碎文件、私有状态与锁留本机盘。专项评测环境用 `/mnt/zt/local/runtimes/<name>`，四机统一路径，用 `uv` 和 lock 固定依赖。活跃仓各自只保留一个仓根 `.venv`。
- 凭据统一从 `~/.config/rsi-secrets/` 在 Host 侧读取。禁止将凭据文件挂进容器、提交或同步到 Mac。
- 经 Kaggle 实盘验证的候选 Skill 统一归口到本工作区预留的 `skills/`，与 Darvin 的 [`skills/`](../darvin-rsi/skills/) 对称维护。

## 发车与冻结

- 实盘统一从 24020 或 Runner 的 `--profile <json>` 启动，禁止手拼裸参数启动脚本。发车后以本轮 `RUN_MANIFEST.json` 和 Host 私有 `LAUNCH_POLICY.json` 核对真实容器挂载、模型路由、预算和提交权限。
- GPU16 的公网文件、权重和数据下载仅走 `http://127.0.0.1:17891`。脱离 Worker 的长跑或下载用 `systemd-run --user` 或 `tmux`，禁用 `nohup`、`setsid`。
- Kaggle 主号 `zhitaoz` 提交与全局引擎改动均须老板批准。AGY 禁止进入 Gen 2 实盘。默认零 `git push`。
- 禁止原地修改 `/mnt/zt/disk4/gen2-thin-releases/v0.1.{0,1,2,3,4}` 及 `/mnt/zt/disk4/runtimes/rsi-skills-2.0.{0,1,2}`。引用活跃源码树的任务运行期间冻结其 HEAD。2026-12-18 前禁止删除 `/mnt/disk0/zzt`。
