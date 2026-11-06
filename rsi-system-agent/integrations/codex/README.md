# 可选的原生 Codex 对比执行

[native_codex.py](native_codex.py) 与 [namespace.py](namespace.py) 保存当前登录态模型对比使用的单回合执行能力：在指定用户下运行完整原生 Codex 安装、绑定原截止和资源、保存真实 thread ID，恢复使用原 thread。它是独立单回合对照助手。CC 主线仍由 rsi-agent 负责；本助手需要已准备工作区，不提供同协议的引擎描述、任务准备或正式提交。整体定位见[系统架构](../../docs/design.md)。

运行环境需要 Linux 用户 namespace、systemd user service、完整 Codex release、已登录账号及准备好的工作区。程序不复制登录凭据或其他会话，私有任务 home 的 auth 引用原机器存储；资源、数据、只读依赖与网络路由由本次 spec 明确提供。此辅助程序当前选择 `gpt-6-astra` / high，用于已授权的模型对比。

```bash
python native_codex.py /absolute/private-spec.json
```

spec 必需字段：workspace、evidence（新的本回合目录）、deadline_epoch、python、codex_binary、common_runtime、threads、cpu_slot、memory_gib、prompt，以及 routes 中 codex/public 两条本机代理地址数组。恢复另传 resume=true 与 session；state_root、slice_name、host_label 可显式指定。路径必须指向部署方自己的账号和已批准资源，spec 与原生记录不进入 Git。

工作区预备 `.venv/bin`、control、.agents、data；现有 MCP 工具使用 artifacts/python 和 artifacts/mcp-search/server.py。此辅助程序不准备这些材料，也不自动部署工具或注册预算。外层应核对 RESULT.json、原生事件、会话与剩余额度；completed 只代表本回合完成，不代表候选有效或 Kaggle 得分。完整机器、账号、资源和正式交付需各自验收。
