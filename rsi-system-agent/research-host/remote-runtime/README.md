# 远端执行部署

本目录包含远端 GPU 作业程序 `gpu52_job.py`、文件系统/网络隔离程序 `namespace.py`，以及原生 Codex 登录态调用程序 `native_codex.py`。文件名中的旧设备代号属于保留的调用接口；实际机器、扫描池、设备和资源由部署配置决定。

## GPU 执行端

将 `gpu52_job.py`、`namespace.py` 放在本次获准的独立执行目录，`RSI_REMOTE_BASE` 指向该目录。其下需要：

- `python/bin/python3.12`：实际可用的解释器环境。
- `mounts.json`：按 [mounts.example.json](mounts.example.json) 配置只读依赖映射。Python 真实前缀、解释器链接使用的路径和训练环境都必须可见。
- `data/`、`workspaces/`、`jobs/`：本地运行数据；源码不会提供现成比赛数据或任务记录。
- 可用的用户 systemd、Linux 用户 namespace、CUDA 驱动、`nvidia-smi`、SSH；独立文件系统传输还需 rsync。

宿主的 [config.example.sh](../config.example.sh) 配置 `RSI_GPU_REMOTE_HOST`、`RSI_REMOTE_LOCAL_BASE`、`RSI_REMOTE_BASE`。`RSI_GPU_REMOTE_LABEL` 设置实际设备池名称；`RSI_GPU_SCAN_HOSTS` 和 `RSI_GPU_ALLOWED_INDICES` 限制可扫描资源。SSH 传输账号与运行账号不同时，用 `RSI_GPU_LOGIN_USER` 指定登录用户，执行端通过该用户的登录 shell 运行；其用户 systemd 必须可用。

共享存储使用 `RSI_GPU_SHARED_WORKSPACE=1`，要求工作区在两端的绝对路径完全相同；此时不重复 rsync 相同文件。路径不同的常规传输部署，通过 `RSI_GPU_LOCAL_DATA_PREFIX` 和 `RSI_GPU_REMOTE_DATA_PREFIX` 显式映射数据前缀，工具不猜测个人挂载目录。

`control/JOB.json` 可绑定 `cpu_threads`（也接受已有 `threads`）、`memory_gib`、`cpu_slot` 和 `resource_owner`。同一研究任务的训练与交付使用相同 `resource_owner`，共同占用注册资源；排队不增加原时长。没有任务资源覆盖时，执行端使用 `RSI_GPU_WORKER_MEMORY_GIB`、`RSI_GPU_WORKER_THREADS`、`RSI_GPU_SHELL_MEMORY_GIB` 的部署值，默认分别为 200 GiB、16 线程和 60 GiB。它们不是比赛配额。

请求和日志保留 job ID、原 deadline、归属单元、真实 GPU 及用量。状态/停止操作仅针对本部署创建的任务。

## 原生 Codex 登录态

`native_codex.py` 是单个有界回合的执行程序，不是固定批次调度器。运行前，在实际训练/研究用户的登录 shell 中确认完整 Codex 安装和已有登录态。必须使用完整发行目录，包含 `codex`、`codex-exec-server` 和 `codex-code-mode-host`；只复制一个可执行文件不足以保证工具可用。

调用者提供 JSON 配置文件，至少包含：

| 字段 | 内容 |
| --- | --- |
| `workspace`、`evidence` | 已准备的工作区、本次新的回合证据目录 |
| `state_root` | 当前用户可读写的私有原生状态根；不放入共享数据或 Git。省略时为 `~/.local/share/rsi-native-codex` |
| `codex_binary`、`python`、`common_runtime` | 实际完整客户端路径、执行隔离程序的 Python、只读软件根 |
| `deadline_epoch`、`threads`、`memory_gib`、`cpu_slot` | 本任务原截止和资源，恢复不得重置 |
| `prompt`、`resume`、`session` | 本轮输入；恢复时使用原会话 ID |
| `routes.codex`、`routes.public` | 两条已部署 HTTP 代理的 `[host, port]`，分别用于原生模型与公共下载 |
| `host_label` | 实际机器的显示名称，缺省为 `remote` |

从该用户的登录 shell 执行：

```bash
python3 /absolute/remote-runtime/native_codex.py /private/native-turn.json
```

认证链接到该用户已有的 `~/.codex/auth.json`，不复制令牌、不加载其旧会话或全局研究记忆。模型固定为 `gpt-6-astra/high`。同一任务的 `state_root` 必须在恢复时保持不变。

工作区需要先提供冻结方法、官方数据、软件启动器与工具请求协议。原生 MCP 可用时配置同一 stdio 工具；未出现原生 MCP 工具时，可调用工作区 `artifacts/host_tool.py` 使用同一宿主事实服务。身份、命令能力和数据读取应在实际机器上核对，配置文件本身不是接通证明。

源码中的执行目录、挂载和代理均由调用者提供；本仓库不包含账号、已认证配置、模型、数据、实验批次或原始轨迹。
