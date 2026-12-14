# 第二代研究 Harness 的 Host 运维组件

从源码或运行环境导入 `integrations.gen2_ops`。Gen2 Host 入口（`scripts/gen2_run.py` 与 `integrations/gen2_thin/host.py`）通过该包绑定当前任务、轮次、账号、输入输出目录和预算。控制目录、网关配置、已验证制品和审批锁由 Host 持有。

| 薄壳 / 运行调用点 | Host 现役模块与接口 | 绑定 |
| --- | --- | --- |
| 任务阻塞与恢复前 | `help_bridge.HelpBridge`（`request_help()`、`check_unblock()`、`validate_redaction()`） | run root、task ID、invocation |
| 资产搜索与轮内入库 | `asset_broker.AssetBroker`（`search()`、`request()`、`catalog_status()`） | 资产策略 `0600` 文件、共享资产目录、盲测交集校验 |
| Kaggle 额度与正式提交 | `kaggle_bridge.KaggleBridge`（`quota_status()`、`enqueue()`、`tick()`、`release_pending_upload()`）+ `kaggle_account` | 竞赛、Host 账号和凭据、审批目录、交付根目录 |
| 文献与公开检索工具 | `research_tools`、`academic`（构造/解析/去重/格式化） | Host 代理、研究模式预算与白名单 |
| 控制面、订阅鉴权与任务契约 | `control_plane`、`subscription_auth`、`kaggle_task`、`host_preflight` | GPU16 锚点、订阅凭据、任务合约与预检（公共原语单向复用 `gen2_thin`） |

## 求助与解封

将薄壳的运行根目录或旧比赛的 `<competition>/run` 显式传给构造器。Host 固定使用该根目录下的 `control/HELP_REQUESTS.jsonl` 和共用锁。任务和 invocation 内只有完整内容相同的阻塞复用已有单号。新阻塞会关闭旧单，人工解封与恢复使用当前单号。只有 `check_unblock()` 返回 `can_resume=true` 才恢复该请求。

```bash
/usr/bin/python3 -I -S scripts/check_help_requests.py --json /path/to/run
/usr/bin/python3 -I -S scripts/check_help_requests.py --json /path/to/competition-or-wave
```

## 四机 Docker 权限核查

在 GPU16 本机和另外三台机器的登录会话中，仅用 `id`、`getent group`、`stat` 和文件权限判断核查。2026-12-05 的四机探测均看到 `root:docker`、权限 `0660` 的 Docker socket。

| 主机 | `zengzhitao` 的已配置组 | 当前会话 | socket 读写 |
| --- | --- | --- | --- |
| GPU16 | 有 `docker` | 有 `docker` | 有 |
| GPU52 | 有 `docker` | 有 `docker` | 有 |
| GPU03 | 缺 `docker` | 缺 `docker` | 无 |
| GPU81 | 缺 `docker` | 缺 `docker` | 无 |

管理员可在 GPU03 和 GPU81 各执行一次以下命令，重新登录后运行 `id -nG` 核对 socket 读写权限。

```bash
sudo usermod -aG docker zengzhitao
```

## 资产检索与 Kaggle live 轮内交付

新轮由 `gen2_run.py --asset-policy /path/to/asset_policy.json` 或启动 Profile 的 `asset_policy` 字段绑定 GPU16 本地的策略文件。文件属主为运行用户，权限为 `0600`。运行目录放在共享 disk4。以下是下一轮 NTL 可独立绑定的类级策略，沿用任务已提供的盲测输入挂载。

```json
{
  "denied_licenses": [],
  "automatic": {
    "enabled": true,
    "classes": {
      "model": {"published_before": "2026-10-14T13:15:00Z"},
      "dataset": {
        "published_before": "2026-10-14T13:15:00Z",
        "blind": {
          "mount": "ntl-oot-blind",
          "file": "oot_18cls_v1_texts.parquet",
          "text_column": "text",
          "id_column": "id"
        }
      }
    }
  }
}
```

- Agent 用 `rsi asset search <query>` 选 GPU16 已缓存的资产，再用 `rsi asset request <id> --source https://huggingface.co/<org>/<repo>/tree/<commit>` 提供固定版本。数据集地址包含 `/datasets/`。Host 用匿名元数据和复制时的上游摘要验证实际字节，并保留版本清单中的许可与署名文件。`ready` 回执给出当轮可直接读取的 `/assets/<slot>`。缺少证据时回执给出补证原因。其他来源可由 Host 指定 `automatic.intake_manifest`，复用机主维护的私有入库回执。回执的 `assets` 字典以目录 ID 为键，记录 `path`、`source`、`version`、`published_at`、`license`、`public: true` 和 `files` 的相对路径、字节数 `size` 与上游摘要 `digest`。它可另带经核实的 `redistributable` 和 `kaggle_ref`。
- 默认单件 64 GiB、整轮 192 GiB、单个 Companion 1 GiB。`automatic` 可用 `max_asset_bytes`、`max_round_bytes`、`max_companion_bytes` 覆盖默认值。各类可进一步设单件、类内累计和 Companion 限额，整轮与单个 Companion 仍受对应总限额约束。数据集通过任务 Python 扫描支持的 Parquet、CSV、TSV、JSONL、JSON 或逐行文本，与盲文本及盲 ID 做精确交集。
- Type C 可附加 `--kaggle-ref <owner/model/framework/variation/version>` 或 `--kaggle-ref <owner/dataset/version>`。Host 核实公开版本的原件证据及所选测试号可见性。候选在 `kernel-metadata.json` 的 `rsi_asset_ids` 声明实际推理原件，原生引用同时写入相应 sources 字段。Companion 原件从 `RSI_MID_ASSET_ROOT/<slot>` 读取，`local_only` 原件限本地研究。候选可按现有 Companion 路径携带符合条款且在限额内的小衍生物。

## Kaggle 提交桥与待决解绑

`KaggleBridge` 负责 `MID` 与 `Final` 队列、审批回执校验（含主号 `zhitaoz` 强制审批与 `reserve_final` 终盘保留席位）、超时对账及 `FINAL_SELECTION_RECEIPT.json` 校验。

当 `submit` 超时进入待决状态（`phase="submit"` 且已有 `submission_message`）时，默认 `scripts/gen2_run.py --reconcile-platform <RUN_ID>` 仅只读对账，不解绑、不重发。仅当同一操作取得明确平台未生效证明（`status="absent"`、`quota_consumed is False`、`message`/`competition`/`account` 一致且带明确 `proof_source`）时，操作者可显式指定 `scripts/gen2_run.py --reconcile-platform <RUN_ID> --release-pending-upload <ITEM_ID>` 调用 `KaggleBridge.release_pending_upload(item_id)` 解除待决上传的账号绑定并置为终态 `phase="failed"`（`upload_binding_released=True`），永不重发。现役 Kaggle 列表 SDK（`competition_submissions`）无法证明未生效或未扣额，空响应/空列表/未命中/分页截断一律诚实返回 `status="unknown"`、命中但缺 `ref` 返回 `status="pending"`，因此 `release_pending_upload` 在真实 SDK 下默认 fail-closed 拒绝解绑。
