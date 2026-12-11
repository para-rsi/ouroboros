# Kaggle 提交、查分与恢复

当前接入由 **kaggle-auto** 正式提交，CC＋DeepSeek 的 RSI Agent 负责产生可评价候选。Notebook 调试、正式提交与按 ID 查分分别记录；不导入旧比赛发布特例。

实现依据固定为 kaggle-auto `d67d206f917a095f5a6aee95f50c38599b8144a8`：[引擎协议](https://github.com/para-rsi/kaggle-auto/blob/d67d206f917a095f5a6aee95f50c38599b8144a8/docs/engine-adapter.md)、[Notebook 网关](https://github.com/para-rsi/kaggle-auto/blob/d67d206f917a095f5a6aee95f50c38599b8144a8/scripts/kaggle_gateway.py)、[查分工具](https://github.com/para-rsi/kaggle-auto/blob/d67d206f917a095f5a6aee95f50c38599b8144a8/scripts/submissions.py)。

## 从研究到真正有分

```mermaid
flowchart LR
    A[研究与本地验证] --> B[冻结有效候选]
    B --> C{提交方式}
    C -->|文件赛| D[完整预测文件]
    C -->|代码赛| E[固定Notebook版本跑完且输出存在]
    D --> F[kaggle-auto正式提交]
    E --> F
    F --> G[保存submission ID]
    G --> H[按ID查询评分]
    H --> I[完成且有有限public score]
```

Notebook COMPLETE 只代表该次代码执行结束。引擎 completed 代表候选交付；平台接受正式提交又是另一层。空分保持未知，不能填零；真实的 0 分保留。

## 研究者交付文件候选

先生成工作区内的真实预测并完成本地验证，按[框架接入合同](../../integrations/kaggle-auto/README.md)原子写 `.engine/solver-result.json`：

```json
{
  "status": "completed",
  "candidate": {
    "type": "file",
    "path": "candidates/best.csv",
    "validation": {
      "metric": "ACTUAL_METRIC",
      "value": 0.5,
      "split": "ACTUAL_VALIDATION_SPLIT"
    }
  }
}
```

这是占位示例，数值和划分须换为实际测量。研究中也可用 running 提前交付当前有效候选。文件先完整写入，发布后不改字节；新版本用新路径。适配器输出给外层的结果另带 `engine_protocol_version: 1`，不要将内外两层 JSON 混用。当前解法参数、权重或报告不能代替完整预测。

## 研究者使用受控 Notebook 工具

在已启动的任务中，`KAGGLE_AUTO_TOOLS` 指向真实工具脚本，socket 与凭据由外层提供。先看帮助；没有这些绑定时不会仅靠命令示例连接平台。

```bash
python "$KAGGLE_AUTO_TOOLS" --help

# 只读取得公开源码：版本号与历史运行ID来自发现工具，不要照抄占位值
python "$KAGGLE_AUTO_TOOLS" notebook-source \
  --kernel OWNER/NOTEBOOK --version 3 --version-id BEST_SCORE_RUN_ID \
  --operation-id public-source-v3

# 真实上传并运行；目录必须在本任务工作区
python "$KAGGLE_AUTO_TOOLS" notebook-push \
  --folder ./artifacts/notebook --operation-id candidate-debug-1

# 对同一操作查询状态与目标文件；不创建另一个上传版本
python "$KAGGLE_AUTO_TOOLS" notebook-status \
  --operation-id candidate-debug-1 --filename submission.csv
```

实际代码目录包括源码和 `kernel-metadata.json`，数据/模型依赖与评分机器匹配，自己的 Notebook 保持 private。单看 `enable_gpu` 不证明实际取得 GPU。文件列表不完整或查询失败时，不能据此断言输出不存在。

工具还提供 `dataset-push --folder ... --operation-id ...`、`notebook-output --operation-id ... --filename ...`。上传与输出下载有实际成本；操作 ID 绑定原动作，查原回执继续使用同一 ID，不能换 ID 盲目重传。

确认成功调试且目标输出存在后，Agent 交付：

```json
{
  "status": "completed",
  "candidate": {
    "type": "notebook",
    "operation_id": "candidate-debug-1",
    "filename": "submission.csv",
    "validation": {"debug": "COMPLETE"}
  }
}
```

正式提交使用绑定的确切 Notebook 版本。复制公开源码、固定版本、完整执行和复现公开成绩分别保存证据；下载器不凭源码取得成功就认证历史分数。

## 操作者启动与恢复

先在 RSI 仓库生成引擎描述；下列命令从已准备的 kaggle-auto 仓库执行，**会启动真实任务并按请求走交付**：

```bash
./run_kaggle_auto.sh --request /path/to/private-request.json \
  --engine-config /tmp/rsi-agent-engine.json --runs-dir /path/to/local-runs

# 原任务恢复，保留相同请求、引擎配置、运行目录和run ID
./run_kaggle_auto.sh --request /path/to/private-request.json \
  --engine-config /tmp/rsi-agent-engine.json --runs-dir /path/to/local-runs \
  --resume ORIGINAL_RUN_ID
```

模型、原预算、绝对截止和平台账号来自任务；恢复不替换冻结方法或续预算。当前 Agent 接入执行 P/M 研究，不在此自动开展 M/U 学习实验。外层保存唯一正式 `submission_id`，Agent 不手填 ID、不通过研究工具自行正式提交或读取正式反馈。

## 按确切 ID 查分

以下在 kaggle-auto 仓库由操作者执行，读取现有运行/平台状态，不重新提交。认证使用已有环境或凭据存储；不把密钥写进命令、文档或报告。

```bash
python3 -I scripts/submissions.py list --runs-dir /path/to/local-runs

python3 -I scripts/submissions.py score \
  --runs-dir /path/to/local-runs --run-id ORIGINAL_RUN_ID

python3 -I scripts/submissions.py score \
  --competition COMPETITION_SLUG --submission-id SUBMISSION_ID
```

正式 ID 来源为 `RUN.json` 和 `platform/submission-receipt.json`。查分工具也能显示账号可见的 private_score；当前 RSI 实验反馈只投影获准的 public_score，不能把私榜或另一组结果送进研究上下文。原协议限制不因有查分命令就自动放开。

查看状态、public_score、错误、查询时间和 ID 的对应关系；`not_found` 与查询分页未完成/网络失败分开。历史清单里的 final 标记不代表 Kaggle 平台已经完成私榜最终选择。

## 提交失败从哪一步接着做

| 当前证据 | 正确恢复点 |
| --- | --- |
| 文件或环境校验失败，尚未上传 | 修复具体交付问题；已有研究和有效候选继续保留 |
| 已知资产或 Notebook 版本，仍在索引/排队/运行 | 查同一对象的回执、状态与日志 |
| 上传/提交超时，远端是否成功未知 | 先核对原意图、确切自有对象和平台回执；不因本地超时重复 POST |
| 已有 submission ID，等待得分 | 只查询该 ID，保留原评分窗口 |
| 明确上传失败且能证明正式 POST 尚未发送 | 按当前实现与原额度进行有界恢复，保留失败 |
| 每日额度用完 | 排队或报告；不增加研发时间，也不写死通用“每天一次/五次” |
| Notebook 执行额度用完 | 按已授权范围结束；额外执行需要相应额度，旧失败不抹去 |

传输重试、Notebook 执行次数、正式提交请求次数、已接受 final 名额、每日限制是不同口径。已知 submission ID 后禁止为取分重交同一产物。

## 中途反馈

有中途取分需要时，任务必须显式登记名额、阶段和发布服务。客户端 `stage_mid` 仅暂存 MID.json，`mid_status` 仅读取本组 MID_FEEDBACK.json；它们不执行上传、不增加额度，也不能单靠文件存在证明平台已接收。

公开研究服务 `host_tools/service.py` 不直接提供 MID publisher；当任务显式配置 `mid_submissions.enabled=true` 时，由 Host `rsi-ml.mid_publisher`（`rsi-host mid-quota` / `mid-step`）依据比赛真实 `max_daily_submissions` 与当日 UTC 已用额度（保留至少 1 次 `final`）动态核定 `max_mid`，异步执行本地预检、私有资产/Notebook 推送（代码赛）或文件直交（CSV 赛），并把剔除私榜字段后的结果回写 `live/MID_FEEDBACK.json` 与工作区 `MID_FEEDBACK.json`。中途与最终发布共享本次原预算，反馈只进入本组获准上下文。

候选、发布意图、正式 receipt、评分分别保存。已有 submission ID 后继续查该 ID；最终若沿用同一产物，按控制器合同复用回执，不为取分重复提交。3LC 等比赛专用来源验证由对应插件与部署负责，不纳入通用发布示例。
