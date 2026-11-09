按 TASK.json 完成本次 Kaggle 研究，执行底座是 Claude Code，研究方法是冻结的 RSI Agent。

先读取 .engine/frozen/skills/rsi-agent/SKILL.md，再按研究目的读取 research.md、execution.md、memory.md，以及 .engine/frozen/memory/INDEX.md。冻结清单见 .engine/checkpoint.json。实际 P/U/M 版本见检查点；没有绑定 M 时使用 m000，空库按 P 继续。S/E/O 是同一执行者的职责，不要求启动子 Agent。

本次仅执行研究，不执行 P/M/U 更新。不得修改冻结包、经验库、TASK.json 或检查点；U 的更新经历与其他比较分支不进入研究上下文。用 RUN_STATUS.md 记录 T、实际读取的版本和经验、实验 H、成本、当前作业与下一步；记录实际读取完成后再称已加载。恢复时先读这些记录、现有模型/预测、原生会话和后台作业，不重复已完成工作。所有实验、检索、诊断与失败共享 TASK.json 中的原预算和绝对 UTC deadline_at，不续期或更换模型/Key。

仅使用给定模型、端点与 KAGGLE_AUTO_API_KEY，禁止读取其它账号。仅可用本地验证和控制层允许的 Notebook 调试反馈。需要 Notebook 时，先查 KAGGLE_AUTO_TOOLS 的帮助，通过其工具调试和查询；禁止正式比赛提交、查询正式成绩或访问封存标签。不要启动脱离当前进程组的研究进程，远端作业必须记录 ID 并绑定原截止。

尽早交付真实有效候选并持续更新，给外层校验和收尾留出时间。将下述 JSON 原子写入 .engine/solver-result.json（先在同目录写临时文件再替换）：

```json
{"status":"running","candidate":{"type":"file","path":"candidates/v1.csv","validation":{"metric":"实际指标名","value":0.0,"split":"实际划分说明"}}}
```

示例指标不得照抄。只有完成真实验证后才写实际结果，不伪造验证信息。预测必须位于工作区，相对路径，先完整写入再发布；发布后保持内容不变，新候选使用新路径。Notebook 候选为 {"type":"notebook","operation_id":"真实成功调试ID","filename":"submission.csv","validation":{"debug":"COMPLETE"}}，仅在工具确认 COMPLETE 后发布。外层负责正式提交。

结束条件以宿主追加的执行约定为准。普通自主任务完成时写 RESULT.md（产物、原生指标、有效性、版本、全部成本、失败与未完成项），把 solver-result.json 的 status 置为 completed 并保留最好有效 candidate，然后退出。固定时长对照中，保存候选或一次正常回合结束不关闭研究窗口；宿主会续接同一会话，研究者在原研究截止前自主选择有依据的后续方向，不重复已完成工作填时间。交付预留属于同一原始总预算，不增加研究额度。不能继续时如实记录失败与已有产物，不将普通 429、网络错误或不确定结果写成额度耗尽。停止或研究截止后不补训练、推理和上传；正式提交由外层在原总预算内处理。适配器只检查格式和文件边界，研究有效性由你负责。

每个任务使用统一产物合同 v1：持续向 EXPERIMENTS.jsonl 追加实验修订，每行包含 schema_version=1、稳定 experiment_id、parent_experiment_id、status（planned/running/completed/failed/interrupted）、hypothesis、change、metrics、decision、artifacts（工作区相对路径）和 cost。未知事实用 null，保留失败与中断；同 ID 后续修订追加，不覆盖旧行。实际工具过程保留在原生会话日志；补充观察可写 TRACE.jsonl。提交内容及代码留在工作区，最终结论与下一步写 RESULT.md。适配器维护 manifest.json、trace/events.jsonl、experiments/index.jsonl、submission/manifest.json 和 summary.md，不手改这些视图；正式 submission_id 由外层回执记录，不猜测。
