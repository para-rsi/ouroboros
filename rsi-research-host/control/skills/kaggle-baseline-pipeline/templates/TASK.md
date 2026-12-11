预测 {{SLUG}} 的官方目标（指标方向见 JOB.json；先核对官方评分定义与实际实现）。按冻结 Skill 自主调研、实验和交付。使用 mcp__search__kaggle_read 的 leaderboard/discussion_list/discussion_read/code_list/code_read 按需读取榜单、Discuss 和完整关键源码，用 PUBLIC_ASSET_REQUEST 获取所需资产。已有 public-sources 只是带日期的快照；最高成绩徽章不等于当前代码已复现。可以选择复现、组合或自研，不强制先跑完公开方案；采用或放弃的重要理由应有实际证据。数据角色以 JOB.json 与 data/ 实际文件为准；本地指标与官方口径的差异须明确记录。

CPU/内存以 JOB.json 为准，GPU 池可申请至 {{GPU_MIB}}MiB；GPU 作业由池排队，不续预算。使用 bash artifacts/python，依赖在 artifacts/deps 与 extra-deps；代码模型输出写 artifacts。HOST_SUPPORT.md 给出 GPU_REQUEST 和 GPU_CONTROL 日志/停止接口。只读 control/data/.agents/history 和依赖包；确需安装额外依赖到自己的新目录。

实跑候选并保存本轮最好有效方案；不止于资料总结。更新工作区根目录 `PROGRESS.md` 和 `EXPERIMENTS.jsonl`（已有真实实验记录可用 `EXPERIMENTS.md` 索引代替），来源留痕写到 `artifacts/notes/SOURCES.md`（工作区根目录 `SOURCES.md` 也接受）。还有有价值且来得及完成的实验就继续；提前结束写实际理由，保留足够交付时间。

冻结 FINAL.json 包含 candidate、bundle_dir、submission_csv、development_metric、development_evidence、source_references、replay_argv（字符串列表，用 {output} 替换宿主输出路径）、replay_gpu_mib（0 为 CPU）、replay_push_paths、research_complete、stop_reason。完成时设 research_complete=true；replay_argv 必须执行冻结推理，不能仅复制 CSV。重放时 bundle_dir 只读，中间文件写 bundle 外的 host-delivery/。研发停止后宿主重放、校验、按额度正式提交至多一次；配对实验须同场两组都冻结或明确失败后才发布。平台等待最多 24h，不改选候选。研发 {{HOURS}}h + 冻结交付 1h，最多 {{START_LIMIT}} 次原生启动。
