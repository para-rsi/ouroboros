# 部署启动器与研究树整理源码

这里保存当前本机实际部署启动器及独立整理实现的源码；部署配置、凭据、树、账本和运行结果仍在仓库外。

生成主桥描述后，在机器专属PROFILE中明确source、host_source、engine_descriptor、research_engine_descriptor、runtime_environment、resource_registry、organizer_entry和credential_binding；字段格式与部署文件协议保持一致。启动使用：

```bash
python deployment/run.py --deployment /absolute/PROFILE.json --task /absolute/TASK.json --result /absolute/RESULT.json --workspace /absolute/workspace
```

生成的引擎命令同样固定PROFILE。已登记任务恢复加--resume或KAGGLE_AUTO_RESUME=1，读取原BOUND而不是替换当前版本。source与host_source分别指向已提交的独立源码目录及其项目环境；主桥不要求在自身环境导入rsi_ml。

研究树整理使用research-tree/organize.py，用户选择reuse/build时由启动器调用原准备接口；单独update/finalize继续使用同一实现。build/update的materials显式给出，真实历史材料留在外部。catalog依赖旧历史目录布局，当前发布不将其当作可独立运行的新接口；历史目录整理仍从其原登记入口调用。

默认发现的研究Skill仍只有rsi-agent与rsi-kaggle-ops。research-tree/skill属于整理进程，不会作为第三个研究Skill安装。

本次只固化当前运行行为与版本依赖。默认模式首次无效候选仍会终止、旧部署环境路径仍需保留、真实抢卡/长时恢复效果仍待独立验收；这里不将发布固化描述为研究方法或比赛指标提升。

## 发布组件

组件版本见[components.json](components.json)。主线提交对应主Agent与部署/整理源码，共享Skill由Gitlink锁定，Host使用列出的独立提交和解释器。实际机器PROFILE还应记录主线/Host/Skill提交及运行时归属；凭据、真实树和账本不入Git。

发布源码目录使用固定提交，不作为日常修改目录。后续修复在新工作树验证后生成新版本，旧任务继续用其BOUND绑定。旧实验里的训练环境及数据引用本次只记录长期归属、不复制或删除；不能因为主线已提交就清理这些依赖。
