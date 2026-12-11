# RSI Skills

共享库 0.3 提供一个按需平台 Skill：[rsi-kaggle-ops](skills/atomic/rsi-kaggle-ops/SKILL.md)。与 rsi-system-agent 的通用研究 Skill 一起，当前研究入口共两个。

平台 Skill 说明怎样读取规则、Discuss、公开代码和资产，以及交付、查询回执和恢复操作。它不指定研究路线、模型或表格任务流程。通用 P/M/U 与经验维护由 rsi-system-agent 负责；平台执行与账号由宿主提供。

## 保留的能力

- `scripts/discover.py`：只读发现公开方案、方向和榜单快照，见 [说明](skills/atomic/rsi-kaggle-ops/references/discovery.md)。
- `scripts/regression.py`：已有有效基线和私有上传要求时的可选离线检查，见 [输入](skills/atomic/rsi-kaggle-ops/references/regression-contract.md)。保留原协议，不自动上传，也不强制研究者走基线回退流程。
- 整库安装、渐进读取、记录实际读取事件、可移动快照与原快照恢复。库仍整库安装，当前整库只有一个 Skill。

```bash
python3 scripts/skills.py check
python3 scripts/skills.py install --target /absolute/task/skills
python3 /absolute/task/skills/.rsi-runtime.py read rsi-kaggle-ops
python3 -m unittest discover -s tests -v
```

安装只写显式目录，不改全局环境。原有 0.2 方法及任务记录保留在旧版本与冻结快照；0.3 不再提供旧技能名称。新任务显式绑定新库，使用旧名称的框架继续固定旧版，不能把新版覆盖到已有研究中。

公共 Python API 和快照格式保持兼容；详情见 [接入说明](docs/integration.md)。安装成功、正文被读取和研究取得收益分别需要不同证据。
