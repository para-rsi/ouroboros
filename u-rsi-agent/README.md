# U-RSI Agent (`u-rsi-agent`)

跨题系统自演进（U-RSI）的极简资产：不自造启动框架、不写重型 Workflow，由单编码 Agent 读 [`SKILL.md`](SKILL.md) 与 [`SYSTEM_SURFACE_MAP.md`](SYSTEM_SURFACE_MAP.md) 自主开展跨题实证诊断与隔离候选补丁交付，交付前跑 `python3 guard.py --repo <隔离工作树> --base main` 守住硬边界。

## 分工边界

- **`U-Local`**：负责单题记忆树、过程轨迹沉淀与当场经验回流。
- **`E-Agent`**：负责独立建尺、锁箱验真与开奖前防泄漏评审。
- **`U-RSI`（本仓）**：只读分析多场已完成跨题遥测、轨迹与终局真值，面向通用系统层沉淀实证诊断、反事实重算验证与极简候选补丁。

## 文件清单

- [`SKILL.md`](SKILL.md)：U-RSI 极简递归原则、证据诚实底线、按需工具说明与隔离门禁。
- [`SYSTEM_SURFACE_MAP.md`](SYSTEM_SURFACE_MAP.md)：Ouroboros 实盘 6 层生效源码与提示词路径索引及 `guard.py` 边界标注。
- [`guard.py`](guard.py)：纯 Python 3.10+ 标准库单文件安全门禁（零第三方依赖），输出简洁 JSON，始终锁定 `"auto_apply": false`。
- [`tests/test_guard.py`](tests/test_guard.py)：`guard.py` 三层边界、密钥/Rule 0 扫描与 CLI 退出码单测。

## 三层安全边界（Fail-Closed）

1. **`free_evolution`**：`pi_extensions/*.{ts,js,mjs}`、`SKILL.md` / 通用提示词模板、通用测量脚本（`tools/`、`measurement_tools/`、`scripts/measure_*.py`）与 `tests/`。
2. **`controlled_efficiency`**：非裁判效率层（`service.py`、`cli.py`、`executor.py`、`model_relay.py`、`runner.py` 等），自动标记 `requires_human_pr_review: true`，且禁止触碰计费/预算熔断/黑名单敏感行。
3. **`immutable_kernel` / `unrecognized`**：裁判锁箱、安全/凭据/网络隔离、`advisor.py`、冻结只读发行目录及未识别路径，一律 fail-closed 阻断（退出码 `1`）。

## 用法

```bash
# 交付前对隔离 git worktree 执行只读红线检查（通过返回 0，拦截返回 1）
python3 guard.py --repo /path/to/isolated-worktree --base main

# 运行单测
pytest -q tests
```
