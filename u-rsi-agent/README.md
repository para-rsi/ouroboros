# U-RSI Agent (`u-rsi-agent`)

跨题系统自演进（U-RSI）的极简资产：不自造启动框架、不写重型 JSON 契约，直接用现成编码 Agent 读 [`SKILL.md`](SKILL.md) 跑跨题诊断与隔离打补丁，合入前跑一遍 `python3 guard.py --repo <隔离工作树> --base main` 守住硬红线即可。

## 分工边界

- **`U-Local`**：负责单题记忆树、过程轨迹沉淀与当场经验回流。
- **`E-Agent`**：负责独立建尺、锁箱验真与开奖前防泄漏评审。
- **`U-RSI`（本仓）**：只读分析多场已完成跨题遥测与轨迹，面向通用系统层沉淀工程减耗补丁、客观科研损失事实与只报事实的测量仪器。

## 文件清单

- [`SKILL.md`](SKILL.md)：跨题诊断、六段客观科研损失盘点、测量仪器提炼与隔离验收方法论。
- [`guard.py`](guard.py)：纯 Python 3.10+ 标准库单文件安全门禁（零第三方依赖），输出简洁 JSON，始终锁定 `"auto_apply": false`。
- [`tests/test_guard.py`](tests/test_guard.py)：`guard.py` 三层边界、密钥/Rule 0 扫描与 CLI 退出码单测。

## 三层安全边界（Fail-Closed）

1. **`free_evolution`**：`pi_extensions/*.ts`、`SKILL.md` / 通用提示词模板、通用测量脚本（`tools/`、`measurement_tools/`、`scripts/measure_*.py`）与 `tests/`。
2. **`controlled_efficiency`**：非裁判效率层（`service.py`、`cli.py`、`executor.py`、`model_relay.py` 等），自动标记 `requires_human_pr_review: true`，且禁止触碰计费/预算熔断/黑名单敏感行。
3. **`immutable_kernel` / `unrecognized`**：裁判锁箱、安全/凭据/网络隔离、冻结只读发行目录及未识别路径，一律 fail-closed 阻断（退出码 `1`）。

## 用法

```bash
# 合入前对隔离 git worktree 执行只读红线检查（通过返回 0，拦截返回 1）
python3 guard.py --repo /path/to/isolated-worktree --base main

# 运行单测
pytest -q tests
```
