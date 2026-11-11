# 节点与关系

节点是普通Markdown。首行放机器可读的身份，正文用自然语言解释：

```markdown
<!-- node: {"id":"example","competition":"the-selected-competition","kind":"hypothesis","status":"open","source_ids":["source-id"],"hypothesis_parents":[],"code_parents":[],"artifacts":[],"scores":[],"cost":{"wall_seconds":null,"model_cost_usd":null}} -->
# 一个具体、可判断的研究问题

观察及来源；原因解释与其他解释；已试条件和反例；值得做的下一步及会推翻它的结果。
```

kind可为question/hypothesis/experiment/insight。status按事实用open/supported/rejected/reopened/unfinished/observed/unknown；不为节点打虚构效用分。

- hypothesis_parents：上层节点id列表。这是整理者建立的认识关系，在正文解释，不推断代码复制。
- code_parents：只在有真实继承证据时填对象，例如`{"node_id":"existing-node","source_id":"manifest-id","evidence":"manifest明确记载复制的目录和候选"}`；外部父成果可用artifact路径代替node_id。找不到证据就空列表，并说明unknown。
- artifacts：`{"path":"/absolute/source/bundle","role":"code/bundle/config/model/prediction","source_id":"manifest-id","status":"available/unknown/unavailable","entrypoint":"实际调用入口，未知则null","version":"来源实际版本，未知则null"}`。同一节点可有多个备选成品；不把模型文件存在说成可完整重放。
- scores：`{"value":25.1,"metric":"official-public","stage":"MID/FINAL/local","ref":"来源真实ref或null","source_id":"receipt-id","known_at":"返回时间或unknown"}`。保留方向、合规/复现限制、局部尺与正式尺区别；同一成品重放不算独立验证。
- cost：有记录才填数值，训练/GPU、整理模型用量和交付恢复分开。不要把订阅token换算成确切费用。

字段不是强迫每个假设都有成品或成绩；真正的实验节点应能定位具体执行和产物，失败节点保留失败条件。树的短索引链接各主问题和备选实验，ARTIFACTS.md便于研究者选继承起点，COVERAGE.md写明原始轨迹的阅读深度。

负结果和“限制”节点在正文注明限制来自官方规则、任务额度还是当前研究选择，并写已测范围、未覆盖部分和重开条件。有限搜索与架构内下界不能外推到全部参数或其他架构；不额外强制机器字段，也不为未读证据补写数值。
