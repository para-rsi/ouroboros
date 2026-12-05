"""Build an opening brief from residuals measured on shared development data."""
from collections import defaultdict
from math import isfinite
from statistics import fmean

DATA_CONTRACT = {
    'row_unit': '一行对应什么？',
    'label_origin': '标签怎么来？',
    'test_visibility': '测试时可见哪些信息、截至何时？',
    'score_aggregation': '分数按什么顺序、权重聚合？',
    'runtime_constraints': '运行、资源和交付有哪些约束？',
}

GM = """# 研究方法备忘录

从开发简报选择一个有分母的主要残差。看原始错例，说明相对真实父本的机制差异，以及哪条尽量便宜的观测会推翻假设。

调研引用写明对应的误差 ID、公开来源及可执行探针。分开记录公开方案吸收与同父本自研消融。对照、拟合与选择始终遵守数据截点。

把配对差和不确定性留给 Host 判定。只有当新观测会改变行动时才重测同一件。实现发生变化时回交新件。

保留可冷启动的整包。独立证据和已验证制品用于封箱选择。

- 先做约 10 秒的小样本健全校验，验证单批过拟合时训练 Loss 能逼近 0。
- 表格异构线优先试 RealMLP/TabM，目标编码须在外层训练折内嵌套拟合。
- 累积约 20 次保留后换种子重切合法折，并做反向消融复核增益。
- MRR@K/MAP@K 可加权训练前 K 名边缘样本，并对多个随机种子的预测取平均。
"""


def write_briefs(output, residuals, *, source, data_contract=None):
    grouped = defaultdict(list)
    for group, residual in residuals:
        if isfinite(residual):
            grouped[group].append(residual)
    if not grouped:
        raise ValueError('opening brief needs measured development residuals')
    stats = [(group, len(values), fmean(values), fmean(map(abs, values))) for group, values in grouped.items()]
    stats.sort(key=lambda row: (-row[3], row[0]))
    rows = {f'E{index:02}': values for index, values in enumerate(stats[:12], 1)}
    answers = data_contract or {}
    text = ['# 共用开发数据与误差', '', source, '', '## data_contract', '']
    text += [f'- `{key}` {question} {answers.get(key, "待确认")}' for key, question in DATA_CONTRACT.items()]
    text += ['', '全链路信息流必须防泄漏。教师模型、外部伪标签、特征拟合、校准器、二阶段元模型均须折隔离。',
             '', '| 误差 ID | 组 | 分母 | 平均残差 | MAE |', '| --- | --- | ---: | ---: | ---: |']
    text += [f'| {key} | {group} | {count:,} | {mean:.4f} | {mae:.4f} |'
             for key, (group, count, mean, mae) in rows.items()]
    output.mkdir(parents=True, exist_ok=True)
    (output / 'DEV_BRIEF.md').write_text('\n'.join(text) + '\n')
    (output / 'GM_MEMO.md').write_text(GM)
    return rows


def turn_telemetry(stalled, turn, evaluation, *, diff_path=None, improved=False, baseline_input_tokens=None):
    row = evaluation or {}
    evidence = row.get('Evidence', {})
    tokens = turn.get('input_tokens')
    usage = {}
    if type(tokens) is int and tokens > 0:
        usage = {'input_tokens': tokens, 'baseline_input_tokens': baseline_input_tokens or tokens}
    return {'stalled_rounds': 0 if improved else stalled + 1,
            'exit_code': turn.get('exit_code'), 'error_code': turn.get('reason') or evidence.get('invalid'),
            'turn_seconds': turn['seconds'], 'evaluation_seconds': row.get('seconds'),
            'metrics': {name: evidence[name] for name in ('target', 'proxy') if evidence.get(name) is not None},
            'diff_path': diff_path, **usage}
