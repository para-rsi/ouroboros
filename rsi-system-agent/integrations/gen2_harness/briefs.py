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

记录公开来源、可执行探针和能改变下一步的复验条件。对照、拟合与选择遵守数据截点。实现发生变化时回交可冷启动的整包。

禁止使用未初始化内存（如 `np.empty_like`）。所有推理输出都须在极端全缺失窗口有兜底，保证 0 NaN、0 Inf。
"""


def write_briefs(output, residuals, *, source, data_contract=None, guidance=''):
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
    (output / 'GM_MEMO.md').write_text(GM + (f'\n{guidance}\n' if guidance else ''))
    return rows


def turn_telemetry(stalled, turn, feedback, *, improved=False, baseline_input_tokens=None):
    row = feedback or {}
    tokens = turn.get('input_tokens')
    usage = {}
    if type(tokens) is int and tokens > 0:
        usage = {'input_tokens': tokens, 'baseline_input_tokens': baseline_input_tokens or tokens}
    return {'stalled_rounds': 0 if improved else stalled + 1,
            'exit_code': turn.get('exit_code'), 'error_code': turn.get('reason') or row.get('error'),
            'turn_seconds': turn['seconds'], 'evaluation_seconds': row.get('evaluation_seconds'),
            'development_s_state': row.get('development_s_state'), 'probe_ok': row.get('probe_ok'),
            'error_stage': row.get('error_stage'), 'stderr': row.get('stderr'), 'diff_path': row.get('diff_path'), **usage}


def diagnostic(text, limit=1024):
    return text.encode('utf-8', errors='replace')[-limit:].decode('utf-8', errors='ignore')
