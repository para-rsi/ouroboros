"""Build an opening brief from residuals measured on shared development data."""
from collections import defaultdict
from math import isfinite
from statistics import fmean

GM = """# 研究方法备忘录

从开发简报选择一个有分母的主要残差。看原始错例，说明相对真实父本的机制差异，以及哪条尽量便宜的观测会推翻假设。

调研引用写明对应的误差 ID、公开来源及可执行探针。分开记录公开方案吸收与同父本自研消融。对照、拟合与选择始终遵守数据截点。

把配对差和不确定性留给 Host 判定。只有当新观测会改变行动时才重测同一件。实现发生变化时回交新件。

保留可冷启动的整包。独立证据和已验证制品用于封箱选择。
"""


def write_briefs(output, residuals, *, source):
    grouped = defaultdict(list)
    for group, residual in residuals:
        if isfinite(residual):
            grouped[group].append(residual)
    if not grouped:
        raise ValueError('opening brief needs measured development residuals')
    stats = [(group, len(values), fmean(values), fmean(map(abs, values))) for group, values in grouped.items()]
    stats.sort(key=lambda row: (-row[3], row[0]))
    rows = {f'E{index:02}': values for index, values in enumerate(stats[:12], 1)}
    text = ['# 共用开发数据与误差', '', source, '', '| 误差 ID | 组 | 分母 | 平均残差 | MAE |',
            '| --- | --- | ---: | ---: | ---: |']
    text += [f'| {key} | {group} | {count:,} | {mean:.4f} | {mae:.4f} |'
             for key, (group, count, mean, mae) in rows.items()]
    output.mkdir(parents=True, exist_ok=True)
    (output / 'DEV_BRIEF.md').write_text('\n'.join(text) + '\n')
    (output / 'GM_MEMO.md').write_text(GM)
    return rows


def turn_telemetry(stalled, turn, evaluation, *, diff_path=None, improved=False):
    row = evaluation or {}
    evidence = row.get('Evidence', {})
    return {'stalled_rounds': 0 if improved else stalled + 1,
            'exit_code': turn.get('exit_code'), 'error_code': turn.get('reason') or evidence.get('invalid'),
            'turn_seconds': turn['seconds'], 'evaluation_seconds': row.get('seconds'),
            'metrics': {name: evidence[name] for name in ('target', 'proxy') if evidence.get(name) is not None},
            'diff_path': diff_path}
