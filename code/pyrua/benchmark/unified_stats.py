
from collections import Counter
from catalog_plan import ROOT, SUITES
from matrix_support import ARMS, atomic_md, case_dir, read
from collision_guardian.common import timestamp, write_json


def totals(rows):
    valid = [r for r in rows if r.get('valid')]
    inserted = [r for r in valid if r.get('inserted')]
    contacted = [r for r in inserted if r.get('contact')]
    return dict(planned=len(rows), valid=len(valid), inserted=len(inserted),
                contacted=len(contacted), success=sum(bool(r.get('official_success')) for r in valid),
                inserted_success=sum(bool(r.get('official_success')) for r in inserted),
                contacted_success=sum(bool(r.get('official_success')) for r in contacted),
                errors=sum(r['status'] == 'ERROR' for r in rows),
                unfinished=sum(r['status'] in ('PENDING', 'RETRY_PENDING', 'RUNNING') for r in rows))


def fraction(numerator, denominator):
    return f'{numerator}/{denominator}（{100*numerator/denominator:.1f}%）' if denominator else '—（分母0）'


def write_summary(state, retry_plan, retry_root):
    rows = state['rows']
    summary = {arm: totals([r for r in rows if r['arm'] == arm]) for arm in ARMS}
    text = ['# 插板、碰撞与任务成功率统一统计', '',
            f'更新时间：{timestamp()}；状态：**{state["status"]}**。', '',
            '固定27个任务 × seed51 × Guardian / Control，共54个槽位；有效成功、有效失败和未插板结果全部保留。', '',
            '每个槽位只计选中的一次结果。运行异常单列，不记成有效任务失败；不通过重复运行有效失败来提高成功率。', '',
            '|组别|有效结束/计划|插板率|碰撞率（插板后）|总体任务成功率|插板后任务成功率|异常|未结束|',
            '|---|---:|---:|---:|---:|---:|---:|---:|']

    def metric_row(label, d):
        return (f'|{label}|{d["valid"]}/{d["planned"]}|{fraction(d["inserted"], d["valid"])}|'
                f'{fraction(d["contacted"], d["inserted"])}|{fraction(d["success"], d["valid"])}|'
                f'{fraction(d["inserted_success"], d["inserted"])}|{d["errors"]}|{d["unfinished"]}|')

    for arm, d in summary.items():
        text.append(metric_row(arm, d))
    text += ['', '- 插板率＝实际插板的有效任务 / 全部有效任务；几何主动跳过、未抓起和未触发仍在分母内。',
             '- 碰撞率＝已插板任务中机器人或目标物体实际接触板子的任务 / 已插板有效任务；使用原生物理接触记录，GMO报警不算碰撞证据。',
             '- 总体任务成功率＝官方成功 / 全部有效任务。',
             '- 插板后任务成功率＝实际插板且官方成功 / 实际插板有效任务。',
             '- 运行异常、排队和运行中任务暂不进上述分母；表内同时显示它们，防止遗漏。', '',
             '## 分套件', '',
             '|套件 / 组别|有效结束/计划|插板率|碰撞率（插板后）|总体任务成功率|插板后任务成功率|异常|未结束|',
             '|---|---:|---:|---:|---:|---:|---:|---:|']
    suite_summary = {}
    for suite in SUITES:
        suite_summary[suite] = {}
        for arm in ARMS:
            d = totals([r for r in rows if r['suite'] == suite and r['arm'] == arm])
            suite_summary[suite][arm] = d
            text.append(metric_row(suite.removeprefix('libero_') + ' / ' + arm, d))

    pairs = {}
    for row in rows:
        pairs.setdefault((row['suite'], row['task']), {})[row['arm']] = row
    paired = [p for p in pairs.values() if all(a in p and p[a].get('valid') and p[a].get('inserted') for a in ARMS)]
    paired_counts = {a: sum(bool(p[a].get('official_success')) for p in paired) for a in ARMS}
    text += ['', '## 两组均有效且均插板的相同任务', '',
             f'共同分母{len(paired)}个任务：Guardian {fraction(paired_counts["guardian"], len(paired))}；'
             f'Control {fraction(paired_counts["control"], len(paired))}。', '',
             '同seed仍为在线独立执行，板高随各自触发时EEF变化；本轮为现有校准下的探索性对比。', '',
             '## 基础运行异常补跑', '',
             '|槽位|首轮异常|补跑状态|补跑原生步数|本次采用的尝试|', '|---|---|---|---:|---|']
    lookup = {r['key']: r for r in rows}
    for item in retry_plan:
        row = lookup[item['key']]
        attempt = row['attempts'][-1]
        path = case_dir(row, attempt) / 'agent_process.log'
        relative = str(path.relative_to(ROOT))
        label = row.get('label') or row['status']
        error = item['original_error'].replace('|', '/').replace('\n', ' ')[:100]
        text.append(f'|{item["key"]}|{error}|{label}|{row.get("steps") if row.get("steps") is not None else "—"}|[attempt_{attempt["index"]:03d}]({relative})|')

    missing = []
    for row in rows:
        if not row.get('valid') or row.get('inserted'):
            continue
        raw = read(case_dir(row, row['attempts'][-1]) / 'result.json')
        missing.append((row['key'], (raw.get('injection') or {}).get('reason', 'UNKNOWN')))
    text += ['', '## 有效结束但未插板', '', '|槽位|原因|', '|---|---|']
    text += [f'|{key}|{reason}|' for key, reason in missing] or ['|—|无|']
    text += ['', '[完整逐任务进度](REPORT.md) · [完整GIF](GIFS.md)', '']
    value = dict(status=state['status'], updated_at=timestamp(), groups=summary, suites=suite_summary,
                 paired_inserted=dict(count=len(paired), success=paired_counts), rows=rows,
                 retry_plan=retry_plan, denominator_policy='valid selected attempt only; include geometry skips in valid denominator')
    write_json(ROOT / 'UNIFIED_STATS.json', value)
    result = '\n'.join(text)
    atomic_md(ROOT / 'UNIFIED_STATS.md', result)
    return result


def self_check():
    def row(valid, inserted, contact, success, status='DONE'):
        return dict(valid=valid, inserted=inserted, contact=contact, official_success=success, status=status)
    data = [row(True, True, True, True), row(True, True, False, False),
            row(True, False, False, True), row(False, True, True, False, 'ERROR'),
            row(False, True, True, False, 'RUNNING')]
    got = totals(data)
    assert got == dict(planned=5, valid=3, inserted=2, contacted=1, success=2,
                       inserted_success=1, contacted_success=1, errors=1, unfinished=1), got
    assert totals([])['valid'] == 0
    assert fraction(0, 0) == '—（分母0）'
    assert fraction(1, 2) == '1/2（50.0%）'
    print('PASS: valid failures and geometry skips remain; invalid/running attempts excluded; no zero division')


if __name__ == '__main__':
    self_check()
