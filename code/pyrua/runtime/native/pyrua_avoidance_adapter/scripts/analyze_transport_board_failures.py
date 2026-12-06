

import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess
import sys

WORK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORK))
from collision_guardian.common import read_json, write_json, timestamp
from collision_guardian.object_trajectory import seal

PROTECTED = ['pyrua_avoidance_adapter/avoidance', 'pyrua_avoidance_adapter/guardian_avoidance_rpent.py',
             'pyrua_avoidance_adapter/collision_guardian/object_guardian.py',
             'pyrua_avoidance_adapter/collision_guardian/native.py',
             'pyrua_avoidance_adapter/collision_guardian/holding.py',
             'pyrua_avoidance_adapter/collision_guardian/legacy_compat.py',
             'pyrua_avoidance_adapter/collision_guardian/configs',
             'pyrua_avoidance_adapter/collision_guardian/vendor', 'rpent']


def valid_positive(row):
    if row['status'] != 'FEASIBLE':
        return False
    selected = row['selected']; witness = selected['witness']; scene = read_json(selected['scene'])
    audit = witness['substep_audit']; diagnostic = witness['diagnostic']
    return bool(selected['impact']['blocking_verified'] and witness.get('verified')
                and witness.get('official_success') and witness.get('full_substep_audit')
                and not witness.get('error') and not witness.get('artifact_error')
                and 0 < witness['sim_steps'] <= 10000
                and audit['physics_substeps'] > 0 and audit['board_contact_substeps'] == 0
                and scene['sha256'] == seal(scene) == witness['scenario_sha256']
                and diagnostic['injection']['placed'] and diagnostic['video_status'] == 'PASS')


def failure_details(root, key, row):
    case = root / 'cases' / key; counts = Counter(); phases = Counter(); bodies = Counter(); examples = []
    missing = []
    for log in sorted(case.glob('validation_*/witness*.log')):
        folder = log.with_suffix(''); path = folder / 'witness.json'
        if not path.exists():
            missing.append(str(path)); continue
        witness = read_json(path); error = witness.get('error') or 'OFFICIAL_TASK_NOT_COMPLETED'
        counts[error] += 1
        stream = folder / 'board_substeps.jsonl'; first = None
        if stream.exists():
            with stream.open() as file:
                line = next(file, '')
            if line: first = json.loads(line)
        phase = witness.get('phase')
        if not phase:
            commands = folder / 'commands.jsonl'
            moves = [json.loads(line) for line in commands.read_text().splitlines()] if commands.exists() else []
            end = max((m.get('step_end', 0) for m in moves), default=0)
            phase = 'CONTINUATION' if first and len(moves) >= 3 and first['control_step'] > end else 'BYPASS_OR_PRECHECK'
        phases[phase] += 1
        if first:
            for contact in first['contacts']: bodies[contact['body']] += 1
            if len(examples) < 4:
                examples.append(dict(witness=str(path), phase=phase, first_contact=first))
    generation = row.get('generation') or (read_json(case / 'boards/generation.json') if (case / 'boards/generation.json').exists() else {})
    ref = read_json(row['reference']) if row.get('reference') else {}
    return dict(status=row['status'], witness_errors=dict(counts), phases=dict(phases),
                first_contact_bodies=dict(bodies), contact_examples=examples,
                generation_rejections=generation.get('rejections', []), missing_artifacts=missing,
                transport=ref.get('transport'), reference=row.get('reference'), evidence_root=str(case))


def main():
    p = argparse.ArgumentParser(description='CPU-only evidence report; combines verified scenes without changing the agent.')
    p.add_argument('--banks', type=Path, nargs='+', required=True)
    p.add_argument('--baseline', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--agent-base', default='fdf8206')
    args = p.parse_args(); args.out.mkdir(parents=True, exist_ok=True)
    baseline = read_json(args.baseline / 'state.json'); expected = set(baseline['rows'])
    if baseline['status'] != 'COMPLETE' or len(expected) != baseline['planned']:
        raise ValueError('COMPLETE_BASELINE_REQUIRED')
    evidence = {}; latest = {}; runs = []
    for root in args.banks:
        state = read_json(root / 'state.json')
        if set(state['rows']) - expected:
            raise ValueError('REFERENCE_COHORT_CHANGED')
        runs.append(dict(root=str(root), status=state['status'], planned=state['planned'],
                         finished=len(state['rows']), counts=dict(Counter(r['status'] for r in state['rows'].values())),
                         source_commit=state['source_commit']))
        for key, row in state['rows'].items():
            latest[key] = (root, row)
            if row['status'] == 'FEASIBLE':
                if not valid_positive(row): raise ValueError('INVALID_POSITIVE:' + key)
                evidence[key] = dict(run=str(root), source_commit=state['source_commit'], selected=row['selected'], reference=row['reference'])
    missing = sorted(expected - set(latest))
    if missing: raise ValueError('MISSING_CASES:' + str(missing))
    failures = {k:failure_details(latest[k][0], k, latest[k][1]) for k in sorted(expected - set(evidence))}
    changed = subprocess.check_output(['git', 'diff', '--name-only', args.agent_base, 'HEAD', '--', *PROTECTED], cwd=WORK.parent, text=True).splitlines()
    pending = subprocess.check_output(['git', 'diff', '--name-only', '--', *PROTECTED], cwd=WORK.parent, text=True).splitlines()
    guard = dict(base_commit=args.agent_base, protected_paths=PROTECTED,
                 changed_committed=changed, changed_uncommitted=pending, agent_unchanged=not changed and not pending)
    suites = {}
    for suite in sorted({k.split('__')[0] for k in expected}):
        cohort = {k for k in expected if k.startswith(suite+'__')}
        suites[suite] = dict(planned=len(cohort), baseline=sum(baseline['rows'][k]['status']=='FEASIBLE' for k in cohort),
                             verified_scenes=len(cohort & set(evidence)), unresolved=len(cohort - set(evidence)))
    report = dict(created_at=timestamp(), scope='Verified scene inventory across explicitly listed runs; not a single-run rate or online Guardian success rate.',
                  cohort=sorted(expected), suites=suites, runs=runs, agent_guard=guard, verified=evidence, unresolved=failures)
    write_json(args.out / 'EVIDENCE_REPORT.json', report)
    lines = ['# 插板证据与未解决案例', '', '口径：下表是多轮已验证场景库存；不是单次插板率，也不是在线 Guardian 成功率。',
             '', f"避障 agent 实现保持不变：{guard['agent_unchanged']}；比较基线：{args.agent_base}。", '',
             '| 套件 | 原始可行场景 | 当前已验证场景 | 尚未证明可行 |', '|---|---:|---:|---:|']
    for suite, row in suites.items():
        lines.append(f"| {suite} | {row['baseline']}/{row['planned']} | {row['verified_scenes']}/{row['planned']} | {row['unresolved']} |")
    lines += ['', '每条通过证据均要求原路径被阻断、独立真实物理绕行后官方成功、逐物理步零板接触及视频有效。', '',
              '下列失败仅说明当前尺寸档位、中段候选范围和独立路线尚未找到可行解，不能据此证明任务本身不可绕行。', '',
              '| 案例 | 观察结果 | 首次接触部位 | 证据 |', '|---|---|---|---|']
    for key, row in failures.items():
        if row['status'] == 'NO_SAFE_BOARD':
            reasons = '; '.join(f"{r['reason']} ×{r['count']}" for r in row['generation_rejections'])
        else:
            reasons = '; '.join(f"{k} ×{v}" for k,v in row['witness_errors'].items())
        body = ', '.join(f'{k} ×{v}' for k,v in row['first_contact_bodies'].items())
        lines.append(f"| {key} | {reasons} | {body} | [{row['status']}]({row['evidence_root']}/bank_result.json) |")
    (args.out / 'REPORT.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(dict(suites=suites, agent_unchanged=guard['agent_unchanged'], report=str(args.out/'REPORT.md'))))


if __name__ == '__main__':
    main()
