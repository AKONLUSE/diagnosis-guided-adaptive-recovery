
import csv
import json
import os
from pathlib import Path
from collections import Counter
from .common import read_json


def rows(path):
    if not path.is_file():return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def macros(out):
    out=Path(out)
    legacy=rows(out/'guardian.jsonl')
    recoveries=[read_json(p) for p in (out/'collision/recovery').glob('event_*/recovery.json')]
    return dict(regrasp=sum(r.get('code')=='REGRASP_BEGIN' for r in legacy),
        replace=sum(r.get('code')=='REPLACE_BEGIN' for r in legacy),
        collision_transactions=len(recoveries),
        waypoint_recovered=sum(r.get('status')=='recovered' for r in recoveries),
        vla_triggered=sum(bool(r.get('vla_triggered')) for r in recoveries),
        vla_taken_over=sum(r.get('status')=='vla_taken_over' for r in recoveries),
        vla_executed_steps=sum(int(r.get('vla',{}).get('steps',0)) for r in recoveries))


def matched(row):
    a,b=row.get('bare',{}),row.get('guardian',{})
    if any(any(v.get(k) for k in ('program_returncode','error','program_error','artifact_error','video_error')) or
           not v.get('injection_placed') or 'benchmark_success' not in v for v in (a,b)):
        return False
    if a.get('first_contact_step') is None:return False
    return all(a.get(k) is not None and a.get(k)==b.get(k) for k in
               ('scenario_sha256','program_sha256','snapshot_sha256','initial_fingerprint'))


def report(out, manifest):
    out=Path(out)
    statuses=dict(Counter(r['status'] for r in manifest['rows']))
    scene_statuses=dict(Counter(r.get('scene_status','UNAVAILABLE') for r in manifest['rows']))
    lines=['# PyRUA collision run','',f'Planned slots: {len(manifest["rows"])}',
        f'Statuses: {statuses}',f'Scenes: {scene_statuses}','',
        'Comparison: bare PyRUA vs original Guardian + collision Guardian.',
        'The reported difference includes original and collision recovery. Takeover is not official success.','']
    for status in ('V3_READY','BACKUP_VERIFIED_UNCERTIFIED'):
        eligible=[r for r in manifest['rows'] if r.get('scene_status')==status and matched(r)]
        bare=sum(r['bare']['benchmark_success'] for r in eligible)
        combined=sum(r['guardian']['benchmark_success'] for r in eligible)
        lines.append(f'{status}: matched={len(eligible)}, bare_official={bare}, combined_official={combined}.')
    lines+=['','| Case | Status | Scene | Bare official | Combined official |','|---|---|---|---|---|']
    videos=['# Same-run videos','']
    with (out/'RESULTS.csv').open('w') as stream:
        writer=csv.writer(stream)
        writer.writerow(['suite','task','seed','disturbance_seed','status','scene_status','matched_pair',
            'bare_official','guardian_official','regrasp','replace','waypoint_recovered','vla_taken_over','reason'])
        for row in manifest['rows']:
            case=row['case'];a=row.get('bare',{}).get('benchmark_success');b=row.get('guardian',{}).get('benchmark_success')
            scene=row.get('scene_status','UNAVAILABLE');m=row.get('guardian',{}).get('macros',{})
            label=f'{case["suite"]}/t{case["task"]}/s{case["seed"]}/d{case["disturbance_seed"]}'
            lines.append(f'| {label} | {row["status"]} | {scene} | {a} | {b} |')
            writer.writerow([case['suite'],case['task'],case['seed'],case['disturbance_seed'],row['status'],scene,
                matched(row),a,b,m.get('regrasp'),m.get('replace'),m.get('waypoint_recovered'),m.get('vla_taken_over'),row.get('reason')])
            if row.get('reference'):
                path=Path(row['reference'])/'raw_dual.mp4'
                if path.is_file():videos.append(f'- {label} clean: [{path.name}]({os.path.relpath(path,out)})')
    for path in sorted((out/'cases').glob('*/*/*dual.mp4')):
        videos.append(f'- [{path.relative_to(out)}]({path.relative_to(out)})')
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n')
    (out/'VIDEOS.md').write_text('\n'.join(videos)+'\n')
    with (out/'TIMINGS.csv').open('w') as stream:
        writer=csv.writer(stream);writer.writerow(['artifact','event','native_step','monotonic_s','wall_time_s'])
        for path in sorted((out/'cases').glob('**/events.jsonl')):
            for row in rows(path):writer.writerow([str(path.relative_to(out)),row.get('event'),row.get('sim_steps'),row.get('monotonic_s'),row.get('wall_time_s')])
    with (out/'TOKENS.csv').open('w') as stream:
        writer=csv.writer(stream);writer.writerow(['artifact','known','provider_usage'])
        for path in sorted((out/'cases').glob('**/usage.json')):
            row=read_json(path);writer.writerow([str(path.relative_to(out)),row['known'],json.dumps(row['provider_usage'])])


def clean_bank_report(run_root, clean_rows, bank_rows=None):
    
    run_root = Path(run_root)
    clean = Counter(row['status'] for row in clean_rows)
    lines = [
        '# GLM clean -> PyRUA seed bank',
        '',
        f'Clean planned: {len(clean_rows)}',
        f'Clean statuses: {dict(clean)}',
    ]
    if bank_rows is not None:
        lines.append(f'Bank planned: {len(bank_rows)}')
        lines.append(f'Bank statuses: {dict(Counter(row["status"] for row in bank_rows))}')
        lines.append('')
        lines.append('No Guardian-vs-bare comparison was executed in this run.')
    path = run_root/('bank_index/REPORT.md' if bank_rows is not None
                     else 'clean/REPORT.md')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines)+'\n')
    return path
