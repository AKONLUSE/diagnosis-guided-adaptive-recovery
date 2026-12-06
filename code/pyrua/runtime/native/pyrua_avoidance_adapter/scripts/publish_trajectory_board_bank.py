

import argparse
from collections import Counter
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np

WORK=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(WORK))
from collision_guardian.common import read_json,write_json,digest,timestamp
from analyze_transport_board_failures import valid_positive,PROTECTED


def checked_files(key,evidence):
    root=Path(evidence['run']);state=read_json(root/'state.json');row=state['rows'][key]
    if row['selected']!=evidence['selected'] or not valid_positive(row):raise ValueError('POSITIVE_CHANGED:'+key)
    choice=row['selected'];witness=choice['witness'];scene_path=Path(choice['scene']);scene=read_json(scene_path)
    audit=read_json(root/'MONITOR.json')['evidence'][key]
    if audit['status']!='PASS' or audit['scene']!=str(scene_path):raise ValueError('INDEPENDENT_ARTIFACT_AUDIT_REQUIRED:'+key)
    witness_path=Path(audit['witness']);folder=witness_path.parent
    if read_json(witness_path)!=witness:raise ValueError('WITNESS_CHANGED:'+key)
    if (folder/'board_substeps.jsonl').stat().st_size:raise ValueError('NONEMPTY_CONTACT_STREAM:'+key)
    video=read_json(folder/'video_validation.json')
    if video['status']!='PASS' or video['final_sim_steps']!=witness['sim_steps']:raise ValueError('VIDEO_INCOMPLETE:'+key)
    with np.load(folder/'private_reference_states.npz',allow_pickle=False) as arrays:
        for name in arrays.files:
            if not np.isfinite(arrays[name]).all():raise ValueError('NONFINITE_PHYSICS:'+key+':'+name)
        times=arrays['time']
        if len(times)!=witness['sim_steps']+1 or not np.all(np.diff(times)>0):raise ValueError('STATE_TRACE_INCOMPLETE:'+key)
        
        
        expected=round(float(times[-1]-times[scene['activation_step']])/.002)
        if witness['substep_audit']['physics_substeps']!=expected:raise ValueError('SUBSTEP_COVERAGE_MISMATCH:'+key)
    for name in ('program','config','snapshot'):
        if digest(scene['source'][name])!=scene['source'][name+'_sha256']:raise ValueError('SOURCE_CHANGED:'+key+':'+name)
    if digest(scene['derived_reference'])!=scene['derived_reference_sha256']:raise ValueError('REFERENCE_CHANGED:'+key)
    control=root/'cases'/key/('validation_%02d'%scene['candidate_index'])/'control'
    actual=[json.loads(line) for line in (control/'results.jsonl').read_text().splitlines() if line][-1]
    expected_control=next(t['control'] for t in row['tests'] if t['scene']==str(scene_path))
    if (actual!=expected_control or actual['benchmark_success'] is not False or actual['program_returncode']!=0
            or not actual['injection_placed'] or actual['scenario_sha256']!=scene['sha256']):
        raise ValueError('CONTROL_CHANGED:'+key)
    negative=read_json(control/'diagnostic_summary.json')['injection']['substep_audit']
    if negative['moving_contact_substeps']<=0:raise ValueError('NO_PHYSICAL_BLOCKING_CONTACT:'+key)
    held_steps=set()
    with (control/'object_steps.jsonl').open() as stream:
        for line in stream:
            value=json.loads(line);hold=value['hold_gt']
            if hold.get('confirmed') and scene['payload'] in hold.get('bodies',[]):held_steps.add(value['step'])
    gt_contact=None
    with (control/'private_contacts.jsonl').open() as stream:
        for index,line in enumerate(stream):
            if index not in held_steps:continue
            value=json.loads(line)
            if value['sim_steps']!=index:raise ValueError('NEGATIVE_STEP_ALIGNMENT_CHANGED:'+key)
            contacts=[c for c in value.get('moving_board_contacts',[]) if c.get('physical') and (c.get('robot') or c.get('other_body')==scene['payload'])]
            if contacts:
                gt_contact=dict(step=index,source='gt-bilateral-hold-and-board-force-at-same-control-boundary',contacts=contacts);break
    if gt_contact is None:raise ValueError('NEGATIVE_GT_HELD_CONTACT_NOT_VERIFIED:'+key)
    artifacts=[scene_path,witness_path,folder/'board_substeps.jsonl',folder/'private_reference_states.npz',
               folder/'video_validation.json',folder/'raw_dual.mp4',control/'results.jsonl']
    record=dict(case_id=key,scene=str(scene_path),scene_sha256=scene['sha256'],board_size_m=scene['board_size_m'],
                activation_step=scene['activation_step'],center=scene['center'],source_run=str(root),
                config=scene['source']['config'],program=scene['source']['program'],snapshot=scene['source']['snapshot'],
                reference=scene['derived_reference'],negative_gt_contact=gt_contact,
                source_commit=state['source_commit'],witness=str(witness_path),video=str(folder/'raw_dual.mp4'),
                official_success=True,physics_substeps=witness['substep_audit']['physics_substeps'],
                board_contact_substeps=0,full_substep_coverage=True,task_certified=False,
                artifact_sha256={str(p.resolve()):digest(p) for p in artifacts})
    return row,record


def main():
    p=argparse.ArgumentParser(description='Verify physical evidence and publish an immutable compiled scenario inventory.')
    p.add_argument('--analysis',type=Path,required=True)
    p.add_argument('--require-runs',type=Path,nargs='+')
    p.add_argument('--out',type=Path)
    p.add_argument('--verify-only',action='store_true')
    args=p.parse_args()
    if not args.verify_only:
        if args.out is None or not args.require_runs:p.error('publication requires --out and --require-runs')
        if args.out.exists():raise ValueError('FRESH_PUBLICATION_DIRECTORY_REQUIRED')
        for root in args.require_runs:
            state=read_json(root/'state.json')
            if state['status']!='COMPLETE' or len(state['rows'])!=state['planned']:raise ValueError('VALIDATION_STILL_RUNNING:'+str(root))
        baseline=args.analysis.parent/'trajectory_board_bank_v2_20261031_r2'
        subprocess.run([sys.executable,'-B',str(WORK/'scripts/analyze_transport_board_failures.py'),
                        '--banks',*map(str,args.require_runs),'--baseline',str(baseline),'--out',str(args.analysis)],check=True)
    report=read_json(args.analysis/'EVIDENCE_REPORT.json')
    if not report['agent_guard']['agent_unchanged']:raise ValueError('AGENT_CHANGED')
    changed=subprocess.check_output(['git','diff','--name-only','fdf8206','HEAD','--',*PROTECTED],cwd=WORK.parent,text=True).splitlines()
    pending=subprocess.check_output(['git','diff','--name-only','--',*PROTECTED],cwd=WORK.parent,text=True).splitlines()
    if changed or pending:raise ValueError('AGENT_CHANGED_IN_RELEASE_TREE')
    rows={};scenes=[];failures=[]
    for key,evidence in sorted(report['verified'].items()):
        try:
            row,record=checked_files(key,evidence)
            rows[key]=dict(row,evidence_source_run=evidence['run'],evidence_source_commit=evidence['source_commit']);scenes.append(record)
        except Exception as exc:
            if not args.verify_only:raise
            failures.append(dict(case_id=key,error=type(exc).__name__+': '+str(exc)))
    for key,failure in report['unresolved'].items():
        rows[key]=read_json(Path(failure['evidence_root'])/'bank_result.json')
    if not failures and set(rows)!=set(report['cohort']):raise ValueError('COHORT_CHANGED')
    result=dict(verified_scenes=len(scenes),expected_verified=len(report['verified']),cohort=len(report['cohort']),agent_unchanged=True,
                all_verified_evidence_checked=not failures,failures=failures)
    if args.verify_only:
        print(json.dumps(result));return 0 if not failures else 2
    args.out.mkdir(parents=True,exist_ok=False)
    commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=WORK,text=True).strip()
    inventory=dict(schema='pyrua-compiled-physical-transport-board-bank-v1',status='BUILDING',
                   created_at=timestamp(),scope='Compiled, per-case physical feasibility evidence from multiple recorded versions; not an online agent success rate.',
                   planned=len(rows),rows=rows,source_commit=commit,evidence_runs=report['runs'],
                   online_guardian_verified=False,agent_base_commit='fdf8206',agent_unchanged=True)
    write_json(args.out/'state.json',inventory,exclusive=True)
    write_json(args.out/'READY_SCENES.json',dict(created_at=timestamp(),scenes=scenes),exclusive=True)
    write_json(args.out/'EVIDENCE_AUDIT.json',dict(result,scenes=scenes),exclusive=True)
    shutil.copy2(args.analysis/'EVIDENCE_REPORT.json',args.out/'EVIDENCE_REPORT.json')
    shutil.copy2(args.analysis/'REPORT.md',args.out/'UNRESOLVED.md')
    if (args.analysis/'CASE_NOTES.md').exists():shutil.copy2(args.analysis/'CASE_NOTES.md',args.out/'CASE_NOTES.md')
    if (args.analysis/'CAUSE_SUMMARY.md').exists():shutil.copy2(args.analysis/'CAUSE_SUMMARY.md',args.out/'CAUSE_SUMMARY.md')
    if (args.analysis/'ORIGINAL_AGENT_PROVIDER_CHECK.json').exists():
        shutil.copy2(args.analysis/'ORIGINAL_AGENT_PROVIDER_CHECK.json',args.out/'ORIGINAL_AGENT_PROVIDER_CHECK.json')
    lines=['# 已验证搬运中段插板场景', '',f"已验证场景 {len(scenes)}/{len(rows)}；避障 agent 与 fdf8206 保持一致。",'',
           '口径：这是多轮逐案例合并的物理可行场景库存，不是单次插板率或在线 Guardian 成功率。',
           '每个通过项均有原路径持物碰板且失败的负对照，以及官方任务成功、插板后逐物理步零板接触的独立见证。',
           '场景尺寸和板位在单次执行中固定，代码保留三个尺寸档位。在线 Guardian 尚未完成验收。','',
           '| Case | Size m | Witness | Video |','|---|---|---|---|']
    for record in scenes:lines.append(f"| {record['case_id']} | {record['board_size_m']} | [witness]({record['witness']}) | [video]({record['video']}) |")
    lines+=['','`READY_SCENES.json` 保存场景、控制程序来源及见证路径；`EVIDENCE_AUDIT.json` 保存逐项哈希和完整性检查。',
            '未解决原因见 `CAUSE_SUMMARY.md`、`UNRESOLVED.md`、`CASE_NOTES.md`。保留原 planner 配置，不使用替代模型补足在线成绩。','',
            '在线入口为项目内 `scripts/replay_trajectory_board_bank.py`，传入此目录的 `--bank`、原 `--planner-env` 和 `--calibration`。',
            '使用物理 GPU 1，按原配置提供 VLA/SAM3 服务参数；入口不提供替代 planner 选项。原接口恢复前不把可行性库存当作在线验收。','']
    (args.out/'README.md').write_text('\n'.join(lines))
    inventory['status']='COMPLETE';write_json(args.out/'state.json',inventory)
    print(json.dumps(dict(result,published=str(args.out))))
    return 0


if __name__=='__main__':raise SystemExit(main())
