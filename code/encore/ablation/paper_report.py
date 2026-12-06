from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from board_protocol import GROUPS, METRICS, capabilities
import paper_metrics as metrics
from paper_gt_labels import infer

MAPPING={'GMO_COLLISION_ALARM':('collision','robot_motion'),'EMPTY_GRASP':('grasp_not_established','target'),
 'CONTACT_WITHOUT_LIFT':('grasp_not_established','target'),'HOLD_LOST_AFTER_VERIFIED':('holding_lost','target'),
 'GRASP_CONTACT_LOST':('holding_lost','target'),'OBJECT_SLIPPED':('holding_lost','target'),
 'GRASP_GEOMETRY_CHANGED':('target_state_changed','target'),'TARGET_TRANSLATED':('target_state_changed','target'),
 'GOAL_REGION_MOVED':('receiving_region_moved','receiver')}
ALARMS=set(MAPPING)|{'TARGET_IDENTITY_DRIFT','GRIPPER_BLOCKED_OPEN','MOTION_TARGET_UNREACHED',
 'ENVIRONMENT_NOT_ADVANCING','PLACEMENT_GEOMETRY_MISMATCH','RELEASE_NOT_COMPLETED','PLACED_OUTSIDE_REGION','PLACEMENT_NOT_STABLE'}
ADAPTATIONS={'LOCKED_GRASP_TRANSLATED','PROGRAM_PLACEMENT_REANCHORED','TRANSLATED_GRASP_REPLAY',
 'PLACEMENT_TEMPLATE_REANCHORED','CURRENT_GEOMETRY_REGRASP'}

def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp');temp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n');temp.replace(path)

def percent(n,d):return f'{n}/{d} ({n/d:.2%})' if d else 'N/A'
def number(x):return 'N/A' if x is None else f'{x:.2f}'
def table(headers,rows):return '\n'.join(['| '+' | '.join(headers)+' |','|'+'|'.join(['---']*len(headers))+'|']+['| '+' | '.join(str(x) for x in row)+' |' for row in rows])

def seal_labels(attempts,folder):
    labels=[]
    for r in attempts:
        ep=Path(r['artifact_dir']);evidence=[]
        paths=list((ep/'gt').glob('*.json*'))+[ep/'board_contacts.jsonl']
        for p in paths:
            if p.is_file():evidence.append(dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
        try:label=infer(ep,r['seed'])
        except (OSError,ValueError,KeyError,IndexError) as exc:label=dict(status='unscorable',reason='GT_INPUT_INVALID',error=type(exc).__name__)
        labels.append(dict(group=r['group'],id=r['id'],label=label,evidence=evidence))
    write(folder/'independent_labels.json',labels)
    write(folder/'LABEL_SEAL.json',dict(sha256=hashlib.sha256((folder/'independent_labels.json').read_bytes()).hexdigest(),
        examined=len(labels),method='GT-only conservative rules; no human video review claimed',
        robot_board_force_n=1.,unknown_is_normal=False))
    return {(r['group'],r['id']):r['label'] for r in labels}

def diagnostic(row,label):
    x=dict(group=row['group'],id=row['id'],fault=label.get('fault'),role=label.get('role'),scorable=False,
        reason=label.get('reason'),response=False,correct=False,success_after_response=False,success_after_correct=False)
    if label.get('status')!='candidate':return x
    start=max(label['onset_latest_wall'],row['task_start_wall'] if row['task_start_wall'] is not None else float('inf'))
    end=min(label['end_wall'],row['task_end_wall'] if row['task_end_wall'] is not None else float('-inf'))
    if end<=start:x['reason']='window_outside_task';return x
    formal=[e for e in row['diagnostics'] if start<=e['wall_s']<=end and e.get('code') not in ('BUDGET_EXHAUSTED','INSUFFICIENT_RECOVERY_BUDGET')]
    uncertain=[e for e in row['diagnostics'] if label['onset_earliest_wall']<=e['wall_s']<start]
    if not formal and uncertain:x['reason']='output_only_in_onset_uncertainty';return x
    records=metrics.events(row['artifact_dir'])
    responses=[e for e in records if start<=e['wall_s']<=end and (e.get('source')=='diagnostic' and e.get('code') in ALARMS or e.get('code') in ADAPTATIONS)]
    responses += [dict(e,wall_s=e['wall_time_s']) for e in metrics.jsonl(Path(row['artifact_dir'])/'collision/events.jsonl')
                  if e.get('event')=='GMO_ALARM' and start<=e.get('wall_time_s',0)<=end]
    first=min(responses,key=lambda e:e['wall_s']) if responses else None
    last=formal[-1] if formal else None
    correct=bool(last and MAPPING.get(last.get('code'))==(label['fault'],label['role']))
    success=row['success_wall']
    x.update(scorable=True,reason=None,response=bool(first),correct=correct,start_wall=start,end_wall=end,
        first_response=first,last_formal=last,success_after_response=bool(first and success is not None and success>first['wall_s']),
        success_after_correct=bool(correct and success is not None and success>last['wall_s']))
    return x

def gmo(row):
    ep=Path(row['artifact_dir']);records=metrics.jsonl(ep/'collision/events.jsonl')
    end=row['task_end_wall'];end_step=row['task_end_step']
    alarms=[e for e in records if e.get('event')=='GMO_ALARM' and (end is None or e['wall_time_s']<=end)]
    clock=metrics.read(ep/'gt'/f"clock_ep{row['seed']}.json",{})
    initial=clock.get('sim_steps',12);sim_origin=clock.get('sim_time_s',initial*.05)
    sim_end=sim_origin+((end_step or initial)-initial)*.05
    contacts=metrics.jsonl(ep/'board_contacts.jsonl')
    robot_times=[];other_times=[]
    for record in contacts:
        sim_t=record.get('time_s',sim_origin+record['episode_step']*.05)
        if sim_t>sim_end+1e-8:continue
        for c in record.get('contacts',[]):
            if c.get('normal_force_n',0)<1.:continue
            (robot_times if c.get('body','').startswith(('robot','gripper')) else other_times).append(sim_t)
    windows=[]
    for t in sorted(set(robot_times)):
        if windows and t-windows[-1][1]<=.00201:windows[-1][1]=t
        else:windows.append([t,t])
    filtered=[e for e in metrics.jsonl(ep/'collision/gmo_reconfirm.jsonl') if e['boundary_s']<=sim_end+1e-8]
    decisions=Counter(e['result']['decision'] for e in filtered)
    events=[]
    for a in alarms:
        t=a['evidence']['internal_time_s']
        strict=any(lo-.002<=t<=hi+.002 for lo,hi in windows)
        nearby=any(lo-.5<=t<=hi+.5 for lo,hi in windows)
        events.append(dict(event_id=a['evidence']['event_id'],alarm_sim_time=t,strict_board_match=strict,
            tolerance_500ms_board_match=nearby,classification='robot_board_contact' if strict else 'unmatched_not_proven_false_alarm'))
    raw_count=eligible=0;trace=ep/'collision/motor_trace.npz'
    if trace.exists():
        with np.load(trace,allow_pickle=False) as z:
            mask=z['time_s']<=sim_end+1e-8
            raw_count=int((z['alarm'] & mask).sum());eligible=int((z['alarm'] & z['enabled'] & mask).sum())
    diagnosed=sum(e.get('code')=='GMO_COLLISION_ALARM' and (end is None or e['wall_s']<=end) for e in row['diagnostics'])
    disabled=0
    for p in ep.glob('program_ep*.log'):
        disabled+=sum('[collision-policy]' in e.get('msg','') and (end is None or e.get('t',0)<=end) for e in metrics.jsonl(p))
    return dict(group=row['group'],id=row['id'],raw_alarm_count=raw_count,eligible_alarm_count=eligible,
        evaluated=len(filtered),decisions=dict(decisions),emitted=len(events),diagnosed=diagnosed,recovery_disabled=disabled,
        retreat_entries=row['retreat_entries'],collision_l3_entries=row['collision_l3_entries'],
        robot_contact_windows=windows,other_object_contact=bool(other_times),events=events,
        contact_windows_detected=sum(any(lo-.002<=e['alarm_sim_time']<=hi+.002 for e in events) for lo,hi in windows),
        contact_windows_detected_500ms=sum(any(lo-.5<=e['alarm_sim_time']<=hi+.5 for e in events) for lo,hi in windows))

def report(root,attempts,scheduled=90):
    root=Path(root);folder=root/'analysis';folder.mkdir(parents=True,exist_ok=True)
    labels=seal_labels(attempts,folder)
    rows,summary=metrics.export(root,attempts,scheduled)
    diagnostics=[diagnostic(r,labels[(r['group'],r['id'])]) for r in rows]
    detectors=[gmo(r) for r in rows]
    write(folder/'diagnostic_scores.json',diagnostics);write(folder/'gmo_scores.json',detectors)
    write(folder/'paper_metric_contract.json',METRICS)
    failures=[dict(group=r['group'],id=r['id'],reasons=r['collision_reasons'],terminal=r['terminal_end_reasons'],
        task_steps=r['task_steps'],inserted=r['inserted'],runtime_error=r['runtime_error'],artifact_dir=r['artifact_dir']) for r in rows if not r['success']]
    write(folder/'failures.json',failures)
    pair=[];on={r['id']:r for r in rows if r['group']=='full'};off={r['id']:r for r in rows if r['group']=='full_v5_off'}
    for key in sorted(on.keys()&off.keys()):
        a,b=on[key],off[key]
        ia=metrics.read(Path(a['artifact_dir'])/'board_initial_state.json');ib=metrics.read(Path(b['artifact_dir'])/'board_initial_state.json')
        pair.append(dict(id=key,on_success=a['success'],off_success=b['success'],time_on=a['task_time_s'],time_off=b['task_time_s'],
            steps_on=a['task_steps'],steps_off=b['task_steps'],initial_equal=ia==ib if ia is not None and ib is not None else None,
            insertion_steps=[a['actual_insert_step'],b['actual_insert_step']],contact=[a['contact'],b['contact']]))
    write(folder/'v5_pairs.json',pair)
    issues=[]
    for r in rows:
        for field in ('task_time_s','task_steps','final_check'):
            if r[field] is None:issues.append(dict(group=r['group'],id=r['id'],missing=field))
        if r['unmatched_stage_events']:issues.append(dict(group=r['group'],id=r['id'],unmatched=r['unmatched_stage_events']))
        ep=Path(r['artifact_dir'])
        for name in ('collision/motor_trace.npz','collision/gmo_reconfirm.jsonl','collision/reconfirm_config.json','board_summary.json','board_contacts.jsonl',f"gt/clock_ep{r['seed']}.json"):
            if not (ep/name).exists():issues.append(dict(group=r['group'],id=r['id'],missing=name))
    write(folder/'FIELD_ACCEPTANCE.json',dict(passed=not issues,episodes=len(rows),issues=issues,labels_examined=len(labels)))
    lines=['# 插板干扰：V5 与恢复层消融结果','',
      f'本报告覆盖 {len(rows)} 个结果，每组预定 {scheduled}。六组均开启 Guardian 与 GMO，Full/V5-off 单独关闭 V5。',
      'Original 为只监测、无新增恢复；保留程序自带检查和重试。全部总预算 2000，Full 为 1600＋400，其他组为原生 2000；碰撞事务 650、预留 150。',
      '数据对应论文 Table II、S5/S7–S11 的统计项目，但这是新增插板协议，不能替换原论文九类干扰结果或直接相减。时间受当前硬件与并发影响。','',
      '## 任务成功与执行成本（IIa、S5）','',table(['组别','成功/预定','ΔSR(pp)','时间全部(s)','时间成功(s)','步数全部','步数成功','运行错误'],[
       [g,percent(d['successes'],scheduled),number(d['delta_sr_pp']),number(d['task_time_all_s']),number(d['task_time_success_s']),number(d['steps_all']),number(d['steps_success']),d['errors']] for g,d in summary.items()]),'',
      '任务时间从首次在线观察/操作到原生成功或执行终止，含感知、推理、等待和动作，排除初始化及录像编码。全部均值包含失败；成功子集因组而异。','',
      '## 恢复阶段时间（IIb）','',table(['组别','Local进入/平均秒','后退进入/平均秒','碰撞L3进入/平均秒','终端L3进入/平均秒','L3并集进入/平均秒'],[
       [g]+[f"{d['stages'][s]['entered_episodes']} / {number(d['stages'][s]['mean_seconds'])}" for s in ('local','retreat','collision_l3','terminal_l3','all_l3')] for g,d in summary.items()]),'',
      '阶段均值以进入阶段的回合为分母，含失败。区间截断到任务终点，Local 扣除嵌套 L3；不同列不能相加。','',
      '## 独立故障与诊断（IIb、S10）','',
      '全部回合以私有 GT 保守规则生成并封存首故障标签后再评分；未使用诊断或成败生成标签。采用机器人/夹爪与板子≥1 N 接触，其他物体接触单列。此次为 GT 自动审核，未声称逐视频人工确认。未知保持不可评分。',
      '响应包含最终放行的 GMO 报警、正式异常诊断或规定的目标调整；V5 抑制的预警不算响应。诊断使用窗口内最后一个合格正式输出，类别和角色都须正确；没有执行恢复也进入分母。','']
    diagrows=[]
    for g in GROUPS:
        ds=[x for x in diagnostics if x['group']==g];ss=[x for x in ds if x['scorable']]
        response=sum(x['response'] for x in ss);correct=sum(x['correct'] for x in ss)
        diagrows.append([g,len(ds),len(ss),percent(response,len(ss)),percent(sum(x['success_after_response'] for x in ss),response),percent(correct,len(ss)),percent(sum(x['success_after_correct'] for x in ss),correct)])
    lines += [table(['组别','审核','可评分','响应','响应后成功','诊断正确','正确后成功'],diagrows),'',
      '## GMO / V5 检测链','']
    grows=[]
    for g in GROUPS:
        ds=[x for x in detectors if x['group']==g];dc=Counter()
        for x in ds:dc.update(x['decisions'])
        grows.append([g,sum(x['raw_alarm_count'] for x in ds),sum(x['eligible_alarm_count'] for x in ds),dc['SUPPRESS'],dc['CONFIRM'],dc['UNKNOWN'],sum(x['emitted'] for x in ds),sum(x['diagnosed'] for x in ds),sum(x['recovery_disabled'] for x in ds),sum(x['retreat_entries'] for x in ds)])
    lines += [table(['组别','原始报警','门控后','V5抑制','确认','未知保留','最终报警','碰撞诊断','权限禁恢复','后退进入次数'],grows),'',
      '逐事件接触匹配及±0.5秒结果见 gmo_scores.json。报警、诊断、进入恢复及任务成功分别统计；未匹配板子接触不是已经证明的误报，本实验不报告无依据的全局误报率。','',
      '## 插板应用与终态（S7）','',table(['组别','插入','接触','接触后任务成功','终态通过','原生/终态不一致','未插入原因'],[
       [g,d['inserted'],d['contacts'],percent(d['contact_successes'],d['contacts']),d['final_check_successes'],d['native_final_mismatches'],json.dumps(d['not_inserted_reasons'],ensure_ascii=False)] for g,d in summary.items()]),'',
      '未插入和无接触仍在主表分母。任务成功但未碰板不能称为避障成功。','',
      '## 配对保留与挽救（S8）','',table(['组别','Original失败被挽救','Original成功被保留','新增失败'],[
       [g,percent(d['paired']['recovered'],d['paired']['original_failures']),percent(d['paired']['retained'],d['paired']['original_successes']),len(d['paired']['lost_ids'])] for g,d in summary.items()]),'',
      f"Full V5 配对 {len(pair)}：V5新增成功 {sum(x['on_success'] and not x['off_success'] for x in pair)}；新增失败 {sum(x['off_success'] and not x['on_success'] for x in pair)}。初态、触发步和接触差异逐条保留。",'',
      '## 套件与 seed（S9）','',table(['组别','Object','Spatial','Goal','seed51','seed52','seed53'],[
       [g]+[percent(d['suites'][s]['successes'],d['suites'][s]['n']) for s in ('obj','spa','goal')]+[percent(d['seeds'][s]['successes'],d['seeds'][s]['n']) for s in ('51','52','53')] for g,d in summary.items()]),'',
      '## 模型请求与 token（S11）','',table(['组别/角色','请求','请求/回合','输入/回合','输出/回合','缓存/回合','缺失usage'],[
       [g+'/'+role,m['requests'],number(m['requests']/scheduled),number(m['input_tokens']/scheduled),number(m['output_tokens']/scheduled),number(m['cached_tokens']/scheduled),m['usage_missing']]
       for g,d in summary.items() for role,m in d['models'].items()]),'',
      '包含回复被拒绝的请求；缓存包含于输入，不重复计费。缺失 usage 另列，token 总量仅是已记录部分。Local VLA/感知本地服务调用不冒充 DeepSeek token。预检数据在 pilot_report 中单列。','',
      '## 失败与交接','',f'失败明细 {len(failures)} 条见 analysis/failures.json；不把局部恢复返回成功当成完整任务成功。',
      '文件完整性：'+('通过' if not issues else f'未通过，缺口 {len(issues)} 条')+'。',
      '逐回合 CSV/JSON、独立标签及来源哈希、诊断评分、GMO 时间匹配、V5 配对、请求用量和指标定义均位于 analysis/。不可评分标签及缺失项保持显式记录。']
    (root/'碰撞插板_V5消融报告.md').write_text('\n'.join(lines)+'\n')
    return dict(passed=not issues,episodes=len(rows),issues=issues,summary=summary)
