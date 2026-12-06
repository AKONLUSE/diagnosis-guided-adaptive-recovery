from collections import Counter
import csv
from datetime import datetime
import json
from pathlib import Path
import statistics

ROOT=Path(__file__).resolve().parent
from board_protocol import GROUPS
SCHEDULED=90

def read(path,default=None):
    try:return json.loads(Path(path).read_text())
    except (FileNotFoundError,json.JSONDecodeError):return default

def jsonl(path):
    if not Path(path).exists():return []
    result=[]
    for line in Path(path).read_text().splitlines():
        try:result.append(json.loads(line))
        except json.JSONDecodeError:continue
    return result

def latest_rows():
    result={}
    for r in jsonl(ROOT/'ATTEMPTS.jsonl'):result[(r['group'],r['id'])]=r
    return sorted(result.values(),key=lambda r:(GROUPS.index(r['group']),r['id']))

def merge(intervals):
    result=[]
    for a,b in sorted(intervals):
        if b<=a:continue
        if result and a<=result[-1][1]:result[-1][1]=max(result[-1][1],b)
        else:result.append([a,b])
    return result

def subtract(intervals,removed):
    output=[]
    for a,b in merge(intervals):
        pieces=[[a,b]]
        for x,y in merge(removed):
            next_parts=[]
            for l,r in pieces:
                if y<=l or x>=r:next_parts.append([l,r]);continue
                if l<x:next_parts.append([l,x])
                if y<r:next_parts.append([y,r])
            pieces=next_parts
        output.extend(pieces)
    return output

def seconds(intervals):return sum(b-a for a,b in merge(intervals))

def events(ep):
    output=[]
    for p in Path(ep).glob('program_ep*.log'):
        for row in jsonl(p):
            msg=row.get('msg','')
            for prefix,source in (('[recovery] ','recovery'),('[ENCORE_AGENT] ','terminal'),('[diagnostic] ','diagnostic')):
                if msg.startswith(prefix):
                    try:d=json.loads(msg[len(prefix):])
                    except json.JSONDecodeError:continue
                    output.append(dict(d,wall_s=float(row['t']),source=source))
                    break
    return sorted(output,key=lambda e:e['wall_s'])

def stage_intervals(records,start,end):
    stacks={k:[] for k in ('container','retreat','collision_l3','terminal_l3')}
    intervals={k:[] for k in stacks};unmatched=[]
    begins={'RECOVERY_BEGIN':'container','L2_COLLISION_RETREAT_BEGIN':'retreat','L3_COLLISION_BEGIN':'collision_l3'}
    ends={'RECOVERY_END':'container','L2_COLLISION_RETREAT_END':'retreat','L3_COLLISION_END':'collision_l3'}
    for e in records:
        code=e.get('code');t=e['wall_s']
        kind=begins.get(code);ending=ends.get(code)
        if e['source']=='terminal':
            kind='terminal_l3' if code=='START' else None
            ending='terminal_l3' if code=='END' else None
        if kind:stacks[kind].append((t,e));continue
        if ending:
            if not stacks[ending]:unmatched.append(dict(stage=ending,side='end',event=e));continue
            a,begin=stacks[ending].pop()
            if ending=='container' and begin.get('kind')!=e.get('kind'):
                unmatched.append(dict(stage=ending,side='kind_mismatch',event=e))
            a,b=max(start,a),min(end,t)
            if b>a:intervals[ending].append([a,b])
    for stage,stack in stacks.items():
        for _,e in stack:unmatched.append(dict(stage=stage,side='begin',event=e))
    intervals['local']=subtract(intervals['container'],intervals['collision_l3']+intervals['terminal_l3'])
    intervals['all_l3']=merge(intervals['collision_l3']+intervals['terminal_l3'])
    return intervals,unmatched

def token_values(usage):
    if not isinstance(usage,dict):return dict(input=None,output=None,cached=None)
    return dict(input=usage.get('prompt_tokens',usage.get('input_tokens')),
        output=usage.get('completion_tokens',usage.get('output_tokens')),
        cached=usage.get('prompt_cache_hit_tokens',usage.get('prompt_tokens_details',{}).get('cached_tokens')))

def model_requests(ep):
    ep=Path(ep);rows=[]
    for p in sorted((ep/'collision').glob('**/http_timing.json')):
        timing=read(p,{})
        usage=read(p.with_name('usage.json'),{})
        rows.append(dict(role='collision_l3',path=str(p.parent),**token_values(usage.get('usage')),
            model=usage.get('served_model'),http_status=timing.get('http_status'),latency_s=timing.get('elapsed_s'),
            source='http_attempt',usage_missing=not bool(usage.get('usage'))))
    for p in sorted(ep.glob('agent_round_*')):
        if not p.is_dir():continue
        result=read(p/'result.json',{})
        raw=read(p/'response.json',{})
        if not result.get('call_attempted') and not raw:continue
        usage=raw.get('usage') or result.get('usage')
        rows.append(dict(role='terminal_l3',path=str(p),**token_values(usage),model=raw.get('model',result.get('response_model')),
            http_status=result.get('http_status',200 if result.get('http_ok') else None),
            latency_s=result.get('latency_s'),json_ok=result.get('json_ok',False),code_valid=result.get('code_valid',False),
            source='call_attempted',usage_missing=not bool(usage)))
    return rows

def episode(row):
    ep=Path(row['artifact_dir']);t=row.get('pilot_telemetry') or read(ep/f"pilot_telemetry_ep{row['seed']}.json",{})
    ev=t.get('events',{});first=ev.get('online_start',{})
    last=ev.get(t.get('task_endpoint'),{})
    records=events(ep)
    intervals,unmatched=stage_intervals(records,first.get('unix_s',float('inf')),last.get('unix_s',float('-inf')))
    video=read(ep/f"video_ep{row['seed']}.json",{})
    board=row.get('board_insert') or read(ep/'board_summary.json',{})
    monitor=jsonl(ep/'collision/events.jsonl')
    counts=Counter(e.get('event') for e in monitor)
    requests=model_requests(ep)
    diag=[r for r in records if r['source']=='diagnostic']
    endings=[r for r in records if r['source']=='terminal' and r.get('code')=='END']
    recovery=[read(p,{}) for p in (ep/'collision').glob('event_*/recovery.json')]
    reasons=Counter()
    for r in recovery:
        if r.get('reason'):reasons[r['reason']]+=1
        retreat=r.get('retreat',{})
        if not retreat.get('completed') and retreat.get('reason'):reasons['retreat:'+retreat['reason']]+=1
        for attempt in r.get('attempts',[]):
            if attempt.get('reason'):reasons['route:'+attempt['reason']]+=1
    result=dict(group=row['group'],id=row['id'],cell=row['cell'],seed=row['seed'],suite=row['cell'].split('_')[0],
        artifact_dir=str(ep),success=bool(row.get('benchmark_success')),
        runtime_error=bool(row.get('error') or row.get('program_error') or row.get('infra_error') or row.get('returncode')),
        error=row.get('error') or row.get('program_error') or row.get('infra_error'),
        task_time_s=t.get('task_elapsed_s'),task_steps=t.get('task_physical_steps'),task_endpoint=t.get('task_endpoint'),
        task_start_wall=first.get('unix_s'),task_end_wall=last.get('unix_s'),
        task_start_step=first.get('sim_steps'),task_end_step=last.get('sim_steps'),
        success_wall=ev.get('first_native_success',{}).get('unix_s'),
        runner_wall_s=row.get('wall_s'),final_check=video.get('official_final_check_success'),
        inserted=bool(board.get('inserted')),contact=bool(board.get('contact_seen')),
        effect_check_known=(ep/'board_contacts.jsonl').is_file(),
        not_inserted_reason=None if board.get('inserted') else board.get('reason'),
        planned_insert_step=board.get('planned_insert_step'),actual_insert_step=board.get('actual_insert_step'),
        first_contact_step=board.get('first_contact_step'),max_contact_force_n=board.get('max_contact_force_n'),
        init_sim_step=board.get('initial_sim_step'),stages={k:dict(entered=bool(v),seconds=seconds(v)) for k,v in intervals.items()},
        intervals=intervals,unmatched_stage_events=unmatched,diagnostics=diag,
        gmo_event_counts=dict(counts),gmo_alarm_count=counts['GMO_ALARM'],
        retreat_entries=sum(r.get('code')=='L2_COLLISION_RETREAT_BEGIN' for r in records),
        collision_l3_entries=sum(r.get('code')=='L3_COLLISION_BEGIN' for r in records),
        terminal_l3_entries=sum(r.get('source')=='terminal' and r.get('code')=='START' for r in records),
        collision_recovery_records=recovery,collision_reasons=dict(reasons),
        terminal_end_reasons=[r.get('reason') for r in endings],model_requests=requests,
        telemetry_missing_events=t.get('missing_events'),physical_budget=row.get('physical_budget'),
        capability_violations=row.get('capability_violations',[]))
    return result

def mean(values):
    valid=[v for v in values if v is not None]
    return statistics.fmean(valid) if valid else None

def aggregate(rows):
    output={}
    original={r['id']:r for r in rows if r['group']=='original'}
    for g in GROUPS:
        rs=[r for r in rows if r['group']==g];ss=[r for r in rs if r['success']]
        d=dict(scheduled=SCHEDULED,completed=len(rs),successes=len(ss),success_rate=len(ss)/SCHEDULED,
            task_time_all_s=mean([r['task_time_s'] for r in rs]),task_time_success_s=mean([r['task_time_s'] for r in ss]),
            steps_all=mean([r['task_steps'] for r in rs]),steps_success=mean([r['task_steps'] for r in ss]),
            errors=sum(r['runtime_error'] for r in rs),inserted=sum(r['inserted'] for r in rs),
            contacts=sum(r['contact'] for r in rs),contact_successes=sum(r['contact'] and r['success'] for r in rs),
            effect_unknown=sum(not r['effect_check_known'] for r in rs),
            final_check_successes=sum(r['final_check'] is True for r in rs),
            final_check_missing=sum(r['final_check'] is None for r in rs),
            native_final_mismatches=sum(r['final_check'] is not None and r['final_check']!=r['success'] for r in rs),
            not_inserted_reasons=dict(Counter(r['not_inserted_reason'] for r in rs if not r['inserted'])),
            stages={},models={},paired={},suites={},seeds={})
        for stage in ('local','retreat','collision_l3','terminal_l3','all_l3'):
            entered=[r for r in rs if r['stages'][stage]['entered']]
            d['stages'][stage]=dict(entered_episodes=len(entered),mean_seconds=mean([r['stages'][stage]['seconds'] for r in entered]))
        for role in ('collision_l3','terminal_l3','all_l3'):
            calls=[q for r in rs for q in r['model_requests'] if role=='all_l3' or q['role']==role]
            d['models'][role]=dict(requests=len(calls),requests_per_scheduled=len(calls)/SCHEDULED,
                usage_missing=sum(c['usage_missing'] for c in calls),served_models=dict(Counter(c['model'] for c in calls)),
                input_tokens=sum(c['input'] or 0 for c in calls),output_tokens=sum(c['output'] or 0 for c in calls),
                cached_tokens=sum(c['cached'] or 0 for c in calls),cached_missing=sum(c['cached'] is None for c in calls),
                http_latency_mean_s=mean([c['latency_s'] for c in calls]))
        pairs=[(original[r['id']],r) for r in rs if r['id'] in original]
        of=[(a,b) for a,b in pairs if not a['success']];os=[(a,b) for a,b in pairs if a['success']]
        d['paired']=dict(paired=len(pairs),original_failures=len(of),recovered=sum(b['success'] for _,b in of),
            original_successes=len(os),retained=sum(b['success'] for _,b in os),
            gained_ids=[b['id'] for a,b in of if b['success']],lost_ids=[b['id'] for a,b in os if not b['success']])
        for key,values in (('suite',('obj','spa','goal')),('seed',(51,52,53))):
            for val in values:
                sub=[r for r in rs if r[key]==val]
                d['suites' if key=='suite' else 'seeds'][str(val)]=dict(n=len(sub),successes=sum(r['success'] for r in sub),scheduled=SCHEDULED//3)
        output[g]=d
    base=output['original']['success_rate']
    for d in output.values():d['delta_sr_pp']=100*(d['success_rate']-base)
    return output

def export(root=None, attempts=None, scheduled=90):
    global ROOT, SCHEDULED
    if root is not None:ROOT=Path(root)
    SCHEDULED=scheduled
    rows=[episode(r) for r in (latest_rows() if attempts is None else attempts)]
    folder=ROOT/'analysis';folder.mkdir(exist_ok=True)
    (folder/'episodes.json').write_text(json.dumps(rows,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    summary=aggregate(rows)
    (folder/'metrics.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    scalar=['group','id','suite','seed','success','runtime_error','task_time_s','task_steps','task_endpoint',
        'inserted','contact','not_inserted_reason','planned_insert_step','actual_insert_step','first_contact_step',
        'final_check','gmo_alarm_count','retreat_entries','collision_l3_entries','terminal_l3_entries','artifact_dir']
    with (folder/'episodes.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=scalar);w.writeheader();w.writerows({k:r.get(k) for k in scalar} for r in rows)
    return rows,summary

if __name__=='__main__':
    rows,summary=export()
    print(json.dumps({g:{k:d[k] for k in ('completed','successes','task_time_all_s','errors')} for g,d in summary.items()}))
