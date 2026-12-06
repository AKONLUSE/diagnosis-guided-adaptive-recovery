
import argparse
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import time

ROOT=Path(__file__).resolve().parent


def records(path):
    if not path.is_file():return []
    return [json.loads(s) for s in path.read_text().splitlines() if s.strip()]


def native_outcome(folder):
    text=(folder/'run.log').read_text(errors='replace') if (folder/'run.log').exists() else ''
    states=folder/'states.json'
    state_terms=[]
    if states.exists():
        data=json.loads(states.read_text())
        def walk(value):
            if isinstance(value,dict):
                log=value.get('log')
                result=value.get('result')
                if not isinstance(result,dict) and isinstance(log,dict):
                    result=log.get('result')
                if isinstance(result,dict) and 'libero_terminated' in result:
                    state_terms.append(result['libero_terminated'] is True)
                for child in value.values():walk(child)
            elif isinstance(value,list):
                for child in value:walk(child)
        walk(data)
    term=any(state_terms) if state_terms else bool(re.search(r'libero_terminated\s*(?::|==)\s*true',text,re.I))
    source='native_state_results' if state_terms else 'baseline_run_log_convention'
    finish=re.findall(r"FINISH called: .*?'status': '(\w+)'",text)
    avoid=records(folder/'avoidance.jsonl')
    guardian=records(folder/'guardian.jsonl')
    return dict(terminated=term,success=term,official_source=source,
        finish=finish[-1] if finish else None,
        avoidance_started=sum(x.get('event')=='AVOIDANCE_BEGIN' for x in avoid),
        avoidance_recovered=sum(x.get('event')=='AVOIDANCE_FINISH' and x.get('result',{}).get('status')=='recovered' for x in avoid),
        regrasp_started=sum(x.get('code',x.get('event'))=='REGRASP_BEGIN' for x in guardian),
        replace_started=sum(x.get('code',x.get('event'))=='REPLACE_BEGIN' for x in guardian))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('manifest',type=Path)
    parser.add_argument('arm')
    parser.add_argument('start_index',type=int,nargs='?',default=0)
    args=parser.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9_-]+',args.arm):raise ValueError('plain new arm/tag required')
    schedule=json.loads(args.manifest.read_text())
    if len({x['id'] for x in schedule})!=len(schedule):raise ValueError('duplicate manifest IDs')
    result_root=ROOT/'results';result_root.mkdir(exist_ok=True)
    summary=result_root/('battery_'+args.arm+'.jsonl')
    if args.start_index==0 and summary.exists():raise FileExistsError(summary)
    for index,entry in enumerate(schedule):
        if index<args.start_index:continue
        env=dict(os.environ)
        env.setdefault('PLANNER_ENV','/media/dist4T_2/smbu/pyrua_goal_repro_20261020/planner_ds.env')
        env.setdefault('MODEL','openai-chat:deepseek-v4.1-flash')
        env.setdefault('USE_PROXY','0')
        kind=entry.get('kind') or ''
        trigger=entry.get('trigger') or ''
        env.update(DISTURB_KIND=kind,DISTURB_TARGET=entry.get('target',''),
            DISTURB_TRIGGER='' if trigger in ('clean','held') else trigger,
            DISTURB_SEED=str(entry.get('dseed',700)),
            DISTURB_RECEPTACLE=entry.get('receiver','') if kind.startswith('receptacle') else '',
            DISTURB_REC_EEF_MIN='0.06' if kind.startswith('receptacle') else '')
        row=None
        for attempt in (1,2):
            tag='%s_i%03d_a%d'%(args.arm,index,attempt)
            env['RUN_TAG']=tag
            started=time.time()
            run_log=result_root/(tag+'.wrapper.log')
            with run_log.open('x') as log:
                proc=subprocess.Popen(['bash',str(ROOT/'run_one.sh'),str(entry['task']),str(entry.get('seed',0))],
                    env=env,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                try:code=proc.wait(timeout=2200)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid,signal.SIGTERM)
                    try:code=proc.wait(timeout=20)
                    except subprocess.TimeoutExpired:
                        os.killpg(proc.pid,signal.SIGKILL);code=proc.wait()
            dirs=sorted(p for p in result_root.glob(tag+'_*') if p.is_dir())
            if len(dirs)!=1:raise RuntimeError('one uniquely tagged episode folder required')
            folder=dirs[0]
            (folder/'manifest_entry.json').write_text(json.dumps(entry,indent=2))
            outcome=native_outcome(folder)
            text=(folder/'run.log').read_text(errors='replace') if (folder/'run.log').exists() else run_log.read_text(errors='replace')
            infra=not outcome['terminated'] and bool(re.search(
                r'Model token limit|ModelHTTPError|Request timed out|Connection error|GMO needs|GMO_INPUT_UNAVAILABLE',text))
            row=dict(i=index,id=entry['id'],arm=args.arm,attempt=attempt,exit=code,
                     infra_error=infra,valid_task_outcome=not infra,wall_s=round(time.time()-started,2),
                     run_dir=str(folder),**outcome)
            if not infra or attempt==2:break
        with summary.open('a') as log:log.write(json.dumps(row)+'\n')
        print(json.dumps(row),flush=True)
    print('BATTERY DONE',summary,flush=True)


if __name__=='__main__':main()
