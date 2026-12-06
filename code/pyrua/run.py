
from __future__ import annotations
import argparse,hashlib,importlib.util,json,os,subprocess,sys,time
from pathlib import Path

ROOT=Path(__file__).resolve().parent
REPO=ROOT/'runtime/native';WORK=REPO/'pyrua_avoidance_adapter'
PYTHON=sys.executable
ROBOSUITE=os.environ.get('PYRUA_ROBOSUITE_ROOT', str(ROOT/'runtime/robosuite141'))
os.environ.setdefault('LIBERO_CONFIG_PATH',str(ROOT/'config/libero'))
sys.path[:0]=[str(WORK),ROBOSUITE,str(REPO/'rpent'),str(REPO/'vendor')]
from collision_guardian.common import read_json,write_json,timestamp
from collision_guardian.jobs import process_identity,read_jsonl

def load_launcher():
    p=WORK/'scripts/run_online_handoff.py'
    spec=importlib.util.spec_from_file_location('native_online_launcher',p)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

def hashes(repo):
    names=subprocess.check_output(['git','ls-files','-z'],cwd=repo).split(b'\0')
    return {os.fsdecode(p):hashlib.sha256((repo/os.fsdecode(p)).read_bytes()).hexdigest()
        for p in names if p and (repo/os.fsdecode(p)).is_file()}

def analyze_handoff(case):
    events=read_jsonl(case/'collision/task_endpoint/main_planner_handoff.jsonl')
    tools=read_jsonl(case/'tool_events.jsonl')
    tickets=[]
    for yielded in [e for e in events if e['event']=='BRIDGE_VLA_TOOL_YIELDED']:
        ident=yielded['ticket_id'];related=[x for x in events if x.get('ticket_id')==ident]
        request=next((x for x in related if x['event']=='BRIDGE_MAIN_REPLAN_REQUEST'),None)
        response=next((x for x in related if x['event']=='BRIDGE_MAIN_REPLAN_RESPONSE'),None)
        returned=next((x for x in tools if x['event']=='TOOL_RETURNED' and x.get('monotonic_s',0)>=yielded['monotonic_s']),None)
        next_action=next((x for x in tools if response and x['event']=='TOOL_CALL'
            and x['monotonic_s']>response['monotonic_s'] and x['name']!='segment'),None)
        next_return=next((x for x in tools if next_action and x['event']=='TOOL_RETURNED'
            and x.get('command_id')==next_action['command_id']),None)
        executed=bool(next_action and next_return and next_return.get('native_step_end',0)>next_action.get('native_step_start',0))
        tickets.append(dict(ticket_id=ident,native_step=yielded['native_step'],tool_returned=bool(returned),
            fresh_main_request=bool(request),main_response=bool(response),
            latest_image_count=len(request.get('images',[])) if request else 0,
            next_action=None if next_action is None else dict(name=next_action['name'],parameters=next_action.get('parameters'),
                native_step_start=next_action.get('native_step_start')),
            next_action_executed=executed,
            handoff_verified=bool(returned and request and response and executed)))
    value=dict(vla_cancelled=sum(x['event']=='BRIDGE_CANCEL_VLA' for x in events),
        yielded=len(tickets),main_requests=sum(x['event']=='BRIDGE_MAIN_REPLAN_REQUEST' for x in events),
        main_responses=sum(x['event']=='BRIDGE_MAIN_REPLAN_RESPONSE' for x in events),
        main_errors=[x for x in events if x['event']=='BRIDGE_MAIN_REPLAN_ERROR'],
        verified=sum(x['handoff_verified'] for x in tickets),tickets=tickets)
    write_json(case/'bridge_handoff_analysis.json',value);return value

def main():
    
    from run_paired import main as paired_main
    paired_main()


if __name__ == '__main__':
    main()
