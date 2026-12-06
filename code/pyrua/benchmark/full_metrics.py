
from pathlib import Path
import json


def optional(path):
    try:return json.loads(Path(path).read_text())
    except (OSError,ValueError):return {}


def rows(path):
    result=[]
    try:
        for line in Path(path).read_text().splitlines():
            try:result.append(json.loads(line))
            except ValueError:continue  
    except OSError:pass
    return result


def usage_sum(usages):
    known=[u for u in usages if isinstance(u,dict)]
    return dict(reported_calls=len(known),input_tokens=sum(int(u.get('input_tokens',u.get('prompt_tokens',0)) or 0) for u in known),
        output_tokens=sum(int(u.get('output_tokens',u.get('completion_tokens',0)) or 0) for u in known),
        cached_input_tokens=sum(int(u.get('cache_read_tokens',(u.get('prompt_tokens_details') or {}).get('cached_tokens',0)) or 0) for u in known))


def collect(case):
    case=Path(case);agent_dir=case/'evidence/recovery_agent'
    main=[optional(p) for p in sorted((case/'planner_requests').glob('response_*.json'))]
    agent=[optional(p) for p in sorted(agent_dir.glob('agent_round_*/result.json'))]
    events=rows(case/'tool_events.jsonl');requests={e['index']:e for e in events if e.get('event')=='MAIN_MODEL_REQUEST'}
    main_wait=sum(max(0.,e['monotonic_s']-requests[e['index']]['monotonic_s']) for e in events
        if e.get('event') in ('MAIN_MODEL_RESPONSE','MAIN_MODEL_ERROR') and e.get('index') in requests)
    collision=[]
    for p in (case/'collision').rglob('collision_model_calls.jsonl'):collision.extend(rows(p))
    return dict(initial_fingerprint=optional(case/'evidence/initial_pair.json').get('fingerprint'),
        main=dict(api_responses=len(main),model_wait_s=round(main_wait,3),usage=usage_sum([r.get('usage') for r in main])),
        terminal=dict(api_rounds=len(agent),model_wait_s=round(sum(r.get('latency_s',0.) for r in agent),3),usage=usage_sum([r.get('usage') for r in agent])),
        collision=dict(api_calls=len(collision),model_wait_s=round(sum(r.get('duration_s',0.) for r in collision),3),usage=usage_sum([r.get('usage') for r in collision])))
