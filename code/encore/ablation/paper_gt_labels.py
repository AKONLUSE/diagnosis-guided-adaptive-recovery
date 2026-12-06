from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re
import numpy as np

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'analysis/blind_audit'

def lines(path):
    if not path.exists():return []
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]

def infer(ep, seed):
    raw=lines(ep/'gt'/f'gt_trace_ep{seed}.jsonl')
    meta=next((r for r in raw if r.get('kind')=='meta'),{})
    clock=json.loads((ep/'gt'/f'clock_ep{seed}.json').read_text())
    states={}
    for r in raw:
        if 'sim_steps' in r and r['sim_steps'] not in states:states[r['sim_steps']]=r
    order=sorted(states)
    if len(order)<3:return dict(status='unscorable',reason='insufficient_GT')
    init=order[0];pos={s:i for i,s in enumerate(order)}
    gt=[states[s] for s in order]
    xyz=np.array([x['eef'] for x in gt]);grip=np.array([x['grip'] for x in gt]);gap=np.array([x['gap'] for x in gt])
    interest=meta.get('obj_of_interest') or []
    target=next((b for o in interest[:1] for b in gt[0].get('bodies',{}) if b==o or b.startswith(o+'_')),None)
    obj=np.array([x['bodies'][target][:3] for x in gt]) if target and all(target in x.get('bodies',{}) for x in gt) else None
    closed=grip>0
    segments=[];a=None
    for i,isclosed in enumerate(closed):
        if isclosed and a is None:a=i
        if a is not None and (not isclosed or i==len(closed)-1):
            segments.append((a,i if not isclosed else i+1));a=None
    candidates=[]
    if obj is not None:
        for a,b in segments:
            if np.linalg.norm(xyz[a]-obj[a])>.17:continue
            for i in range(a+2,b-2):
                if all(gap[j]<=.005 and xyz[j,2]-xyz[a,2]>=.025 and np.linalg.norm(obj[j]-obj[a])<=.008 for j in range(i,i+3)):
                    candidates.append(dict(fault='grasp_not_established',role='target',onset=order[i],end=order[min(b,len(gt)-1)],
                        onset_index=i,context_index=a,source='closed_empty_lift_without_target',needs_review=False));break
            held=None
            for i in range(a+5,b):
                if held is None:
                    j=max(a,i-5)
                    if (obj[i,2]-obj[0,2]>.020 and np.linalg.norm(obj[i]-obj[j])>.008
                        and np.linalg.norm((obj[i]-obj[j])-(xyz[i]-xyz[j]))<.015):held=i
                elif (np.linalg.norm(obj[i]-xyz[i])-np.linalg.norm(obj[held]-xyz[held])>.035
                      and obj[held,2]-obj[i,2]>.015):
                    candidates.append(dict(fault='holding_lost',role='target',onset=order[i],end=order[min(b,len(gt)-1)],
                        onset_index=i,context_index=held,source='GT_comotion_then_closed_grip_separation_and_drop',needs_review=False));break
    contacts=lines(ep/'board_contacts.jsonl')
    robot_steps=set();other_steps=set();contact_details={}
    for rec in contacts:
        s=init+int(rec['episode_step'])
        for c in rec.get('contacts',[]):
            if float(c.get('normal_force_n',0))<1.:continue
            body=c.get('body','')
            if body.startswith(('robot','gripper')):
                robot_steps.add(s);contact_details.setdefault(s,[]).append(c)
            else:other_steps.add(s)
    if robot_steps:
        first=min(robot_steps);last=first
        while last+1 in robot_steps:last+=1
        onset_index=int(np.searchsorted(order,first));onset_index=min(onset_index,len(order)-1)
        end_index=min(int(np.searchsorted(order,last+1)),len(order)-1)
        previous_closed=[(a,b) for a,b in segments if a<onset_index]
        prior_uncertain=False
        if previous_closed:
            a,b=previous_closed[-1];i=min(onset_index,b-1)
            held=False
            if obj is not None and i>a+2:
                for j in range(a+3,i+1):
                    k=max(a,j-5)
                    if (obj[j,2]-obj[0,2]>.020 and np.linalg.norm(obj[j]-obj[k])>.008
                        and np.linalg.norm((obj[j]-obj[k])-(xyz[j]-xyz[k]))<.015):held=True;break
            prior_uncertain=not held
        candidates.append(dict(fault='collision',role='robot_motion',onset=order[onset_index],end=order[end_index],
            onset_index=onset_index,context_index=max(0,onset_index-12),source='robot_obstacle_contact_GT_force_ge_1N',
            contact_first_step=first,contact_last_step=last,contact_bodies=sorted({c['body'] for c in contact_details[first]}),
            earlier_object_contact=any(s<first for s in other_steps),prior_grasp_uncertain=prior_uncertain,needs_review=False))
    if not candidates:
        return dict(status='unscorable',reason='no_independently_established_first_fault',language=meta.get('language'),
                    target_body=target,trace_steps=len(order),robot_contact=bool(robot_steps))
    candidate=min(candidates,key=lambda x:(x['onset'],0 if x['fault']=='collision' else 1))
    i=candidate.pop('onset_index');ci=candidate.pop('context_index')
    endi=pos[candidate['end']]
    early=max(0,i-1)
    candidate.update(status='candidate',language=meta.get('language'),target_body=target,trace_steps=len(order),
        onset_earliest_wall=clock['gt_wall_origin']+float(gt[early]['t']),
        onset_latest_wall=clock['gt_wall_origin']+float(gt[i]['t']),
        end_wall=clock['gt_wall_origin']+float(gt[endi]['t']),
        frame_steps=[order[ci],order[i],order[min(len(order)-1,i+4)],order[endi]],
        evidence=dict(eef_at_onset=xyz[i].tolist(),grip_at_onset=float(grip[i]),gap_at_onset=float(gap[i]),
                      target_at_onset=obj[i].tolist() if obj is not None else None),
        pending_review=False)
    if candidate['end_wall']<=candidate['onset_latest_wall']:
        candidate.update(status='unscorable',reason='contact_window_too_short_for_reliable_temporal_order')
    if candidate.get('earlier_object_contact'):
        candidate.update(status='unscorable',reason='earlier_object_contact_makes_first_fault_ambiguous')
    if candidate.get('prior_grasp_uncertain'):
        candidate.update(status='unscorable',reason='prior_closed_grasp_without_independent_attachment_confirmation')
    return candidate
