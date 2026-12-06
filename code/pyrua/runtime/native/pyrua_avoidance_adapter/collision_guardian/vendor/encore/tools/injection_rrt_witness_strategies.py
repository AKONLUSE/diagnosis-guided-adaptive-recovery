
from __future__ import annotations
import numpy as np
from scipy.spatial.transform import Rotation


def interaction_rejoin_index(trace,command_id,activation_index,end_index):
    
    initial=trace[activation_index]
    carried=set(initial.get('carried_bodies',[]))
    pairs={tuple(sorted(contact['bodies'])) for contact in initial.get('scene_contacts',[])}
    eligible=[activation_index]
    for index in range(activation_index+1,end_index+1):
        row=trace[index]
        if row.get('command_id')!=command_id:continue
        for contact in row.get('scene_contacts',[]):
            names=contact['bodies']
            if contact.get('force_n',0.)<.1 or tuple(sorted(names)) in pairs:continue
            moving=any(name.startswith('gripper0') or name in carried for name in names)
            other=any(not name.startswith(('robot0','gripper0')) and name not in carried for name in names)
            if moving and other:
                return eligible[-2] if len(eligible)>=2 else activation_index
        eligible.append(index)
    return end_index


def via_configurations(world,q0,qgoal,start,goal,start_rotation,goal_rotation,
                       displacement,floor_z,rng,config,style):
    
    mid_rotation=Rotation.from_rotvec(.5*Rotation.from_matrix(
        goal_rotation@start_rotation.T).as_rotvec()).as_matrix()@start_rotation
    sigmas=config.get('via_ik_seed_sigmas_rad',[0.,.06,.15])
    def solve(target,rotation,seeds):
        for seed in seeds:
            guesses=[seed if sigma==0 else seed+rng.normal(0,sigma,7) for sigma in sigmas]
            for guess in guesses:
                answer=world.ik(target,rotation,guess)
                if answer is not None:return answer
        return None
    had_first=False;metadata=dict(via_style=style)
    for scale in config.get('via_displacement_scales',[1.,.75,.55]):
        metadata['via_scale']=scale
        if style=='single-midpoint':
            point=(start+goal)/2+scale*displacement;point[2]=max(point[2],floor_z)
            metadata['via']=point.tolist()
            q=solve(point,mid_rotation,((q0+qgoal)/2,q0,qgoal))
            if q is not None:return [q],metadata
            continue
        if style not in ('endpoint-offset','offset-mid-rotation'):
            raise ValueError('UNKNOWN_INDEPENDENT_WITNESS_STYLE')
        first=start+scale*displacement;last=goal+scale*displacement
        first[2]=max(first[2],floor_z);last[2]=max(last[2],floor_z)
        metadata.update(via=first.tolist(),via_end=last.tolist())
        rotation=start_rotation if style=='endpoint-offset' else mid_rotation
        a=solve(first,rotation,(q0,))
        if a is None:continue
        had_first=True
        b=solve(last,goal_rotation,(qgoal if style=='endpoint-offset' else a,))
        if b is not None:return [a,b],metadata
    metadata['reason']='RRT_SECOND_VIA_IK_UNAVAILABLE' if had_first else 'RRT_VIA_IK_UNAVAILABLE'
    return None,metadata
