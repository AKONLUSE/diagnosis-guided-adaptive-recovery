
from __future__ import annotations
from pathlib import Path
import os
import numpy as np

PHASE_DISTANCE_TOLERANCE_M=.03
GOAL_MARGIN_M=.02
GEOMETRY_POLICY='transport-first-phase-tolerance-3cm-v10'

def select_segment(initial_eef,a,b,width):
    
    start,source,goal=(np.asarray(v,float)[:2] for v in (initial_eef,a,b))
    pre_mid=(start+source)/2
    pre_source=float(np.linalg.norm(pre_mid-source))
    pre_goal=float(np.linalg.norm(pre_mid-goal))
    pre_length=float(np.linalg.norm(source-start))
    ab_length=float(np.linalg.norm(goal-source))
    half_width=float(width)/2;threshold=half_width+GOAL_MARGIN_M
    def allowed(distance):
        return distance+PHASE_DISTANCE_TOLERANCE_M+1e-9>=threshold
    post_allowed=ab_length>=.001 and allowed(ab_length/2)
    pre_allowed=pre_length>=.001 and allowed(pre_source) and allowed(pre_goal)
    result=dict(pre_center_xy=pre_mid.tolist(),pre_source_distance_m=pre_source,
        pre_goal_distance_m=pre_goal,ab_length_m=ab_length,
        post_center_xy=((source+goal)/2).tolist(),post_source_distance_m=ab_length/2,
        post_goal_distance_m=ab_length/2,eef_head_width_m=float(width),
        eef_head_half_width_m=half_width,goal_margin_m=GOAL_MARGIN_M,
        distance_threshold_m=threshold,phase_distance_tolerance_m=PHASE_DISTANCE_TOLERANCE_M,
        effective_phase_threshold_m=max(0.,threshold-PHASE_DISTANCE_TOLERANCE_M),
        post_nominal_shortfall_m=max(0.,threshold-ab_length/2),
        pre_source_nominal_shortfall_m=max(0.,threshold-pre_source),
        pre_goal_nominal_shortfall_m=max(0.,threshold-pre_goal),
        post_distance_eligible=bool(post_allowed),pre_distance_eligible=bool(pre_allowed),
        pre_requires_both_source_and_goal=True)
    if post_allowed:phase,p,q='POST_GRASP',source,goal
    elif pre_allowed:phase,p,q='PRE_GRASP',start,source
    else:return dict(result,status='SKIPPED',reason='NO_PHASE_WITHIN_3CM_DISTANCE_TOLERANCE',phase=None)
    from collision_guardian.vendor.encore.tools.floating_board_scenarios import board_rotation
    normal=np.r_[(q-p)/np.linalg.norm(q-p),0.]
    rotation,quat=board_rotation(normal)
    return dict(result,status='READY',reason=None,phase=phase,
        segment_start_xy=p.tolist(),segment_end_xy=q.tolist(),center_xy=((p+q)/2).tolist(),
        normal=normal.tolist(),rotation=rotation.tolist(),quat_wxyz=quat.tolist())

def install():
    from collision_guardian import ab_midpoint_board
    ab_midpoint_board.select_segment=select_segment
    ab_midpoint_board.GEOMETRY_POLICY=GEOMETRY_POLICY

def install_launcher(launcher,root):
    
    root=Path(root)
    original_spawn=launcher.Services.spawn
    def spawn(services,name,command,**kwargs):
        command=list(command)
        if '-m' in command and command[command.index('-m')+1]=='collision_guardian.env_server':
            command[command.index('-m')+1]='bridge_env'
            env=dict(kwargs.get('env') or services.env)
            env['PYTHONPATH']=str(root)+os.pathsep+env['PYTHONPATH'];kwargs['env']=env
        return original_spawn(services,name,command,**kwargs)
    launcher.Services.spawn=spawn
    original_write=launcher.write_json
    def write_json(path,value,**kwargs):
        if Path(path)==root/'MANIFEST.json':
            value=dict(value,geometry_policy=GEOMETRY_POLICY,
                phase_distance_tolerance_m=PHASE_DISTANCE_TOLERANCE_M,
                goal_margin_m=GOAL_MARGIN_M,pre_requires_both_source_and_goal=True,
                insertion_contract='transport-first; compare distance+3cm against half-head-width+2cm; '
                    'pre-grasp checks both A and B; fixed midpoint and segment normal; '
                    'private-GT stage; original no-penetration and height fitting unchanged')
        return original_write(path,value,**kwargs)
    launcher.write_json=write_json
