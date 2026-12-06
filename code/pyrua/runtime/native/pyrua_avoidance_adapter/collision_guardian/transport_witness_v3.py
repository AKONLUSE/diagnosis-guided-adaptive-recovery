
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation,Slerp
from .common import read_json,write_json
from .object_trajectory import state_row,pose_error


def compact_route_points(start,target,scene,cloud,direction):
    
    center=np.asarray(scene['center']);rotation=np.asarray(scene['rotation']);size=scene['board_size_m']
    offsets=cloud-start[:3,3];low=offsets.min(axis=0);high=offsets.max(axis=0)
    a,b=start[:3,3].copy(),target[:3,3].copy()
    if direction=='over':
        a[2]=b[2]=max(a[2],b[2],center[2]+size[2]/2+.03-low[2])
    elif direction=='under':
        a[2]=b[2]=min(a[2],b[2],center[2]-size[2]/2-.03-high[2])
    else:
        tangent=rotation[:,0];extent=float(np.max(np.abs(offsets@tangent)))
        side=float(center@tangent)+(1 if direction=='left' else -1)*(size[0]/2+extent+.03)
        a+=(side-float(a@tangent))*tangent;b+=(side-float(b@tangent))*tangent
        a[2]=b[2]=max(a[2],b[2])
    return [a,b,target[:3,3].copy()]


def route_points(start,target,scene,cloud,direction):
    center=np.asarray(scene['center']);rotation=np.asarray(scene['rotation']);size=scene['board_size_m']
    offsets=cloud-start[:3,3]
    
    
    
    
    offsets=np.r_[offsets,offsets@(target[:3,:3]@start[:3,:3].T).T]
    low=np.min(offsets,axis=0);high=np.max(offsets,axis=0)
    normal=rotation[:,1];projected=offsets@normal
    a,b=start[:3,3].copy(),target[:3,3].copy()
    origin=float(center@normal);near=origin-size[1]/2-float(projected.max())-.03
    far=origin+size[1]/2-float(projected.min())+.03
    a_n,b_n=float(a@normal),float(b@normal)
    if a_n<=b_n:
        a+=(min(a_n,near)-a_n)*normal;b+=(max(b_n,far)-b_n)*normal
    else:
        a+=(max(a_n,far)-a_n)*normal;b+=(min(b_n,near)-b_n)*normal
    safe_start,safe_target=a.copy(),b.copy()
    if direction=='over':
        z=max(a[2],b[2],center[2]+size[2]/2+.03-low[2]);a[2]=b[2]=z
    elif direction=='under':
        z=min(a[2],b[2],center[2]-size[2]/2-.03-high[2]);a[2]=b[2]=z
    else:
        tangent=rotation[:,0];extent=float(np.max(np.abs(offsets@tangent)))
        side=float(center@tangent)+(1 if direction=='left' else -1)*(size[0]/2+extent+.03)
        a+=(side-float(a@tangent))*tangent;b+=(side-float(b@tangent))*tangent
        a[2]=b[2]=max(a[2],b[2])
    points=[safe_start,a,b,safe_target,target[:3,3].copy()]
    route=[];previous=start[:3,3]
    for point in points:
        if np.linalg.norm(point-previous)>1e-6:route.append(point);previous=point
    if not route:route=[target[:3,3].copy()]
    return route


def target_site_rotation(target_body,current_body,current_site):
    
    
    return np.asarray(target_body)@np.asarray(current_body).T@np.asarray(current_site)


def tool_for_payload(payload_pose,tool_to_payload):
    return np.asarray(payload_pose)@np.linalg.inv(np.asarray(tool_to_payload))


def suffix_pose(mode,row,payload,gripper,attachment):
    source_hold=row['hold_gt']
    if mode=='payload' and gripper>0 and source_hold.get('confirmed') and payload in source_hold.get('bodies',[]):
        return tool_for_payload(row['object_poses'][payload],attachment)
    return np.asarray(row['eef_pose'])


def later_clear_rejoin(ref,scene,blocked):
    





    early=scene['rejoin_index'];end=ref['transport']['end'];payload=scene['payload'];last=None
    for index in range(early,end+1):
        hold=ref['W'][index]['hold_gt']
        if not hold.get('confirmed') or payload not in hold.get('bodies',[]):return None
        if blocked(index):last=index
    if last is None or last>=end:return None
    return min(end,max(early+1,last+2))


def witness(reference_path,scenario_path,direction,out,continuation='eef',rejoin_policy='early',route_policy='compact'):
    from .native import NativeConfig,NativeRobot
    from .evaluator import EvidenceSession
    from .vendor.encore.tools.collision_scenarios import restore_snapshot
    from .object_workflow import read_rows
    from .gt_state import geometry_state
    ref,scene=read_json(reference_path),read_json(scenario_path);out=Path(out);out.mkdir(parents=True,exist_ok=False)
    robot=NativeRobot(NativeConfig.load(ref['source']['config']));evidence=None
    result=dict(verified=False,direction=direction,scenario_sha256=scene['sha256'],task_certified=False,
                full_substep_audit=True,continuation=continuation+'-reference-poses-v3',phase='PREFIX',
                rejoin_policy=rejoin_policy,route_policy=route_policy,artifact_directory=str(out.resolve()))
    try:
        restore_snapshot(robot,ref['source']['snapshot']);robot.bind_primitives();evidence=EvidenceSession(robot,out,scenario=scene)
        raw=read_rows(Path(ref['source']['reference'])/'reference_steps.jsonl')
        injector=evidence.session.injector
        if scene.get('activation_policy'):
            
            
            for row in raw[1:]:
                injector.before_action(np.zeros(7),{})
                if injector.placed or robot.terminated:break
                robot.step_raw(row['native_action'])
        else:
            for row in raw[1:scene['activation_step']+1]:robot.step_raw(row['native_action'])
        injector.before_action(np.zeros(7),{})
        if not injector.placed:raise ValueError('WITNESS_ACTIVATION_FAILED')
        result['phase']='BYPASS'
        current=state_row(robot);payload=scene['payload'];end=scene['rejoin_index']
        start=np.asarray(current['eef_pose']);validator=injector.validator
        site=robot.env.env.robots[0].eef_site_id
        site=int(next(iter(site.values()))) if isinstance(site,dict) else int(site)
        current_site=np.asarray(robot.env.env.sim.data.site_xmat[site]).reshape(3,3).copy()
        rotation=np.asarray(scene['rotation'])
        probes=np.vstack((np.zeros((1,3)),.006*rotation.T,-.006*rotation.T))
        def near_board(index):
            pose=np.asarray(ref['W'][index]['eef_pose'])
            turn=target_site_rotation(pose[:3,:3],start[:3,:3],current_site)
            return any(validator.goal_overlaps(pose[:3,3]+offset,start[:3,3],[payload],turn) for offset in probes)
        later=later_clear_rejoin(ref,scene,near_board)
        result.update(original_rejoin_index=end,later_clear_rejoin_index=later,rejoin_probe_padding_m=.006)
        if rejoin_policy=='late':
            if later is None:raise ValueError('WITNESS_NO_LATER_CLEAR_REJOIN')
            end=later
        target=np.asarray(ref['W'][end]['eef_pose'])
        geometry=geometry_state(robot);cloud=np.asarray(geometry['tool_points_world']+geometry.get('payload_points_world',[]),float)
        builder=compact_route_points if route_policy=='compact' else route_points
        route=builder(start,target,scene,cloud,direction);bounds=np.asarray(current['workspace'])
        if any(np.any(p<bounds[0]) or np.any(p>bounds[1]) for p in route):raise ValueError('WITNESS_ROUTE_OUTSIDE_WORKSPACE')
        
        
        initial=start[:3,3].copy();initial_rotation=start[:3,:3].copy()
        for leg,point in enumerate(route):
            next_rotation=start[:3,:3] if leg<len(route)-1 else target[:3,:3]
            turn=Slerp([0,1],Rotation.from_matrix([initial_rotation,next_rotation]))
            count=max(2,int(np.ceil(np.linalg.norm(point-initial)/.01)))
            for f in np.linspace(0,1,count+1):
                pose=initial+(point-initial)*f
                if validator.goal_overlaps(pose,start[:3,3],[payload],target_site_rotation(turn(f).as_matrix(),start[:3,:3],current_site)):
                    raise ValueError('WITNESS_PATH_BOARD_INTERSECTION')
            initial=point;initial_rotation=next_rotation
        for leg,point in enumerate(route):
            robot.move_pose('arm',point,start[:3,:3] if leg<len(route)-1 else target[:3,:3],seconds=4.,pos_tol=.006)
            if robot.terminated:break
            if payload not in state_row(robot)['hold_gt']['bodies']:raise ValueError('WITNESS_PAYLOAD_LOST')
            if injector.audit.contact_samples:raise ValueError('WITNESS_BOARD_CONTACT')
        if not robot.task_success:
            result['phase']='REJOIN'
            distance,angle=pose_error(state_row(robot)['eef_pose'],target)
            if distance>.012 or angle>.05:raise ValueError('WITNESS_REJOIN_NOT_CONVERGED')
            
            
            
            actual=state_row(robot)
            attachment=np.linalg.inv(np.asarray(actual['eef_pose']))@np.asarray(actual['object_poses'][payload])
            result.update(phase='CONTINUATION',bypass_completed=True)
            for index in range(end+1,len(ref['W'])):
                if robot.terminated:break
                target=np.asarray(ref['W'][index]['eef_pose']);command=raw[index]['native_action']
                robot._grip_cmd=float(command[-1])
                if continuation=='raw':
                    robot.step_raw(command)
                    if injector.audit.contact_samples:raise ValueError('WITNESS_BOARD_CONTACT')
                    continue
                target=suffix_pose(continuation,ref['W'][index],payload,robot._grip_cmd,attachment)
                for _ in range(4):
                    error=target[:3,3]-robot.get_cartesian()
                    turn=Rotation.from_matrix(target[:3,:3]@robot.get_tool_rotation().T).as_rotvec()
                    robot._step_env(np.clip(error/.05,-.4,.4),np.clip(turn/.10,-.8,.8))
                    if robot.terminated or (np.linalg.norm(error)<.006 and np.linalg.norm(turn)<.04):break
                if injector.audit.contact_samples:raise ValueError('WITNESS_BOARD_CONTACT')
        
        
        terminal_convergence=0
        result['phase']='TERMINAL_CONVERGENCE'
        if not robot.terminated and robot._grip_cmd>0:
            final_payload=np.asarray(ref['W'][-1]['object_poses'][payload])
            for _ in range(40):
                if robot.terminated:break
                actual=state_row(robot)
                if payload not in actual['hold_gt']['bodies']:break
                actual_tool=np.asarray(actual['eef_pose']);actual_payload=np.asarray(actual['object_poses'][payload])
                coupling=np.linalg.inv(actual_tool)@actual_payload
                target=tool_for_payload(final_payload,coupling)
                error=target[:3,3]-robot.get_cartesian()
                turn=Rotation.from_matrix(target[:3,:3]@robot.get_tool_rotation().T).as_rotvec()
                robot._step_env(np.clip(error/.05,-.2,.2),np.clip(turn/.1,-.4,.4));terminal_convergence+=1
                if injector.audit.contact_samples:raise ValueError('WITNESS_BOARD_CONTACT')
        result['terminal_convergence_steps']=terminal_convergence
        settling=0
        result['phase']='RELEASE_SETTLING'
        if not robot.terminated and robot._grip_cmd<=0:
            for _ in range(20):
                if robot.terminated:break
                robot._step_env(np.zeros(3),np.zeros(3));settling+=1
                if injector.audit.contact_samples:raise ValueError('WITNESS_BOARD_CONTACT')
        result['release_settling_steps']=settling
        result.update(official_success=bool(robot.env.check_success()),route=[p.tolist()for p in route],rejoin_index=end,phase='COMPLETE')
    except Exception as exc:result['error']=type(exc).__name__+': '+str(exc)[:400]
    finally:
        if evidence is not None:
            audit=evidence.session.injector.audit.summary()
            try:result['diagnostic']=evidence.finish()
            except Exception as exc:result['artifact_error']=str(exc)[:300]
            result.update(substep_audit=audit,verified=bool(result.get('official_success') and not result.get('error') and not result.get('artifact_error') and audit['physics_substeps']>0 and audit['board_contact_substeps']==0))
        result['sim_steps']=int(robot.sim_steps);robot.shutdown();write_json(out/'witness.json',result)
    return result
