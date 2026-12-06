




from __future__ import annotations

from itertools import product
import time
import numpy as np

from collision_guardian.vendor.encore.tools.floating_board_detection import clock_fields, DualViewRecorder, write_json

CLEARANCE_M = .03
TRACKING_ALLOWANCE_M = .015
GOAL_CONTACT_REGION_M = .05
MAX_WAYPOINTS = 2
PAYLOAD_DRIFT_M = .04


def geom_corners(sim, geom):
    m, d = sim.model, sim.data
    kind = int(m.geom_type[geom])
    half = np.asarray(m.geom_size[geom], float).copy()
    offset = np.zeros(3)
    if kind == 2:
        half[:] = half[0]
    elif kind in (3, 5):
        half = np.array([half[0], half[0], half[1] + (half[0] if kind == 3 else 0.)])
    elif kind == 7:
        aabb = np.asarray(m.geom_aabb[geom], float)
        offset, half = aabb[:3], aabb[3:]
    rotation = np.asarray(d.geom_xmat[geom]).reshape(3, 3)
    corners = offset + np.array(list(product((-1., 1.), repeat=3))) * half
    return corners @ rotation.T + np.asarray(d.geom_xpos[geom])


def tool_offsets(robot, validator, eef, carried):
    m = validator.sim.model
    chunks = []
    for geom in validator.physical:
        name = m.body(int(m.geom_bodyid[geom])).name or ''
        if name.startswith('gripper0') or name in carried:
            chunks.append(geom_corners(validator.sim, geom) - eef)
    if not chunks:
        raise ValueError('TOOL_ENVELOPE_UNAVAILABLE')
    return np.concatenate(chunks)


def _numeric_cache(value, depth=0):
    if isinstance(value,np.ndarray):
        return dict(kind='array',dtype=str(value.dtype),value=value.tolist())
    if isinstance(value,np.generic):
        return dict(kind='scalar',value=value.item())
    if value is None or isinstance(value,(int,float,str,bool)):
        return dict(kind='scalar',value=value)
    if isinstance(value,(list,tuple)) and depth<2:
        items=[_numeric_cache(item,depth+1) for item in value]
        if all(item is not None for item in items):
            return dict(kind='tuple' if isinstance(value,tuple) else 'list',value=items)
    return None


def _restore_numeric(value):
    if value['kind']=='array':return np.asarray(value['value'],dtype=value['dtype'])
    if value['kind']=='scalar':return value['value']
    items=[_restore_numeric(item) for item in value['value']]
    return tuple(items) if value['kind']=='tuple' else items


def controller_snapshot(robot):
    values = {}
    for i,native in enumerate(robot.env.env.robots):
        for name,controller in native.part_controllers.items():
            fields = {}
            for field in ('goal_pos','goal_ori','initial_joint','ori_ref','relative_ori',
                          'origin_pos','origin_ori','_goal_update_mode'):
                value=getattr(controller,field,None)
                if isinstance(value,np.ndarray):fields[field]=value.tolist()
                elif value is None or isinstance(value,(int,float,str,bool)):fields[field]=value
            cache={}
            for field,value in vars(controller).items():
                encoded=_numeric_cache(value)
                if encoded is not None:cache[field]=encoded
            fields['__numeric_cache__']=cache
            interpolators={}
            for field,value in vars(controller).items():
                if field.startswith('interpolator') and value is not None and hasattr(value,'__dict__'):
                    interpolators[field]={key:encoded for key,item in vars(value).items()
                                          if (encoded:=_numeric_cache(item)) is not None}
            fields['__interpolators__']=interpolators
            values[f'{i}/{name}']=fields
        grippers=getattr(native,'gripper',{})
        grippers=grippers if isinstance(grippers,dict) else {'gripper':grippers}
        values[f'{i}/__grippers__']={name:{field:encoded for field,value in vars(gripper).items()
            if (encoded:=_numeric_cache(value)) is not None} for name,gripper in grippers.items() if gripper is not None and hasattr(gripper,'__dict__')}
    env=robot.env.env
    values['__observables__']={name:{field:encoded for field,value in vars(observable).items()
        if not (isinstance(value,np.ndarray) and value.size>4096)
        and (encoded:=_numeric_cache(value)) is not None}
        for name,observable in getattr(env,'_observables',{}).items()}
    values['__observation__']={name:encoded for name,value in robot.obs.items()
        if not (isinstance(value,np.ndarray) and value.size>4096)
        and (encoded:=_numeric_cache(value)) is not None}
    values['__obs_cache__']={name:encoded for name,value in getattr(env,'_obs_cache',{}).items()
        if not (isinstance(value,np.ndarray) and value.size>4096)
        and (encoded:=_numeric_cache(value)) is not None}
    return values


def restore_controllers(robot, values):
    for i,native in enumerate(robot.env.env.robots):
        for name,controller in native.part_controllers.items():
            controller.update(force=True)
            fields=values.get(f'{i}/{name}',{})
            for field,value in fields.items():
                if not field.startswith('__'):
                    setattr(controller,field,np.asarray(value,float) if isinstance(value,list) else value)
            for field,value in fields.get('__numeric_cache__',{}).items():
                setattr(controller,field,_restore_numeric(value))
            for field,items in fields.get('__interpolators__',{}).items():
                interpolator=getattr(controller,field,None)
                if interpolator is not None:
                    for key,value in items.items():setattr(interpolator,key,_restore_numeric(value))
        grippers=getattr(native,'gripper',{})
        grippers=grippers if isinstance(grippers,dict) else {'gripper':grippers}
        for name,fields in values.get(f'{i}/__grippers__',{}).items():
            if name in grippers:
                for field,value in fields.items():setattr(grippers[name],field,_restore_numeric(value))
    env=robot.env.env
    for name,fields in values.get('__observables__',{}).items():
        observable=getattr(env,'_observables',{}).get(name)
        if observable is not None:
            for field,value in fields.items():setattr(observable,field,_restore_numeric(value))
    for name,value in values.get('__observation__',{}).items():robot.obs[name]=_restore_numeric(value)
    for name,value in values.get('__obs_cache__',{}).items():env._obs_cache[name]=_restore_numeric(value)


def scene_contacts(robot, carried=()):
    
    import mujoco
    m, d = robot.env.env.sim.model, robot.env.env.sim.data
    result = []
    for index in range(int(d.ncon)):
        c = d.contact[index]
        if int(c.efc_address) < 0:
            continue
        ids = [int(m.geom_bodyid[int(g)]) for g in (c.geom1, c.geom2)]
        names = [m.body(i).name or 'world' for i in ids]
        if not any(n.startswith(('robot0', 'gripper0')) or n in carried for n in names):
            continue
        force = np.zeros(6)
        mujoco.mj_contactForce(m._model, d._data, index, force)
        if abs(force[0]) < .1 and float(c.dist) > -.0005:
            continue
        result.append(dict(bodies=names, geoms=[int(c.geom1), int(c.geom2)],
                           distance_m=float(c.dist), force_n=abs(float(force[0]))))
    return result


def segment_hits_box(start, end, low, high):
    
    start, end, low, high = map(lambda x: np.asarray(x, float), (start, end, low, high))
    delta = end - start
    entry, exit = 0., 1.
    for axis in range(3):
        if abs(delta[axis]) < 1e-12:
            if start[axis] < low[axis] or start[axis] > high[axis]:
                return False
            continue
        a, b = sorted(((low[axis] - start[axis])/delta[axis], (high[axis] - start[axis])/delta[axis]))
        entry, exit = max(entry, a), min(exit, b)
        if entry > exit:
            return False
    return True


def point_in_box(point, low, high):
    return bool(np.all(np.asarray(point) >= low) and np.all(np.asarray(point) <= high))


def forbidden_box(size, rotation, offsets, margin=CLEARANCE_M):
    local = np.asarray(offsets) @ rotation
    half = np.asarray(size)/2
    
    return -half - local.max(axis=0) - margin, half - local.min(axis=0) + margin


def route_candidates(start, goal, center, rotation, low, high, workspace):
    
    start, goal, center = map(lambda x: np.asarray(x, float), (start, goal, center))
    local_s, local_g = (start-center)@rotation, (goal-center)@rotation
    pad = TRACKING_ALLOWANCE_M
    forward = goal[:2]-start[:2]
    if np.linalg.norm(forward) < 1e-5:
        forward = np.array([1., 0.])
    forward /= np.linalg.norm(forward)
    left = np.array([-forward[1], forward[0], 0.])
    
    corners = np.array(list(product(*zip(low, high)))) @ rotation.T + center
    world_top = float(corners[:,2].max()) + pad
    generated = [('over', 'world_over', [np.r_[start[:2],world_top],np.r_[goal[:2],world_top]])]
    for mode, sign in (('left',1.),('right',-1.)):
        boundary = max(corners @ (sign*left)) + pad
        axis = sign*left
        generated.append((mode,'world_'+mode,
                          [start+axis*(boundary-start@axis),goal+axis*(boundary-goal@axis)]))
    for axis in (0,2):
        for sign in (1.,-1.):
            edge = high[axis]+pad if sign>0 else low[axis]-pad
            a, b = local_s.copy(), local_g.copy()
            a[axis] = b[axis] = edge
            shift = rotation[:,axis]*sign
            
            if shift[2] < -.5 and np.linalg.norm(shift[:2]) < .5:
                continue
            mode = 'over' if shift[2] > .5 else ('left' if shift@left >= 0 else 'right')
            generated.append((mode,f'board_edge_{axis}_{int(sign)}',[center+rotation@a,center+rotation@b]))
    results, seen = [], set()
    for mode, source, points in generated:
        key = tuple(np.round(points,6).flatten())
        if key in seen:
            continue
        seen.add(key)
        
        points = [p for p in points if np.linalg.norm(p-start)>.012 and np.linalg.norm(p-goal)>.012]
        if len(points)==2 and np.linalg.norm(points[0]-points[1])<.012:
            points=points[:1]
        route = [start,*points,goal]
        reason = None
        if not points:
            reason = 'NO_DETOUR_WAYPOINT'
        elif any(np.any(p<workspace[0]) or np.any(p>workspace[1]) for p in route):
            reason = 'DETOUR_OUTSIDE_WORKSPACE'
        elif any(segment_hits_box((a-center)@rotation,(b-center)@rotation,low,high)
                 for a,b in zip(route[:-1],route[1:])):
            reason = 'DETOUR_SEGMENT_BLOCKED'
        results.append(dict(mode=mode,source=source,waypoints=[p.tolist() for p in points],
                            geometric_rejection=reason))
    return results


def contact_permitted(names, carried, initial_pairs, goal_pairs, at_start, at_goal):
    pair=tuple(sorted(names))
    gripper=any(n.startswith('gripper0') for n in names)
    grasp=gripper and any(n in carried for n in names)
    tool=gripper or any(n in carried for n in names)
    return bool(grasp or (tool and ((at_start and pair in initial_pairs) or (at_goal and pair in goal_pairs))))


class ShadowRejected(RuntimeError):
    def __init__(self, reason, **details):
        super().__init__(reason)
        self.reason,self.details=reason,details


class NativeDetourValidator:
    
    def __init__(self, robot, validator, arrays, trace, commands, output=None):
        self.robot,self.geometry,self.arrays=robot,validator,arrays
        self.trace,self.commands,self.output=trace,commands,output
        self.trials=[]

    def prepare(self,index,center,quat):
        row=self.trace[index];robot=self.robot;inner=robot.env.env
        self.geometry.restore_step(self.arrays,row['state_index'])
        self.geometry.pin(center,quat)
        inner.timestep=int(row['sim_steps'])
        inner.cur_time=float(self.geometry.sim.data.time)
        inner.done=False
        robot.sim_steps=int(row['sim_steps'])
        robot.terminated=robot.task_success=False
        robot._grip_cmd=float(row['gripper_command'])
        from collision_guardian.vendor.encore.tools.private_sim_state import capture_integration_state, restore_integration_state
        retained=capture_integration_state(self.geometry.sim)
        robot.obs=robot.env.regenerate_obs_from_state(self.geometry.sim.get_state().flatten())
        restore_integration_state(self.geometry.sim,retained)
        restore_controllers(robot,row.get('native_controller_state',{}))
        robot._collision_history.clear()
        return row

    def verify(self,index,end_index,center,quat,rotation,size):
        row=self.trace[index];goal=np.asarray(self.commands[row['command_id']]['goal'])
        carried=set(row['carried_bodies']);m=self.geometry.sim.model
        self.geometry.restore_step(self.arrays,row['state_index'])
        offsets=tool_offsets(self.robot,self.geometry,np.asarray(row['eef']),carried)
        self.geometry.restore_step(self.arrays,self.trace[end_index]['state_index'])
        final_offsets=tool_offsets(self.robot,self.geometry,np.asarray(self.trace[end_index]['eef']),carried)
        low,high=forbidden_box(size,rotation,np.concatenate([offsets,final_offsets]))
        local_goal=(goal-center)@rotation
        if point_in_box(local_goal,low,high):
            return dict(verified=False,reason='GOAL_SPACE_BLOCKED',clearance_m=CLEARANCE_M,
                        forbidden_local_min=low.tolist(),forbidden_local_max=high.tolist())
        if point_in_box((np.asarray(row['eef'])-center)@rotation,low,high):
            return dict(verified=False,reason='INSERTION_TOOL_CLEARANCE',clearance_m=CLEARANCE_M,
                        forbidden_local_min=low.tolist(),forbidden_local_max=high.tolist())
        from collision_guardian.vendor.encore.tools.floating_board_scenarios import bounds
        candidates=route_candidates(row['eef'],goal,center,rotation,low,high,bounds(self.robot))
        verified,attempts=[],[]
        for candidate in candidates:
            if candidate['geometric_rejection']:
                attempts.append(candidate)
                continue
            outcome=self.execute(index,center,quat,candidate,goal)
            outcome.update(candidate)
            attempts.append(outcome)
            self.trials.append(dict(candidate_reference_step=row['sim_steps'],**outcome))
            if outcome['verified']:
                verified.append(outcome)
            
            if len({r['mode'] for r in verified})>=2:
                break
        return dict(verified=bool(verified),reason=None if verified else 'NO_VERIFIED_DETOUR',
                    clearance_m=CLEARANCE_M,max_waypoints=MAX_WAYPOINTS,
                    forbidden_local_min=low.tolist(),forbidden_local_max=high.tolist(),
                    verified_modes=sorted({v['mode'] for v in verified}),witnesses=verified,attempts=attempts,
                    scope='Private native-API witnesses from insertion state, not Guardian recovery or a global solvability proof')

    def execute(self,index,center,quat,candidate,goal,record_to=None):
        robot=self.robot;sim=self.geometry.sim;m,d=sim.model,sim.data
        row=self.prepare(index,center,quat)
        start=np.asarray(row['eef']);command=self.commands[row['command_id']]
        carried=set(row['carried_bodies'])
        bodies={name:int(m.body_name2id(name)) for name in carried}
        initial_rotation=robot.get_tool_rotation('arm')
        initial_relative={name:initial_rotation.T@(d.body_xpos[body]-start) for name,body in bodies.items()}
        initial_pairs={tuple(sorted(c['bodies'])) for c in row.get('scene_contacts',[])}
        
        goal_pairs=set()
        for sample in self.trace:
            if sample['command_id']==row['command_id'] and np.linalg.norm(np.asarray(sample['eef'])-goal)<=GOAL_CONTACT_REGION_M:
                goal_pairs.update(tuple(sorted(c['bodies'])) for c in sample.get('scene_contacts',[]))
        native_robot=robot.env.env.robots[0]
        site=native_robot.eef_site_id
        site=int(next(iter(site.values()))) if isinstance(site,dict) else int(site)
        substeps=0;control_steps=[];max_drift=0.;min_board_distance=float('inf')
        recorder=None
        original_step,original_physics,original_physics2=robot._step_env,sim.step,sim.step2
        started=time.monotonic();leg=0
        def inspect_physics():
            nonlocal substeps
            substeps+=1
            eef=np.asarray(d.site_xpos[site])
            for ci in range(int(d.ncon)):
                c=d.contact[ci]
                geoms=[int(c.geom1),int(c.geom2)]
                if self.geometry.geom in geoms and int(c.efc_address)>=0 and float(c.dist)<.0001:
                    names=[m.body(int(m.geom_bodyid[g])).name for g in geoms]
                    raise ShadowRejected('NATIVE_BOARD_CONTACT',bodies=names,physics_substep=substeps,
                                         sim_time_s=float(d.time),distance_m=float(c.dist))
            for c in scene_contacts(robot,carried):
                names=c['bodies']
                at_start=np.linalg.norm(eef-start)<=.03
                at_goal=np.linalg.norm(eef-goal)<=GOAL_CONTACT_REGION_M
                if contact_permitted(names,carried,initial_pairs,goal_pairs,at_start,at_goal):
                    continue
                raise ShadowRejected('NATIVE_SCENE_CONTACT',contacts=[c],physics_substep=substeps,sim_time_s=float(d.time))
        def physics(*args,**kwargs):
            result=original_physics(*args,**kwargs);inspect_physics();return result
        def physics2(*args,**kwargs):
            result=original_physics2(*args,**kwargs);inspect_physics();return result
        def capture():
            sample=dict(**clock_fields(robot.sim_steps,d.time),eef=robot.get_cartesian('arm').tolist(),
                        command_id=leg,command_step=len(control_steps))
            if recorder:
                recorder.capture(sample,dict(status='PRIVATE_WITNESS '+candidate['mode'],insertion_step=row['sim_steps']))
            return sample
        def control(*args,**kwargs):
            nonlocal max_drift,min_board_distance
            before=robot.sim_steps
            result=original_step(*args,**kwargs)
            if robot.sim_steps>before:
                relative_rotation=robot.get_tool_rotation('arm')
                p=robot.get_cartesian('arm')
                drifts={name:float(np.linalg.norm(relative_rotation.T@(d.body_xpos[b]-p)-initial_relative[name])) for name,b in bodies.items()}
                if drifts:
                    max_drift=max(max_drift,max(drifts.values()))
                    if max(drifts.values())>PAYLOAD_DRIFT_M:
                        raise ShadowRejected('NATIVE_PAYLOAD_DRIFT',drift_m=drifts)
                if robot._grip_cmd!=float(row['gripper_command']):
                    raise ShadowRejected('NATIVE_GRIP_CHANGED')
                min_board_distance=min(min_board_distance,*[v for g,v in self.geometry.distances()
                    if (m.body(int(m.geom_bodyid[g])).name or '').startswith(('robot0','gripper0'))
                    or (m.body(int(m.geom_bodyid[g])).name or '') in carried])
                control_steps.append(capture())
            return result
        result=dict(verified=False,reason=None,mode=candidate['mode'],waypoints=candidate['waypoints'])
        try:
            if record_to is not None:
                record_to.mkdir(parents=True,exist_ok=False)
                recorder=DualViewRecorder(robot,record_to,True)
                capture()
            sim.step,sim.step2=physics,physics2
            robot._step_env=control
            for leg,point in enumerate([*candidate['waypoints'],np.asarray(goal).tolist()],1):
                seconds=float(command['seconds'])
                if command['rotation'] is None:
                    robot.move_cartesian('arm',point,seconds=seconds)
                else:
                    robot.move_pose('arm',point,rotation=np.asarray(command['rotation']),seconds=seconds)
                residual=float(np.linalg.norm(robot.get_cartesian('arm')-point))
                if residual>.012 or robot.last_motion_report.get('status')!='arrived':
                    raise ShadowRejected('NATIVE_TARGET_NOT_REACHED',leg=leg,residual_m=residual,
                                         native_report=robot.last_motion_report)
            result.update(verified=True,residual_m=float(np.linalg.norm(robot.get_cartesian('arm')-goal)))
        except ShadowRejected as exc:
            result.update(reason=exc.reason,details=exc.details)
        finally:
            robot._step_env=original_step
            sim.step,sim.step2=original_physics,original_physics2
            result.update(control_steps=len(control_steps),physics_substeps=substeps,
                          max_payload_drift_m=max_drift,carried_bodies=sorted(carried),
                          min_board_distance_m=None if not np.isfinite(min_board_distance) else min_board_distance,
                          elapsed_s=round(time.monotonic()-started,6),
                          distance_query_cap_m=.05,
                          full_arm_check='every MuJoCo physics substep; existing model contact filtering',
                          original_goal=np.asarray(goal).tolist(),original_rotation=command['rotation'],
                          gripper_command=float(row['gripper_command']))
            if recorder:
                video=recorder.close(robot.sim_steps)
                result['video_status']=video['status']
                write_json(record_to/'witness.json',result)
                with (record_to/'control_trajectory.jsonl').open('w') as stream:
                    import json
                    for sample in control_steps:stream.write(json.dumps(sample)+'\n')
        return result





_restore_controller_cache = restore_controllers

def restore_controllers(robot, values):
    from collision_guardian.vendor.encore.tools.private_sim_state import (
        capture_integration_state, restore_integration_state)
    sim = robot.env.env.sim
    retained = capture_integration_state(sim)
    try:
        result = _restore_controller_cache(robot, values)
        
        
        for i,native in enumerate(robot.env.env.robots):
            for name,controller in native.part_controllers.items():
                expected = values.get(f'{i}/{name}',{}).get('__numeric_cache__',{})
                for field,value in list(vars(controller).items()):
                    if field not in expected and _numeric_cache(value) is not None:
                        delattr(controller,field)
        prune_observation_cache(robot,values)
        return result
    finally:
        restore_integration_state(sim, retained)


def prune_observation_cache(robot, values):
    expected = values.get('__obs_cache__',{})
    cache = getattr(robot.env.env,'_obs_cache',{})
    for name,value in list(cache.items()):
        if (name not in expected and not (isinstance(value,np.ndarray) and value.size>4096)
                and _numeric_cache(value) is not None):
            del cache[name]
