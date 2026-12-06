
from __future__ import annotations
from dataclasses import asdict,dataclass
import hashlib
import json
import math
from pathlib import Path
import random
import re
import xml.etree.ElementTree as ET
import numpy as np
from collision_guardian.vendor.encore.tools.collision_runtime import calibration,save_json
from collision_guardian.vendor.encore.tools.transport_jam import BODY,BOARD,PARK_POSITION,TransportJamDisturbance


def task_profile(bddl):
    from collision_guardian.vendor.encore.tools.run_libero_hdf5_multi import stock_bddls
    matches=[(cell,path) for cell,path in stock_bddls().items()
             if path.resolve()==Path(bddl).resolve() and path.parent.name in ('libero_spatial','libero_goal','libero_object')]
    if len(matches)!=1:
        raise ValueError('scenario task must be a registered Spatial, Goal or Object BDDL')
    cell,path=matches[0]
    goals=path.read_text().split('(:goal',1)[-1]
    predicates=re.findall(r'\((On|In|Open|Turnon|TurnOn)\s+([^()]+)\)',goals,re.I)
    target=next((terms.split()[0]+'_main' for pred,terms in predicates if pred.lower() in ('on','in')),None)
    program_cell='goal_put_bowl_on_plate' if cell=='goal_bowl_on_plate' else cell
    protected=[word for pred,terms in predicates
               for word in (terms.split()[1:] if pred.lower() in ('on','in') else terms.split())]
    return dict(cell=cell,program_cell=program_cell,suite=path.parent.name,target=target,
                bddl=str(path),protected_entities=protected)


def scenario_rng(master,profile,episode,kind,family):
    key=f'{master}|{profile["suite"]}|{profile["cell"]}|{episode}|{kind}|{family}'
    seed=int.from_bytes(hashlib.sha256(key.encode()).digest()[:8],'big')
    return np.random.default_rng(seed),seed


@dataclass
class ObstacleScenario:
    family: str
    size_m: list
    center: list
    quat: list
    yaw: float
    phase: str
    activation: str
    seed: int
    reference: dict
    candidate: int
    rejections: list

    def to_dict(self):
        value=asdict(self)
        value['schema']='encore-single-obstacle-v1'
        value['sha256']=hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()
        return value


def fixture_xml(xml,family='barrier',size=None):
    root=ET.fromstring(xml); world=root.find('worldbody')
    if world is None or root.find(f'.//body[@name="{BODY}"]') is not None:
        raise ValueError('expected one fresh fixture')
    body=ET.SubElement(world,'body',name=BODY,mocap='true',pos='0 0 -5')
    size=size or ([.025,.16] if family=='post' else [.20,.018,.18])
    params=dict(name=BOARD,rgba='1 .28 .04 1',group='1',contype='1',conaffinity='1')
    if family=='post':
        params.update(type='cylinder',size=f'{size[0]} {size[1]/2}')
    else:
        params.update(type='box',size=' '.join(str(v/2) for v in size))
    ET.SubElement(body,'geom',**params)
    return ET.tostring(root,encoding='unicode')


def geom_boxes(robot):
    sim=robot.env.env.sim; model,data=sim.model,sim.data
    values=[]
    for i in range(model.ngeom):
        if not (model.geom_contype[i] or model.geom_conaffinity[i]) or int(model.geom_type[i])==0:
            continue
        name=model.body(int(model.geom_bodyid[i])).name or ''
        if name==BODY:
            continue
        half=np.asarray(model.geom_size[i],float).copy()
        typ=int(model.geom_type[i])
        if typ==2: half[:]=half[0]
        elif typ in (3,5): half=np.array([half[0],half[0],half[1]+(half[0] if typ==3 else 0)])
        rotation=np.asarray(data.geom_xmat[i]).reshape(3,3)
        center=np.asarray(data.geom_xpos[i]).copy()
        if typ==7:
            aabb=np.asarray(model.geom_aabb[i])
            center+=rotation@aabb[:3];half=aabb[3:]
        extent=np.abs(rotation)@half
        values.append(dict(body=name,minimum=(center-extent).tolist(),maximum=(center+extent).tolist()))
    return values


def initial_state(robot):
    from collision_guardian.vendor.encore.tools.floating_board_detours import controller_snapshot
    from collision_guardian.vendor.encore.tools.private_sim_state import capture_integration_state
    sim=robot.env.env.sim
    return dict(integration_state=capture_integration_state(sim).tolist(),
                native_controller_state=controller_snapshot(robot),
                native_timestep=int(robot.env.env.timestep), native_cur_time=float(robot.env.env.cur_time),
                gripper_command=float(robot._grip_cmd),
                sim_state=sim.get_state().flatten().tolist(),body_pos=sim.model.body_pos.tolist(),
                body_quat=sim.model.body_quat.tolist(),mocap_pos=sim.data.mocap_pos.tolist(),
                mocap_quat=sim.data.mocap_quat.tolist(),ctrl=sim.data.ctrl.tolist(),
                qacc_warmstart=sim.data.qacc_warmstart.tolist(),sim_steps=robot.sim_steps,
                cameras=calibration([robot.capture('cam_top'),robot.capture('cam_high')]),
                table_z=float(robot.table_z),boxes=geom_boxes(robot),
                numpy_random=[np.random.get_state()[0],np.random.get_state()[1].tolist(),
                              *np.random.get_state()[2:]],python_random=random.getstate(),
                env_rng=robot.env.env.rng.bit_generator.state if hasattr(robot.env.env,'rng') else None)


def state_fingerprint(robot):
    sim=robot.env.env.sim
    values=dict(state=np.round(sim.get_state().flatten(),9).tolist(),
                body_pos=np.round(sim.model.body_pos,9).tolist(),body_quat=np.round(sim.model.body_quat,9).tolist(),
                cameras=calibration([robot.capture('cam_top'),robot.capture('cam_high')]))
    return hashlib.sha256(json.dumps(values,sort_keys=True).encode()).hexdigest()


def save_snapshot(robot,path):
    path=Path(path)
    data=initial_state(robot);data['fingerprint']=state_fingerprint(robot)
    observations={name:np.asarray(value) for name,value in robot.obs.items()
                  if isinstance(value,(np.ndarray,np.generic,int,float,bool)) and np.asarray(value).dtype!=object}
    observation_file=path.with_suffix('.obs.npz')
    observation_file.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(observation_file,**observations)
    data['observation_npz']=str(observation_file.resolve())
    data['observation_sha256']=hashlib.sha256(observation_file.read_bytes()).hexdigest()
    save_json(path,data)
    return data


def restore_snapshot(robot,path):
    data=json.loads(Path(path).read_text());sim=robot.env.env.sim
    sim.model.body_pos[:]=data['body_pos'];sim.model.body_quat[:]=data['body_quat']
    robot.obs=robot.env.set_init_state(np.asarray(data['sim_state']))
    sim.data.mocap_pos[:]=data['mocap_pos'];sim.data.mocap_quat[:]=data['mocap_quat']
    sim.data.ctrl[:]=data['ctrl'];sim.data.qacc_warmstart[:]=data['qacc_warmstart']
    robot.sim_steps=data['sim_steps'];robot.table_z=robot.cfg.table_z=data['table_z']
    nr=data['numpy_random'];np.random.set_state((nr[0],np.asarray(nr[1],dtype=np.uint32),*nr[2:]))
    def tuples(x): return tuple(tuples(y) for y in x) if isinstance(x,list) else x
    random.setstate(tuples(data['python_random']))
    if data['env_rng'] is not None: robot.env.env.rng.bit_generator.state=data['env_rng']
    sim.forward();robot.obs=robot.env.regenerate_obs_from_state(sim.get_state().flatten())
    if 'native_controller_state' in data:
        from collision_guardian.vendor.encore.tools.floating_board_detours import restore_controllers
        restore_controllers(robot,data['native_controller_state'])
        robot.env.env.timestep=data['native_timestep']
        robot.env.env.cur_time=data['native_cur_time']
        robot._grip_cmd=data['gripper_command']
    if 'integration_state' in data:
        from collision_guardian.vendor.encore.tools.private_sim_state import restore_integration_state
        restore_integration_state(sim,data['integration_state'])
        robot.obs=robot.env.regenerate_obs_from_state(sim.get_state().flatten())
        restore_integration_state(sim,data['integration_state'])
        if 'native_controller_state' in data:
            restore_controllers(robot,data['native_controller_state'])
    if data.get('observation_npz'):
        from collision_guardian.vendor.encore.tools.output_paths import resolve_archived_path
        observations=Path(path).parent/Path(data['observation_npz']).name
        if not observations.is_file():observations=resolve_archived_path(data['observation_npz'])
        if hashlib.sha256(observations.read_bytes()).hexdigest()!=data['observation_sha256']:
            raise ValueError('SNAPSHOT_OBSERVATION_MISMATCH')
        with np.load(observations,allow_pickle=False) as saved:
            for name in saved.files:
                value=saved[name].copy()
                robot.obs[name]=value
                if name in getattr(robot.env.env,'_observables',{}):
                    robot.env.env._observables[name]._current_observed_value=value.item() if value.ndim==0 else value
                robot.env.env._obs_cache[name]=value
    actual=state_fingerprint(robot)
    if actual!=data['fingerprint']:
        raise ValueError('PAIR_MISMATCH')
    robot.frames.clear();robot._collision_top_frames.clear();robot._collision_frame_steps.clear();robot.frame_times.clear()
    robot._collision_history.clear()
    return actual


def obstacle_half(family,size,yaw):
    if family=='post': return np.array([size[0],size[0],size[1]/2])
    c,s=abs(math.cos(yaw)),abs(math.sin(yaw))
    return np.array([(c*size[0]+s*size[1])/2,(s*size[0]+c*size[1])/2,size[2]/2])


def point_distance(point,family,size,center,yaw):
    p=np.asarray(point)-center;c,s=math.cos(yaw),math.sin(yaw)
    p=np.array([c*p[0]+s*p[1],-s*p[0]+c*p[1],p[2]])
    if family=='post': return float(np.linalg.norm([max(0,np.linalg.norm(p[:2])-size[0]),max(0,abs(p[2])-size[1]/2)]))
    return float(np.linalg.norm(np.maximum(np.abs(p)-np.asarray(size)/2,0)))


def reference_envelope_intersects(trace,family,size,center,yaw,shape):
    half=obstacle_half(family,size,yaw)
    low,high=center[2]-half[2],center[2]+half[2]
    
    
    return any(point_distance(np.r_[p[:2],center[2]],family,size,center,yaw)<shape['radius']
               and p[2]-shape['down']<=high and p[2]+shape.get('up',shape['radius'])>=low
               for p in np.asarray(trace))


class PlacementValidator:
    
    def __init__(self,robot,profile,kind):
        self.robot,self.profile,self.kind=robot,profile,kind
        self.sim=robot.env.env.sim
        self.geom=int(self.sim.model.geom_name2id(BOARD))
        self.mocap=int(self.sim.model.body_mocapid[self.sim.model.body_name2id(BODY)])

    def support_height(self,xy,crossing_z,snapshot):
        tops=[snapshot['table_z']]
        for item in snapshot['boxes']:
            name=item['body'];lo=np.asarray(item['minimum']);hi=np.asarray(item['maximum'])
            if name.startswith(('robot','gripper')) or name==self.profile.get('target'):continue
            if any(e.startswith(name.removesuffix('_main')) for e in self.profile['protected_entities']):continue
            if np.all(xy>=lo[:2]) and np.all(xy<=hi[:2]) and hi[2]<crossing_z-.015:
                tops.append(float(hi[2]))
        return max(tops)

    def check(self,family,size,center,yaw,activation_boxes):
        import mujoco
        model,data=self.sim.model,self.sim.data
        native_model,native_data=model._model,data._data
        dims=np.array([size[0],size[1]/2,0.]) if family=='post' else np.asarray(size)/2
        model.geom_size[self.geom]=dims
        model.geom_rbound[self.geom]=float(np.linalg.norm(dims[:2] if family=='post' else dims))
        data.mocap_pos[self.mocap]=center
        data.mocap_quat[self.mocap]=[math.cos(yaw/2),0,0,math.sin(yaw/2)]
        self.sim.forward()
        collisions=[];protected=[]
        for other in range(model.ngeom):
            if other==self.geom or not (model.geom_contype[other] or model.geom_conaffinity[other]):continue
            name=model.body(int(model.geom_bodyid[other])).name or ''
            if self.kind=='transport_block' and (name.startswith(('robot','gripper')) or name==self.profile.get('target')):continue
            distance=mujoco.mj_geomDistance(native_model,native_data,self.geom,other,.025,None)
            if distance<-.0001:collisions.append(name)
            key=name.removesuffix('_main')
            is_goal=any(e.startswith(key) for e in self.profile['protected_entities']) and key not in ('table','main_table')
            is_control=('button' in name or 'handle' in name) and any(name.startswith(e) for e in self.profile['protected_entities'])
            if (is_goal or is_control) and distance<.02:protected.append(name)
        if self.kind=='transport_block':
            half=obstacle_half(family,size,yaw);lo,hi=center-half,center+half
            collisions.extend(b['body'] for b in activation_boxes if b['body'].startswith(('robot','gripper')) and
                np.all(hi>np.asarray(b['minimum'])+.002) and np.all(lo<np.asarray(b['maximum'])-.002))
        if protected:return 'PROTECTED_TASK_REGION',protected
        return ('INITIAL_OVERLAP',collisions) if collisions else (None,[])


def sample_scenario(profile,snapshot,motions,family,kind,master=700,episode=51,validator=None):
    phase='HELD_TRANSPORT' if kind=='transport_block' else 'FREE_APPROACH'
    eligible=[m for m in motions if m['context']['phase']==phase and len(m['trace'])>=2]
    if not eligible:
        return dict(status='INVALID_SCENARIO',reason='NO_ELIGIBLE_MOTION',rejections=[])
    motion=eligible[0];context=motion['context'];S=np.asarray(context['start']);G=np.asarray(context['goal'])
    direction=G[:2]-S[:2];length=np.linalg.norm(direction);direction/=length
    lateral=np.array([-direction[1],direction[0]])
    rng,seed=scenario_rng(master,profile,episode,kind,family);rejections=[]
    bounds=np.asarray(motion['bounds']);shape=context['signature']['envelope'];floor=snapshot['table_z']+.003
    for attempt in range(1,33):
        fraction=float(rng.uniform(.35,.65));offset=float(rng.uniform(-.02,.02))
        point=S+(G-S)*fraction;point[:2]+=offset*lateral
        yaw=float(math.atan2(lateral[1],lateral[0])+rng.uniform(-math.pi/12,math.pi/12))
        if family=='post':size=[float(rng.uniform(.02,.035)),float(rng.uniform(.08,.24))]
        elif family=='box':size=[float(rng.uniform(.06,.12)),float(rng.uniform(.05,.10)),float(rng.uniform(.08,.16))]
        else:size=[float(rng.uniform(.16,.26)),float(rng.uniform(.012,.024)),float(rng.uniform(.10,.28))]
        height=size[1] if family=='post' else size[2]
        base=floor if validator is None else validator.support_height(point[:2],point[2],snapshot)+.003
        center=np.r_[point[:2],base+height/2];half=obstacle_half(family,size,yaw)
        lo,hi=center-half,center+half
        reason=None
        if np.any(lo[:2]<bounds[0,:2]) or np.any(hi[:2]>bounds[1,:2]):reason='OUTSIDE_WORKSPACE'
        if any(point_distance(p,family,size,center,yaw)<.035 for p in (S,G)):reason='ENDPOINT_BLOCKED'
        boxes=snapshot['boxes'] if kind=='approach_block' else motion.get('activation_boxes',snapshot['boxes'])
        overlaps=[b['body'] for b in boxes if np.all(hi>np.asarray(b['minimum'])+.002) and np.all(lo<np.asarray(b['maximum'])-.002)]
        if overlaps:reason='INITIAL_OVERLAP'
        protected=[b for b in snapshot['boxes'] if any(
            entity.startswith(b['body'].removesuffix('_main')) and not b['body'].startswith(('table','main_table'))
            for entity in profile.get('protected_entities',[]))]
        if any(np.all(hi>np.asarray(b['minimum'])-.02) and np.all(lo<np.asarray(b['maximum'])+.02) for b in protected):
            reason='PROTECTED_TASK_REGION'
        if validator is not None:
            reason,overlaps=validator.check(family,size,center,yaw,boxes)
            if np.any(lo[:2]<bounds[0,:2]) or np.any(hi[:2]>bounds[1,:2]):reason='OUTSIDE_WORKSPACE'
            if any(point_distance(p,family,size,center,yaw)<.035 for p in (S,G)):reason='ENDPOINT_BLOCKED'
        trace=np.asarray(motion['trace'])
        if not reference_envelope_intersects(trace,family,size,center,yaw,shape) and reason is None:
            reason='REFERENCE_NOT_BLOCKED'
        over=hi[2]+shape['down']+.037<bounds[1,2]
        side_distance=float(abs(lateral)@half[:2])+shape['xy_padding']+.02
        side=any(np.all((point[:2]+sign*side_distance*lateral>=bounds[0,:2])&
                        (point[:2]+sign*side_distance*lateral<=bounds[1,:2])) for sign in (-1,1))
        if not (over or side):reason='NO_COARSE_DETOUR'
        if reason:
            rejections.append(dict(candidate=attempt,reason=reason,overlaps=overlaps[:8]));continue
        scenario=ObstacleScenario(family,size,center.tolist(),[math.cos(yaw/2),0,0,math.sin(yaw/2)],yaw,
                    phase,kind,seed,context,attempt,rejections).to_dict()
        scenario.update(status='READY',feasibility='LOCAL_GEOMETRY_ONLY',master_seed=master)
        return scenario
    return dict(status='INVALID_SCENARIO',reason='CANDIDATE_BUDGET',rejections=rejections,seed=seed)


def scenario_from_reference(config,profile,snapshot_path,motions,family,kind):
    from heron.config import HeronConfig
    from heron.robot.libero import LiberoRobot
    cfg=HeronConfig.load(config)
    cfg.libero.bddl_file=profile['bddl'];cfg.libero.seed=51;cfg.libero.episode=51
    cfg.libero.guardian_overhead=True;cfg.libero.record_every=0;cfg.libero.horizon=4000
    robot=LiberoRobot(cfg,xml_processor=lambda xml:fixture_xml(xml,family))
    try:
        restore_snapshot(robot,snapshot_path)
        return sample_scenario(profile,json.loads(Path(snapshot_path).read_text()),motions,family,kind,
                               validator=PlacementValidator(robot,profile,kind))
    finally:robot.shutdown()


class ScenarioDisturbance(TransportJamDisturbance):
    def __init__(self,robot,out,episode,profile,scenario=None):
        self.robot,self.out,self.episode=robot,Path(out),episode
        self.kind='transport_jam';self.target=profile['target'] or ''
        self.scenario=scenario;self.disabled=scenario is None;self.step=0;self.errors=0
        self.fired=self.jam_confirmed=self.slipped=self.active=self.transport_seen=self.grouped_transport=False
        self.placed=False;self.pre_transport_contacts=0;self.placement_failed=False
        from collections import deque
        self.trace=deque(maxlen=10);self.current=None;self.motions=[]
        model=self._sim().model;self.fixture_geoms={int(model.geom_name2id(BOARD))}
        self.mocap_id=int(model.body_mocapid[model.body_name2id(BODY)])
        self._record('armed',disabled=self.disabled,scenario_sha256=(scenario or {}).get('sha256'))
        if scenario and scenario['activation']=='approach_block':self.activate()

    def _target_xyz(self):
        return self.robot.get_cartesian('arm') if not self.target else super()._target_xyz()

    def _holding(self):
        return bool(self.robot._grip_cmd>0 and self.robot.get_gripper('arm')['width_m']>.0025)

    def before_move(self,*a,**k):pass
    def before_path(self,*a,**k):pass
    def before_transport(self,*a,**k):pass

    def begin_context(self,context):
        self.current=dict(context=context,trace=[],bounds=[b.tolist() for b in self.robot._collision_recovery.bounds()])
        self.active=True;self.goal=np.asarray(context['goal']);self.route=np.array([context['start'],context['goal']])
        self.route_length=float(np.linalg.norm(self.route[1,:2]-self.route[0,:2]));self.grouped_transport=True
        self.transport_seen=True
        self._record('motion_context',phase=context['phase'],sequence_id=context['sequence_id'])

    def after_transport(self):
        if self.current:
            self.motions.append(self.current)
            with (self.out/'motion_reference.jsonl').open('a') as stream:stream.write(json.dumps(self.current)+'\n')
        self.current=None;self.active=False;self.grouped_transport=False

    def activate(self):
        if self.placed:return
        self._pin(self.scenario['center'],self.scenario['quat'])
        overlaps=self._overlaps()
        if overlaps:
            self._pin(PARK_POSITION,[1,0,0,0]);self.disabled=True;self.placement_failed=True
            self._record('placement_rejected',reason='ACTIVATION_OVERLAP',overlapping_bodies=overlaps)
            return
        self.placed=True
        self._record('obstacle_placed',family=self.scenario['family'],board_center_xyz_m=self.scenario['center'],
                     board_size_m=self.scenario['size_m'],scenario_sha256=self.scenario['sha256'])

    def before_step(self):
        if self.disabled or self.placed or not self.current:return
        c=self.current['context']
        if c['phase']!=self.scenario['phase']:return
        if np.linalg.norm(np.asarray(c['goal'])-self.scenario['reference']['goal'])>.025:return
        start=np.asarray(c['start']);goal=np.asarray(c['goal']);delta=goal-start
        progress=float(np.dot(self.robot.get_cartesian('arm')-start,delta)/max(delta@delta,1e-9))
        if progress>=.10:self.activate()

    def after_step(self):
        if not self.current:return
        p=self.robot.get_cartesian('arm').tolist();self.current['trace'].append(p)
        c=self.current['context'];start=np.asarray(c['start']);d=np.asarray(c['goal'])-start
        if 'activation_boxes' not in self.current and np.dot(np.asarray(p)-start,d)/max(d@d,1e-9)>=.10:
            self.current['activation_boxes']=geom_boxes(self.robot)
        contacts=self._contacts()
        if contacts and self.placed:
            if not self.fired:self._record('transport_jam',contacts=contacts,eef=p)
            self.fired=True
        self.trace.append((np.asarray(p),bool(contacts),True))
        if self.fired and len(self.trace)==10 and np.linalg.norm(self.trace[-1][0]-self.trace[0][0])<.01:
            if not self.jam_confirmed:self._record('jam_confirmed')
            self.jam_confirmed=True

    def finish(self):
        self.after_transport()
        self._record('summary',placed=self.placed,fired=self.fired,jam_confirmed=self.jam_confirmed,
                     status='jam_confirmed' if self.jam_confirmed else 'contact_only' if self.fired else
                     'no_contact' if self.placed else 'placement_unavailable' if self.placement_failed else
                     'disabled' if self.disabled else 'not_activated')

    @classmethod
    def install(cls,robot,out,episode,profile,scenario=None):
        obj=cls(robot,out,episode,profile,scenario);original=robot._step_env
        def step(delta_pos,delta_rot=None):
            if robot.terminated:return original(delta_pos,delta_rot)
            before=robot.sim_steps
            obj.before_step();result=original(delta_pos,delta_rot)
            if robot.sim_steps>before:
                obj.step+=1;obj.after_step()
            return result
        robot._step_env=step
        return obj





_restore_private_snapshot = restore_snapshot

def restore_snapshot(robot, path):
    result = _restore_private_snapshot(robot,path)
    data = json.loads(Path(path).read_text())
    if 'native_controller_state' in data:
        from collision_guardian.vendor.encore.tools.floating_board_detours import prune_observation_cache
        prune_observation_cache(robot,data['native_controller_state'])
    return result
