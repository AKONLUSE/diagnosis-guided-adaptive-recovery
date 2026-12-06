





from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
import copy
from datetime import datetime
import hashlib
import json
import os
import shutil
import time
from zoneinfo import ZoneInfo

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from collision_guardian.vendor.encore.tools.task_preserving_injection import (NativeTaskVerifier,ShadowRejected,TaskCompleted,
    ARRIVAL_M,digest_file,physical_model_signature)
from collision_guardian.vendor.encore.tools.injection_rrt import RRTConnect,JointCollisionWorld,SweptConstraint
from collision_guardian.vendor.encore.tools.injection_goal_access import GoalAccessConstraint,build_goal_access,scene_goal_access_valid
from collision_guardian.vendor.encore.tools.injection_constraint_opt import grow_feasible_boxes
from collision_guardian.vendor.encore.tools.injection_rrt_witness_strategies import interaction_rejoin_index,via_configurations
from collision_guardian.vendor.encore.tools.floating_board_detection import DualViewRecorder,clock_fields,write_json,read_rows

ROOT=Path(__file__).resolve().parents[1]
SCHEMA='encore-task-preserving-obstacle-v3'
CERTIFICATE_SCHEMA='encore-constructive-rrt-certificate-v3'
POLICY=dict(mode='task-preserving-v3',variable_board_size=True,
    original_program_failure_required=True,no_detector_interruption=True,
    independent_rrt_required=True,reachability_is_generation_constraint=True,
    witness_precedes_geometry=True,full_arm_physics_audit=True,
    task_completion_required=True,verified_detour_required=True,
    native_task_success_required=True,video_content_required=True,
    evaluated_method_used_for_generation=False,runtime_geometry_adaptation=False,
    goal_space_protection=True,goal_access_constraint_required=True,
    goal_access_scope='current-and-remaining-native-command-goals',
    private_injector_privilege=True,online_detector_privilege=False)


def configuration():return json.loads((ROOT/'configs/injection_rrt_v3.json').read_text())


class IndependentTaskOracle(NativeTaskVerifier):
    
    def __init__(self,robot,clean,*,config=None):
        super().__init__(robot,clean)
        
        
        
        archive=self.arrays
        self.arrays={name:archive[name] for name in archive.files}
        for values in self.arrays.values():values.setflags(write=False)
        archive.close()
        self.preparer.arrays=self.arrays
        self.config=configuration() if config is None else config
        self.physics_observer=None
        self._saved_models={}
        self.goal_access=build_goal_access(self) if self.config.get('goal_access_constraint_required',False) else None
        self.active_goal_access=None

    def permitted(self,contact):
        
        
        if self.phase=='ROUTE':
            command=self.commands.get(self.cid)
            pair=tuple(sorted(contact['bodies']))
            if command and pair in self.initial_pairs and np.linalg.norm(
                    self.robot.get_cartesian('arm')-np.asarray(command['start']))<=.05:
                return True
        if self.phase=='ROUTE' and any(n.startswith('gripper0') for n in contact['bodies']):
            command=self.commands.get(self.cid)
            if command and any(n in self.task_objects[self.cid] for n in contact['bodies']):
                point=self.robot.get_cartesian('arm')
                if min(np.linalg.norm(point-np.asarray(command[k])) for k in ('start','goal'))<=.05:
                    return True
        return super().permitted(contact)

    @contextmanager
    def capture_actions(self):
        original=self.robot._step_env;self.action_tape=[]
        def step(delta_pos,delta_rot=None):
            action=np.r_[np.clip(np.asarray(delta_pos,float),-1,1),
                np.zeros(3) if delta_rot is None else np.clip(np.asarray(delta_rot,float),-1,1),
                float(self.robot._grip_cmd)]
            before=self.robot.sim_steps
            phase,cid,carried=self.phase,self.cid,tuple(self.carried)
            try:return original(delta_pos,delta_rot)
            finally:
                if self.robot.sim_steps>before:
                    self.action_tape.append(dict(action=action.tolist(),phase=phase,
                                                 command_id=cid,carried_bodies=list(carried)))
        self.robot._step_env=step
        try:yield
        finally:self.robot._step_env=original

    def witness(self,spec,rng,folder,*,style=None,rng_seed=None):
        
        from collision_guardian.vendor.encore.tools.floating_board_scenarios import PARK
        folder=Path(folder);folder.mkdir(parents=True,exist_ok=False)
        parked=dict(spec,center=list(PARK))
        record=dict(verified=False,reason=None,witness_precedes_geometry=True,
                    planner='independent-joint-rrt-connect',created_wall_s=time.time(),rng_seed=rng_seed,
                    witness_style=style or 'endpoint-offset')
        try:
            self.initialize(parked);self.deadline=time.monotonic()+self.config['witness_timeout_s']
            command=self.command;start=self.robot.get_cartesian('arm').copy()
            qstart=np.asarray(self.geometry.sim.data.qpos).copy()
            endpoint=(self.trace[spec['transit_endpoint_index']] if spec.get('transit_endpoint_index') is not None else
                next((row for row in reversed(self.trace) if row['sim_steps']==command['step_end']),None))
            if endpoint is None:raise ShadowRejected('REFERENCE_COMMAND_ENDPOINT_UNAVAILABLE')
            record.update(transit_rejoin_step=endpoint['sim_steps'],
                preserves_interaction_suffix=endpoint['sim_steps']<command['step_end'])
            allowed=set(self.allowed[command['command_id']])|set(self.initial_pairs)
            world=JointCollisionWorld(self.robot,self.carried,allowed_pairs=allowed,
                interaction_points=(start,np.asarray(command['actual_end'])))
            q0=qstart[world.qpos_ids]
            qgoal=self.arrays['qpos'][endpoint['state_index']][world.qpos_ids].copy()
            goal_pose,goal_turn=world.pose(qgoal)
            _,start_turn=world.pose(q0)
            
            
            native_model=self.robot.env.env.robots[0].robot_model
            eef_names=native_model.eef_name
            native_body=next(iter(eef_names.values())) if isinstance(eef_names,dict) else eef_names
            native_id=world.model.body(native_body).id
            native_offset=start_turn.T@world.data.xmat[native_id].reshape(3,3)
            travel=goal_pose-start;length=float(np.linalg.norm(travel))
            if length<.025:raise ShadowRejected('NO_SPATIALLY_SEPARABLE_TRANSIT')
            forward=travel/length;side=np.cross(forward,[0.,0.,1.])
            if np.linalg.norm(side)<1e-5:side=np.array([1.,0.,0.])
            side/=np.linalg.norm(side);up=np.cross(side,forward)
            if up[2]<0:up=-up
            angle=rng.uniform(0.,np.pi if up[2]>.5 else 2*np.pi)
            offset=rng.uniform(*self.config['via_offset_m'])
            displacement=offset*(np.cos(angle)*side+np.sin(angle)*up)
            nodes,proposal=via_configurations(world,q0,qgoal,start,goal_pose,start_turn,goal_turn,
                displacement,self.robot.table_z+.04,rng,self.config,style or 'endpoint-offset')
            record['transit_proposal']=proposal
            if nodes is None:raise ShadowRejected(proposal['reason'],proposal=proposal)
            planned=[];statistics=[]
            chain=[q0,*nodes,qgoal]
            for a,b in zip(chain[:-1],chain[1:]):
                planner=RRTConnect(world.lower,world.upper,world.valid,rng,
                    step=self.config['rrt_step_rad'],resolution=self.config['rrt_resolution_rad'],
                    max_samples=self.config['rrt_samples'],timeout_s=self.config['rrt_timeout_s'])
                result=planner.solve(a,b)
                statistics.append(dict(solved=result.solved,reason=result.reason,samples=result.samples,
                    validity_calls=result.validity_calls,elapsed_s=result.elapsed_s))
                if not result.solved:raise ShadowRejected('RRT_WITNESS_NOT_YET_FOUND',planner=statistics)
                segment=planner.shortcut(result.path)
                planned.extend(segment if not planned else segment[1:])
            poses=[world.pose(q) for q in planned[1:]]
            write_json(folder/'rrt_path.json',dict(q_path=[q.tolist() for q in planned],
                via_xyz=proposal['via'],via_end_xyz=proposal.get('via_end'),statistics=statistics,goal_pose=goal_pose.tolist(),
                native_rotation_from_site=native_offset.tolist()))
            self.tube=SweptConstraint(self.geometry.sim,margin_m=self.config['swept_margin_m'],
                                     grid_m=self.config['swept_grid_m'])
            self.tube.observe();self.physics_observer=self.tube.observe
            self.set_phase('ROUTE',command['command_id'])
            try:
                with self.audit(),self.capture_actions():
                    for point,rotation in poses:
                        self.robot.move_pose('arm',point,rotation=rotation@native_offset,seconds=2.5,pos_tol=.006)
                        if self.success():raise TaskCompleted()
                        if np.linalg.norm(self.robot.get_cartesian('arm')-point)>.012:
                            raise ShadowRejected('NATIVE_RRT_WAYPOINT_NOT_REACHED',report=self.robot.last_motion_report)
                    tolerance=max(ARRIVAL_M,float(np.linalg.norm(np.asarray(command['goal'])-command['actual_end']))+.005)
                    self.move(command['goal'],command['rotation'],command['seconds'],tolerance=tolerance)
                    self.continuation()
            except TaskCompleted:pass
            finally:self.physics_observer=None
            if not self.success():raise ShadowRejected('RRT_TASK_CONTINUATION_FAILED')
            self.tube.observe();self.tube.seal()
            import mujoco
            model_file=folder/'oracle_model.mjb'
            signature=physical_model_signature(self.geometry.sim.model)
            previous=self._saved_models.get(signature)
            if previous is None:
                mujoco.mj_saveModel(self.geometry.sim.model._model,str(model_file),None)
                self._saved_models[signature]=model_file
            else:
                
                
                os.link(previous,model_file)
            self.tube.attach_exact_model(model_file)
            nominal=np.asarray([row['eef'] for row in self.trace if row.get('command_id')==command['command_id']])
            route_points=np.asarray([row['eef'] for row in self.steps if row['phase']=='ROUTE'])
            separation=float(cKDTree(nominal).query(route_points)[0].max()) if len(route_points) else 0.
            if separation<self.config['minimum_path_separation_m']:
                raise ShadowRejected('WITNESS_TOO_CLOSE_TO_NOMINAL',separation_m=separation)
            write_json(folder/'actions.json',self.action_tape)
            tube_hash=self.tube.save(folder/'swept_constraint.npz')
            record.update(verified=True,official_task_success=True,full_arm_audited=True,
                unexpected_contacts=self.unexpected_contacts,board_contacts=self.post_retreat_contacts,
                spatial_separation_m=separation,actions=len(self.action_tape),
                swept_constraint_sha256=tube_hash,oracle_model_sha256=digest_file(model_file),completed_wall_s=time.time())
        except ShadowRejected as exc:record.update(reason=exc.reason,details=exc.details)
        finally:
            self.physics_observer=None
            if hasattr(self,'action_tape'):write_json(folder/'attempt_actions.json',self.action_tape)
            if hasattr(self,'steps'):
                with (folder/'attempt_trajectory.jsonl').open('w') as stream:
                    for row in self.steps:stream.write(json.dumps(row)+'\n')
            record['final_eef']=self.robot.get_cartesian('arm').tolist()
            record['final_native_report']=dict(getattr(self.robot,'last_motion_report',{}))
            record['official_task_success']=self.success()
            write_json(folder/'witness.json',record)
        return record

    def replay(self,spec,witness_folder,folder):
        
        folder=Path(folder);folder.mkdir(parents=True,exist_ok=False)
        tape=json.loads((Path(witness_folder)/'actions.json').read_text())
        result=dict(verified=False,reason=None,witness_source=str(Path(witness_folder).resolve()),
                    witness_replanned_after_geometry=False)
        try:
            self.initialize(spec);self.deadline=time.monotonic()+self.config['witness_timeout_s']
            self.recorder=DualViewRecorder(self.robot,folder,True)
            self.recorder.capture(dict(**clock_fields(self.robot.sim_steps,self.geometry.sim.data.time),
                eef=self.robot.get_cartesian('arm').tolist()),dict(status='INDEPENDENT_RRT_WITNESS',
                gmo_version='NO_DETECTOR',gmo_enabled=False,observe_only=True))
            count=0
            try:
                with self.audit():
                    for item in tape:
                        self.set_phase(item['phase'],item['command_id']);self.carried=set(item['carried_bodies'])
                        self.robot.step_raw(np.asarray(item['action'],float));count+=1
                        if self.success():break
            except TaskCompleted:count+=1
            result.update(verified=self.success(),official_task_success=self.success(),full_arm_audited=True,
                unexpected_contacts=self.unexpected_contacts,board_contacts=self.post_retreat_contacts,
                final_sim_steps=self.robot.sim_steps,executed_actions=count)
            if not result['verified']:result['reason']='FIXED_WITNESS_REPLAY_FAILED'
        except ShadowRejected as exc:result.update(reason=exc.reason,details=exc.details)
        finally:
            if self.recorder:
                result['video']=self.recorder.close(self.robot.sim_steps);self.recorder=None
                if result['video']['status']!='PASS':result.update(verified=False,reason='WITNESS_VIDEO_FAILED')
            for name,rows in (('trajectory.jsonl',self.steps),('physics_contacts.jsonl',self.physics_rows)):
                with (folder/name).open('w') as stream:
                    for row in rows:stream.write(json.dumps(row)+'\n')
            write_json(folder/'result.json',result)
        return result


def motion_specs(verifier,*,preferred_scene=None):
    
    from collision_guardian.vendor.encore.tools.floating_board_scenarios import board_rotation
    at_step={row['sim_steps']:i for i,row in enumerate(verifier.trace)}
    result=[]
    for cid,command in verifier.commands.items():
        first=at_step.get(command['step_start'])
        if first is None:continue
        indices=[first]+[i for i,row in enumerate(verifier.trace) if row.get('command_id')==cid and i!=first]
        points=np.asarray([verifier.trace[i]['eef'] for i in indices])
        arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(points,axis=0),axis=1))]
        full_arc=float(arc[-1])
        endpoint=at_step.get(command['step_end'])
        if endpoint is None:continue
        if verifier.config.get('preserve_interaction_suffix',False) and preferred_scene is None:
            endpoint=interaction_rejoin_index(verifier.trace,cid,first,endpoint)
            indices=[index for index in indices if index<=endpoint]
            points=np.asarray([verifier.trace[index]['eef'] for index in indices])
            arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(points,axis=0),axis=1))]
        direction=np.asarray(command['goal'])-np.asarray(command['start']);length=float(np.linalg.norm(direction))
        if len(indices)<3 or arc[-1]<.04 or length<.03:continue
        direction/=length;rotation,quat=board_rotation(direction)
        local=int(np.argmin(abs(arc-.5*arc[-1])))
        row=verifier.trace[first]
        spec=dict(command_id=cid,activation_index=first,intercept_index=indices[local],
            center=points[local].tolist(),normal=direction.tolist(),rotation=rotation.tolist(),
            quat_wxyz=quat.tolist(),board_size_m=[.20,.012,.16],motion_length_m=full_arc,
            transit_endpoint_index=endpoint,free_transit_length_m=float(arc[-1]),
            activation_fraction=0.,intercept_fraction=float(arc[local]/max(full_arc,1e-9)))
        weight=float(arc[-1])*(3. if row.get('carried_bodies') else 1.)
        if preferred_scene and preferred_scene.get('status')=='READY' and cid==preferred_scene['reference']['command_id']:
            ref=preferred_scene['reference'];spec.update(activation_index=at_step[ref['sim_steps']],
                intercept_index=at_step[ref['intercept_step']],center=preferred_scene['center'],
                normal=preferred_scene['normal'],quat_wxyz=preferred_scene['quat_wxyz'],
                rotation=Rotation.from_quat(np.r_[preferred_scene['quat_wxyz'][1:],preferred_scene['quat_wxyz'][0]]).as_matrix().tolist(),
                board_size_m=preferred_scene['board_size_m'],activation_fraction=ref['activation_fraction'],
                intercept_fraction=ref['intercept_fraction'])
            weight+=100.
        result.append((weight,spec))
    return [spec for _,spec in sorted(result,key=lambda pair:pair[0],reverse=True)]


class PrivateContactTap:
    
    def __init__(self,robot,out):
        from collision_guardian.vendor.encore.tools.guardian_gmo_audit import MicroContactAudit
        self.sim=robot.env.env.sim;self.audit=MicroContactAudit(robot,out);self.last_time=None
        self.step,self.step2=self.sim.step,self.sim.step2
        def observe():
            stamp=float(self.sim.data.time)
            if stamp!=self.last_time:self.audit.observe();self.last_time=stamp
        def step(*args,**kwargs):
            result=self.step(*args,**kwargs);observe();return result
        def step2(*args,**kwargs):
            result=self.step2(*args,**kwargs);observe();return result
        self.sim.step,self.sim.step2=step,step2

    def close(self):
        self.sim.step,self.sim.step2=self.step,self.step2
        self.audit.close()


def load_constraint(path):
    with np.load(path,allow_pickle=False) as arrays:
        if str(arrays['schema'])!='executed-swept-obb-v1':raise ValueError('unsupported swept witness')
        tube=SweptConstraint.__new__(SweptConstraint)
        tube.boxes=arrays['boxes'].copy();tube.obb_centers=arrays['centers'].copy()
        tube.obb_half=arrays['half_extents'].copy();tube.obb_rotations=arrays['rotations'].copy()
        tube.margin=float(arrays['margin_m']);tube.grid=float(arrays['grid_m'])
        tube.ids=arrays['geometry_ids'].copy();tube.frame_ranges=arrays['frame_ranges'].copy()
        tube.geometry_indices=arrays['geometry_indices'].copy();tube.source_positions=arrays['source_positions'].copy()
        tube.source_rotations=arrays['source_rotations'].copy();model_file=Path(path).parent/str(arrays['model_file'])
        tube.exact_model=None;tube.exact_data=None
    if model_file.name:tube.attach_exact_model(model_file)
    count=len(tube.boxes)
    if (not count or tube.boxes.shape!=(count,6) or tube.obb_centers.shape!=(count,3) or
            tube.obb_half.shape!=(count,3) or tube.obb_rotations.shape!=(count,3,3) or
            any(not np.isfinite(value).all() for value in (tube.boxes,tube.obb_centers,tube.obb_half,tube.obb_rotations)) or
            np.any(tube.obb_half<=0) or tube.margin<.006):
        raise ValueError('malformed swept witness')
    return tube


def constructive_scene_valid(scene,*,verify_artifacts=False):
    from collision_guardian.vendor.encore.tools.collision_injection_strict import (geometry_identity,reference_program_metadata,
        original_program_failure,original_control_binding,load)
    from collision_guardian.vendor.encore.tools.collision_video_quality import validate_quality_manifest
    try:
        proof=scene['certification'];size=np.asarray(scene['board_size_m'],float)
        quat=np.asarray(scene['quat_wxyz'],float);normal=np.asarray(scene['normal'],float)
        if (scene.get('schema')!=SCHEMA or scene.get('status')!='READY' or
                scene.get('runtime_pose_policy') not in ('fixed_reference','fixed_paired') or
                proof.get('schema')!=CERTIFICATE_SCHEMA or proof.get('geometry_sha256')!=geometry_identity(scene) or
                scene.get('sampling_policy',{}).get('evaluated_method_used_for_generation') is not False or
                scene['sampling_policy'].get('runtime_geometry_adaptation') is not False or
                not proof.get('source_sha256') or not proof.get('artifacts') or
                size.shape!=(3,) or not np.isfinite(size).all() or np.any(size<=0) or
                quat.shape!=(4,) or not np.isfinite(quat).all() or not np.isclose(np.linalg.norm(quat),1.)):
            return False
        if not scene_goal_access_valid(scene,proof.get('clean_reference')):return False
        rotation=Rotation.from_quat(np.r_[quat[1:],quat[0]]).as_matrix()
        if normal.shape!=(3,) or not np.allclose(rotation[:,1],normal,atol=1e-7):return False
        witness_folder=Path(proof['witness_folder']);witness=load(witness_folder/'witness.json')
        if (witness.get('verified') is not True or witness.get('official_task_success') is not True or
                witness.get('planner')!='independent-joint-rrt-connect' or
                witness.get('witness_precedes_geometry') is not True or
                witness['completed_wall_s']>proof['geometry_committed_wall_s']):return False
        tube_file=witness_folder/'swept_constraint.npz'
        if digest_file(tube_file)!=witness['swept_constraint_sha256']:return False
        if digest_file(witness_folder/'oracle_model.mjb')!=witness['oracle_model_sha256']:return False
        tube=load_constraint(tube_file)
        if tube.intersects(scene['center'],rotation,size):return False
        if physical_model_signature(tube.exact_model)!=proof['physical_model_sha256']:return False
        replay_folder=Path(proof['positive_replay_folder']);replay=load(replay_folder/'result.json')
        if (replay.get('verified') is not True or replay.get('official_task_success') is not True or
                replay.get('full_arm_audited') is not True or replay.get('unexpected_contacts')!=0 or
                replay.get('board_contacts')!=0 or replay.get('witness_replanned_after_geometry') is not False or
                Path(replay['witness_source']).resolve()!=witness_folder.resolve() or
                not validate_quality_manifest(replay_folder)):
            return False
        for row in read_rows(replay_folder/'physics_contacts.jsonl'):
            if any('encore_floating_board_fixture' in c['bodies'] and c['force_n']>=.1 for c in row['contacts']):
                return False
        verdict=original_program_failure(proof['control_folder'],proof['clean_reference'],require_failed_native=False)
        if not verdict['verified']:return False
        if not original_control_binding(scene,proof['control_folder'],proof['clean_reference'])['matched']:return False
        metadata=reference_program_metadata(proof['clean_reference'])
        if metadata['program_sha256']!=proof['original_program_sha256']:return False
        if verify_artifacts:
            for name,expected in {**proof['source_sha256'],**proof['artifacts']}.items():
                if not Path(name).is_file() or digest_file(name)!=expected:return False
        return True
    except (KeyError,OSError,ValueError,TypeError):return False


def reference_for_spec(oracle,spec):
    row=oracle.trace[spec['activation_index']];command=oracle.commands[spec['command_id']]
    return dict(command_id=spec['command_id'],command_step=int(row['sim_steps']-command['step_start']),
        sim_steps=row['sim_steps'],eef=row['eef'],goal=command['goal'],rotation=command['rotation'],
        motion_direction=(np.asarray(command['goal'])-command['start']).tolist(),
        intercept_step=oracle.trace[spec['intercept_index']]['sim_steps'],motion_length_m=spec['motion_length_m'],
        activation_fraction=spec['activation_fraction'],intercept_fraction=spec['intercept_fraction'],
        carried_bodies=row.get('carried_bodies',[]),qpos=oracle.arrays['qpos'][row['state_index']].tolist(),
        qvel=oracle.arrays['qvel'][row['state_index']].tolist())



def shape_allowed(oracle,spec,center,rotation,quat,size):
    activation=oracle.trace[spec['activation_index']];command=oracle.commands[spec['command_id']]
    guard=oracle.active_goal_access
    if guard is not None and guard.overlaps(center,rotation,size):return False
    oracle.geometry.resize(size)
    oracle.geometry.restore_step(oracle.arrays,activation['state_index']);oracle.geometry.pin(center,quat)
    if oracle.geometry.overlaps():return False
    return guard is not None or not oracle.geometry.goal_overlaps(command['goal'],activation['eef'],
        activation.get('carried_bodies',[]),command['rotation'])


def constrained_boxes(oracle,spec,*,group='tool'):
    
    from collision_guardian.vendor.encore.tools.floating_board_scenarios import board_rotation,moving_robot
    from collision_guardian.vendor.encore.tools.floating_board_detours import geom_corners
    activation=oracle.trace[spec['activation_index']];command=oracle.commands[spec['command_id']]
    indices=[i for i,row in enumerate(oracle.trace) if row.get('command_id')==spec['command_id'] and
        i<=spec.get('transit_endpoint_index',len(oracle.trace)-1)]
    points=np.asarray([oracle.trace[i]['eef'] for i in indices]);arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(points,axis=0),axis=1))]
    base_rotation=np.asarray(spec['rotation']);seen=set();constructed=[];stats={}
    def count(name):stats[name]=stats.get(name,0)+1
    for fraction in (.5,.35,.65,.8,.2):
        local=int(np.argmin(abs(arc-fraction*arc[-1])));index=indices[local];row=oracle.trace[index]
        oracle.geometry.restore_step(oracle.arrays,row['state_index'])
        m=oracle.geometry.sim.model
        if group=='tool':
            ids=[g for g in oracle.geometry.physical if (m.body(int(m.geom_bodyid[g])).name or '').startswith('gripper0') or
                 m.body(int(m.geom_bodyid[g])).name in row.get('carried_bodies',[])]
        elif group=='arm':
            
            
            
            ids=[g for g in oracle.geometry.physical if
                (m.body(int(m.geom_bodyid[g])).name or '') in {f'robot0_link{k}' for k in range(3,8)}]
        else:raise ValueError('UNKNOWN_INTERCEPTION_GROUP')
        if not ids:continue
        clouds=[geom_corners(oracle.geometry.sim,g) for g in ids];cloud=np.concatenate(clouds)
        reference=np.asarray(row['eef']) if group=='tool' else cloud.mean(axis=0)
        anchors=[reference,*[(chunk.min(axis=0)+chunk.max(axis=0))/2 for chunk in clouds]]
        for angle in oracle.config['angles_deg']:
            turn=Rotation.from_rotvec(base_rotation[:,0]*np.deg2rad(angle)).as_matrix()@base_rotation
            normal=turn[:,1];quat=Rotation.from_matrix(turn).as_quat();quat=np.r_[quat[3],quat[:3]]
            local_cloud=cloud@turn;mid=(local_cloud.min(axis=0)+local_cloud.max(axis=0))/2
            mid[1]=reference@normal
            centers=[turn@mid,*anchors]
            span=np.ptp(local_cloud,axis=0)
            sizes=[[min(.26,max(.06,span[0]+.012)),.016,min(.26,max(.06,span[2]+.012))],*oracle.config['size_bank_m']]
            for center in centers:
                coarse=(tuple(np.round(center/.004).astype(int)),round(angle,2))
                if coarse in seen:continue
                seen.add(coarse)
                def valid(size):return shape_allowed(oracle,spec,center,turn,quat,size)
                for size in sizes:
                    box=oracle.tube.construct(center,turn,size,valid=valid)
                    if box is None or min(box['board_size_m'][0],box['board_size_m'][2])<.018:
                        count('NO_FEASIBLE_SIZE_IN_DOMAIN');continue
                    oracle.geometry.resize(box['board_size_m'])
                    oracle.geometry.restore_step(oracle.arrays,row['state_index']);oracle.geometry.pin(center,quat)
                    hits=[h for h in oracle.geometry.overlaps(clearance=0.) if moving_robot(h['body']) or h['body'] in row.get('carried_bodies',[])]
                    if not hits:count('NO_NOMINAL_INTERCEPTION');continue
                    score=sum(min(.02,-h['distance_m']) for h in hits)+.03*len(set(h['body'] for h in hits))+np.prod(box['board_size_m'])*20
                    score+=.10*len({h['body'] for h in hits if h['body'].startswith('robot0_link')})
                    candidate=dict(spec,center=np.asarray(center).tolist(),rotation=turn.tolist(),normal=normal.tolist(),
                        quat_wxyz=quat.tolist(),board_size_m=box['board_size_m'],intercept_index=index,
                        intercept_fraction=float(arc[local]/max(spec['motion_length_m'],1e-9)),constraint_scale=box['feasible_scale'],
                        constraint_created_before_counterfactual=True,geometry_committed_wall_s=time.time(),
                        nominal_interception=hits,nominal_score=float(score),interception_group=group)
                    constructed.append(candidate);count('CONSTRUCTED_WITH_REACHABILITY_CONSTRAINT')
    unique={}
    for candidate in sorted(constructed,key=lambda c:c['nominal_score'],reverse=True):
        key=tuple(np.round(np.r_[candidate['center'],candidate['quat_wxyz'],candidate['board_size_m']],4))
        unique.setdefault(key,candidate)
    return list(unique.values()),stats



def diverse_candidates(candidates,limit):
    
    selected=[];seen=set();remaining=[]
    for candidate in candidates:
        size=np.asarray(candidate['board_size_m'])
        key=(tuple(np.round(np.asarray(candidate['center'])/.02).astype(int)),
            tuple(np.round(np.asarray(candidate['normal'])/.3).astype(int)),
            tuple(sorted({hit['body'] for hit in candidate['nominal_interception']})),
            int(np.floor(np.log2(max(size[0],size[2])/.02))))
        if key in seen:remaining.append(candidate);continue
        seen.add(key);selected.append(candidate)
        if len(selected)>=limit:return selected
    return (selected+remaining)[:limit]



def refined_boxes(oracle,spec,candidates):
    
    from collision_guardian.vendor.encore.tools.floating_board_scenarios import moving_robot
    results=[]
    for base in diverse_candidates(candidates,oracle.config.get('growth_seed_count',4)):
        center=np.asarray(base['center']);turn=np.asarray(base['rotation']);quat=base['quat_wxyz']
        maximum=np.maximum(base['board_size_m'],oracle.config.get('growth_max_size_m',[.6,.04,.5]))
        grown=grow_feasible_boxes(oracle.tube,center,turn,base['board_size_m'],maximum,
            valid=lambda size:shape_allowed(oracle,spec,center,turn,quat,size))
        for box in grown:
            if np.allclose(box['board_size_m'],base['board_size_m'],atol=1e-5,rtol=0):continue
            row=oracle.trace[base['intercept_index']]
            oracle.geometry.resize(box['board_size_m'])
            oracle.geometry.restore_step(oracle.arrays,row['state_index']);oracle.geometry.pin(center,quat)
            hits=[hit for hit in oracle.geometry.overlaps(clearance=0.) if
                moving_robot(hit['body']) or hit['body'] in row.get('carried_bodies',[])]
            if not hits:continue
            score=sum(min(.02,-hit['distance_m']) for hit in hits)+.03*len({hit['body'] for hit in hits})
            score+=.10*len({hit['body'] for hit in hits if hit['body'].startswith('robot0_link')})
            score+=np.prod(box['board_size_m'])*20
            results.append(dict(base,board_size_m=box['board_size_m'],nominal_interception=hits,
                nominal_score=float(score),geometry_committed_wall_s=time.time(),
                constraint_scale=min(box['feasible_scales_xyz']),dimension_growth='independent-axes',
                feasible_scales_xyz=box['feasible_scales_xyz']))
    return sorted(results,key=lambda box:box['nominal_score'],reverse=True)


def constrained_batches(oracle,spec,folder,scene,progress):
    for group in oracle.config.get('interception_groups',['tool']):
        progress('OPTIMIZING_INSIDE_REACHABLE_DOMAIN',motion_command=spec['command_id'],interception_group=group)
        candidates,statistics=constrained_boxes(oracle,spec,group=group)
        scene['candidates_checked']+=sum(statistics.values())
        write_json(folder/f'constraint_domain_{group}.json',dict(statistics=statistics,candidates=candidates,
            independent_witness_available_before_all_geometry=True,interception_group=group))
        limit=oracle.config.get('max_counterfactuals_per_group',oracle.config['max_counterfactuals_per_witness'])
        yield from diverse_candidates(candidates,limit)
        if oracle.config.get('independent_dimension_growth',False):
            progress('GROWING_WITHIN_GOAL_AND_WITNESS_CONSTRAINTS',motion_command=spec['command_id'],interception_group=group)
            refined=refined_boxes(oracle,spec,candidates)
            write_json(folder/f'constraint_growth_{group}.json',refined)
            scene['candidates_checked']+=len(refined)
            yield from diverse_candidates(refined,oracle.config.get('max_growth_counterfactuals_per_group',4))


def sample_rrt_constrained(robot,clean,suite,task,episode,master=700,*,output=None,max_trials=None):
    





    from collision_guardian.vendor.encore.tools.floating_board_scenarios import derived_rng,PARK
    from collision_guardian.vendor.encore.tools.collision_injection_strict import (reference_program_metadata,geometry_identity,
        original_program_failure,run_original_control,load)
    from collision_guardian.vendor.encore.tools.collision_video_quality import validate_quality_manifest
    clean=Path(clean);config=configuration()
    output=Path(output) if output is not None else clean.parent/'private_rrt_generation'
    output.mkdir(parents=True,exist_ok=False)
    scene=dict(schema=SCHEMA,status='INJECTION_FAILED',reason=None,suite=suite,task=task,
        episode=episode,master_seed=master,sampling_policy=dict(POLICY),runtime_pose_policy='fixed_reference',
        witnesses_attempted=0,counterfactuals=0,candidates_checked=0,rejections=[],
        geometry_frozen=False,configuration=config,reference_tolerance_m=.02)
    def progress(status,**fields):
        wall=time.time()
        with (output/'timing_events.jsonl').open('a') as stream:
            stream.write(json.dumps(dict(stage=status,timestamp=datetime.fromtimestamp(wall,ZoneInfo('Asia/Shanghai')).isoformat(),
                wall_time_s=wall,monotonic_s=time.monotonic(),**fields))+'\n')
        write_json(output/'progress.json',dict(status=status,witnesses=scene['witnesses_attempted'],
            counterfactuals=scene['counterfactuals'],geometry_candidates=scene['candidates_checked'],**fields))
    try:
        metadata=reference_program_metadata(clean)
        if not read_rows(clean/'results.jsonl')[-1].get('benchmark_success'):
            scene['reason']='CLEAN_TASK_NOT_SUCCESSFUL';return scene
        if not validate_quality_manifest(clean):scene['reason']='CLEAN_VIDEO_CONTENT_INVALID';return scene
        rng,seed=derived_rng(master,suite,task,episode);scene['seed']=seed
        oracle=IndependentTaskOracle(robot,clean,config=config)
        try:
            
            
            specs=motion_specs(oracle)[:config['max_motions']]
            limit=config['max_counterfactuals_per_case'] if max_trials is None else int(max_trials)
            for path_attempt in range(config['witnesses_per_motion']):
                for motion_number,spec in enumerate(specs):
                    if scene['counterfactuals']>=limit:break
                    scene['witnesses_attempted']+=1
                    witness_folder=output/f"witness_{scene['witnesses_attempted']:03d}"
                    progress('CONSTRUCTING_INDEPENDENT_WITNESS',motion_command=spec['command_id'])
                    styles=config.get('witness_styles',['endpoint-offset'])
                    style=styles[path_attempt%len(styles)]
                    witness_seed=int(rng.integers(0,2**32-1))
                    witness=oracle.witness(spec,np.random.default_rng(witness_seed),witness_folder,style=style,rng_seed=witness_seed)
                    if not witness['verified']:
                        scene['rejections'].append(dict(stage='independent_witness',command_id=spec['command_id'],
                            reason=witness['reason'],details_file=str(witness_folder/'witness.json')))
                        continue
                    oracle.active_goal_access=oracle.goal_access.from_command(spec['command_id']) if oracle.goal_access is not None else None
                    goal_file=witness_folder/'goal_access_columns.json'
                    if oracle.active_goal_access is not None:write_json(goal_file,oracle.active_goal_access.record())
                    for candidate in constrained_batches(oracle,spec,witness_folder,scene,progress):
                        if scene['counterfactuals']>=limit:break
                        scene['counterfactuals']+=1
                        trial=output/f"counterfactual_{scene['counterfactuals']:03d}"
                        trial.mkdir(exist_ok=False)
                        oracle.geometry.resize(candidate['board_size_m'])
                        preliminary=dict(scene,status='CANDIDATE',board_size_m=candidate['board_size_m'],
                            center=candidate['center'],normal=candidate['normal'],quat_wxyz=candidate['quat_wxyz'],
                            reference=reference_for_spec(oracle,candidate),geometry_frozen=True,
                            geometry_committed_wall_s=candidate['geometry_committed_wall_s'],
                            generation_constraint=dict(kind='executed-independent-rrt-swept-volume',
                                witness_file=str((witness_folder/'witness.json').resolve()),
                                swept_constraint_file=str((witness_folder/'swept_constraint.npz').resolve()),
                                feasible_scale=candidate['constraint_scale'],nominal_interception=candidate['nominal_interception'],
                                interception_group=candidate['interception_group'],
                                goal_access_file=str(goal_file.resolve()) if oracle.active_goal_access is not None else None,
                                goal_access_file_sha256=digest_file(goal_file) if oracle.active_goal_access is not None else None),
                            certification=dict(initial_fingerprint=load(clean/'initial_pair.json')['fingerprint'],
                                physical_model_sha256=physical_model_signature(oracle.geometry.sim.model)))
                        progress('MEASURING_ORIGINAL_TASK_IMPACT',trial=scene['counterfactuals'])
                        verdict=run_original_control(preliminary,trial,metadata,clean,policy=POLICY,require_failed_native=False)
                        if not verdict['verified']:
                            scene['rejections'].append(dict(stage='task_interference',reason=verdict['reason'],
                                details_file=str(trial/'original_program_verdict.json')))
                            continue
                        
                        
                        
                        progress('REPLAYING_FIXED_INDEPENDENT_WITNESS',trial=scene['counterfactuals'])
                        replay_folder=trial/'independent_witness_replay'
                        replay=oracle.replay(candidate,witness_folder,replay_folder)
                        if not replay['verified']:
                            scene['rejections'].append(dict(stage='constraint_regression',reason=replay['reason'],
                                details_file=str(replay_folder/'result.json')))
                            continue
                        final=copy.deepcopy(preliminary)
                        final.update(status='READY',reason=None,counterfactuals=scene['counterfactuals'],
                            witnesses_attempted=scene['witnesses_attempted'],candidates_checked=scene['candidates_checked'],
                            rejections=copy.deepcopy(scene['rejections']),
                            verified_detour=dict(verified=True,verified_modes=['independent-rrt-connect'],
                                task_completed=True,clearance_m=config['swept_margin_m'],
                                recorded_replay=dict(path=str(replay_folder.resolve()))))
                        artifacts={}
                        for folder in (witness_folder,trial):
                            for path in folder.rglob('*'):
                                if path.is_file():artifacts[str(path.resolve())]=digest_file(path)
                        sources={str((clean/name).resolve()):digest_file(clean/name) for name in
                            ('reference_steps.jsonl','commands.jsonl','private_reference_states.npz','results.jsonl','initial_pair.json')}
                        for key in ('program','bddl','config','snapshot'):sources[metadata[key]]=metadata[key+'_sha256']
                        for name in ('tools/task_preserving_rrt.py','tools/injection_rrt.py','tools/private_sim_state.py','tools/injection_goal_access.py',
                            'tools/injection_constraint_opt.py','tools/injection_rrt_witness_strategies.py','configs/injection_rrt_v3.json',
                            'tools/task_preserving_injection.py','tools/collision_injection_strict.py','tools/collision_video_quality.py',
                            'tools/floating_board_scenarios.py','tools/floating_board_detection.py','tools/fair_run.py'):
                            snapshot=output/'implementation'/name
                            snapshot.parent.mkdir(parents=True,exist_ok=True)
                            shutil.copy2(ROOT/name,snapshot)
                            sources[str(snapshot.resolve())]=digest_file(snapshot)
                        final['certification'].update(schema=CERTIFICATE_SCHEMA,geometry_sha256=geometry_identity(final),
                            witness_folder=str(witness_folder.resolve()),positive_replay_folder=str(replay_folder.resolve()),
                            control_folder=verdict['control_folder'],clean_reference=str(clean.resolve()),
                            geometry_committed_wall_s=candidate['geometry_committed_wall_s'],
                            original_program_sha256=metadata['program_sha256'],original_program_failure=True,
                            official_task_success=True,full_arm_audited=True,independent_witness=True,
                            source_sha256=sources,artifacts=artifacts)
                        final.pop('sha256',None)
                        final['sha256']=hashlib.sha256(json.dumps(final,sort_keys=True).encode()).hexdigest()
                        if not constructive_scene_valid(final,verify_artifacts=True):
                            raise RuntimeError('CONSTRUCTIVE_CERTIFICATE_AUDIT_FAILED')
                        scene['status']='READY'
                        write_json(output/'generation.json',final);progress('READY',geometry_frozen=True)
                        return final
                if scene['counterfactuals']>=limit:break
            scene['reason']='CONSTRAINED_OPTIMIZATION_BUDGET_EXHAUSTED'
            return scene
        finally:
            oracle.close();oracle.geometry.pin(PARK,[1.,0.,0.,0.])
    finally:
        progress('GENERATION_FINISH',result=scene['status'],reason=scene.get('reason'))
        if scene['status']!='READY':
            write_json(output/'search_attempts.json',scene)
