




import json
from collections import deque
from pathlib import Path
from types import SimpleNamespace as NS
import numpy as np


class NativeHistory:
    def __init__(self, robot, folder):
        self.robot=robot;self.folder=Path(folder);self.folder.mkdir(parents=True,exist_ok=True)
        self.history=[];self.tools=[];self.command=None;self.last_sample=-1
        self.closed=robot._grip_cmd>0;self.close=None
        self.replay_motion=deque(maxlen=8)
        self.replay_clips={}
        self.last_program_pick_close=None
        self.pick_lift_views=[]
        self.replay_reference=None
        self.reference=self.capture();self.reference_step=int(robot.sim_steps)
        np.savez_compressed(self.folder/'initial_rgbd.npz',**self.reference)

    def capture(self):
        f=self.robot.capture('cam_high')
        return {k:np.asarray(getattr(f,k)).copy() for k in ('rgb','depth','intrinsics','t_base_cam')}

    def pose(self):
        return dict(step=int(self.robot.sim_steps),xyz=self.robot.get_cartesian().tolist(),
                    rotation=self.robot.get_tool_rotation().tolist(),gripper=self.robot.get_gripper())

    def start(self,name,parameters):
        if self.command is not None:raise ValueError('native history command already active')
        self.command=dict(name=name,parameters=parameters,start=self.pose(),
                          gripper_closed_at_start=self.closed)
        self.replay_motion.clear()
        self.pick_lift_views=[]
        self.replay_reference=None
        if name=='pi0_pick':
            try:
                path=self.folder/f'pick_start_{len(self.tools):04d}.npz'
                np.savez_compressed(path,**self.capture())
            except (RuntimeError,OSError,ValueError):
                pass  
            else:
                self.replay_reference=path

    def finish(self):
        if self.command is None:raise ValueError('native history has no active command')
        command=self.command;self.command=None;command['end']=self.pose()
        command['gripper_closed_at_end']=self.closed;self.tools.append(command)
        clip=command.pop('_replay_clip',None)
        last_close=command.pop('_last_pick_close',None)
        if command['name']=='pi0_pick':
            if last_close is not None:
                last_close = dict(last_close, lift_views=self.pick_lift_views)
                command['hold_observation_steps'] = [pose['step'] for pose, _ in self.pick_lift_views]
            self.last_program_pick_close=(command['end']['step'],last_close)
        if clip is not None:
            self.replay_clips[command['end']['step']]=clip
            if len(self.replay_clips)>4:
                self.replay_clips.pop(next(iter(self.replay_clips)))
        with (self.folder/'native_tools.jsonl').open('a') as f:f.write(json.dumps(command,allow_nan=False)+'\n')
        if command['name'] in ('move_to','move_pose','rotate_wrist','rotate_pitch'):
            p=command['parameters'];end=command['end']
            self.history.append(dict(op='move',tool=command['name'],xyz=p.get('xyz',end['xyz']),
                start_step=command['start']['step'],end_step=end['step'],
                actual_eef=end['xyz'],actual_rotation=end['rotation'],gripper=end['gripper'],
                parameters=p))

    def before_step(self):
        now=self.robot._grip_cmd>0
        if now==self.closed:return
        pose=self.pose()
        row=dict(op='grip',width=0. if now else .08,release_eef=pose['xyz'],rotation=pose['rotation'],
            start_step=pose['step'],end_step=pose['step'],actual_eef=pose['xyz'],
            actual_rotation=pose['rotation'],gripper_before=pose['gripper'],
            tool=None if self.command is None else self.command['name'])
        if not now:
            
            
            row.update(self.release_intent(pose))
        self.history.append(row);self.closed=now
        if self.pick_active():
            self.pick_lift_views=[]
        if now:
            frame=self.capture();self.close=dict(pose=pose,frame=frame)
            path=self.folder/f'close_{pose["step"]:05d}.npz'
            np.savez_compressed(path,**frame)
            if self.pick_active():
                from guardian_runtime.grasp_replay import select_approach
                native_program = self.recording_pick()
                approach = select_approach(self.replay_motion, self.command['start']['step'], pose) if native_program else []
                record=dict(path=approach,frame=path,close_step=pose['step'],
                    close_xyz=pose['xyz'],close_rotation=pose['rotation'],
                    before_frame=self.replay_reference,before_step=self.command['start']['step'])
                self.command['_last_pick_close']=record
                if native_program and (approach or '_replay_clip' not in self.command):
                    self.command['_replay_clip']=record

    def pick_active(self):
        return self.command is not None and self.command['name']=='pi0_pick'

    def recording_pick(self):
        phase=getattr(getattr(self.robot,'_avoidance_monitor',None),'phase','PROGRAM')
        return self.pick_active() and phase=='PROGRAM'

    def release_intent(self, pose):
        command=self.command or {}
        name=command.get('name')
        original=command.get('parameters',{})
        parameters={}
        for wrapper in ('kw','kwargs'):
            if isinstance(original.get(wrapper),dict):parameters.update(original[wrapper])
        parameters.update({k:v for k,v in original.items() if k not in ('kw','kwargs')})
        grip=parameters.get('gripper',-1. if name=='set_gripper' else None)
        explicit=(name=='release' or
            name in ('set_gripper','move_to','move_pose') and
            isinstance(grip,(int,float,np.number)) and grip<0)
        result=dict(placement_intent=False,intended_release_xyz=None,
                    placement_intent_source=name)
        if not explicit:
            return dict(result,placement_intent_reason='NOT_EXPLICIT_RELEASE')
        if self.close is None:
            return dict(result,placement_intent_reason='NO_RECORDED_CLOSE')
        close_step=self.close['pose']['step']
        transport=next((c for c in reversed(self.tools)
            if c['name'] in ('move_to','move_pose')
            and c.get('gripper_closed_at_start') is True
            and c.get('gripper_closed_at_end') is True
            and c['start']['step']>=close_step
            and c['end']['step']>c['start']['step']
            and c['end']['step']<=pose['step']
            and c['parameters'].get('xyz') is not None),None)
        if transport is None:
            return dict(result,placement_intent_reason='NO_POST_CLOSE_TRANSPORT')
        return dict(result,placement_intent=True,
            intended_release_xyz=transport['parameters']['xyz'],
            placement_intent_reason='EXPLICIT_RELEASE_AFTER_CLOSED_TRANSPORT',
            placement_transport_start_step=transport['start']['step'],
            placement_transport_end_step=transport['end']['step'])

    def after_step(self):
        pose=self.pose()
        with (self.folder/'native_motion.jsonl').open('a') as f:f.write(json.dumps(pose,allow_nan=False)+'\n')
        if self.recording_pick() and not self.closed:
            if not self.replay_motion or pose['step']-self.replay_motion[-1]['end_step']>=4:
                self.replay_motion.append(dict(tool='measured_native_motion',end_step=pose['step'],
                    actual_eef=pose['xyz'],actual_rotation=pose['rotation']))
        else:
            self.replay_motion.clear()
        
        
        if self.pick_active() and self.closed:
            self.record_lift_view(pose)
        
        
        if pose['step']-self.last_sample>=10:
            row=dict(op='move',tool='measured_native_motion',xyz=pose['xyz'],
                actual_eef=pose['xyz'],actual_rotation=pose['rotation'],
                start_step=pose['step'],end_step=pose['step'],gripper=pose['gripper'])
            self.history.append(row)
            self.last_sample=pose['step']

    def record_lift_view(self, pose):
        close = self.command.get('_last_pick_close')
        if close is None or len(self.pick_lift_views) >= 5:
            return
        xyz = np.asarray(pose['xyz'])
        gap = pose['gripper']['width_m']
        if (not .003 < gap < .070 or pose['step']-close['close_step'] < 4
                or xyz[2]-close['close_xyz'][2] < .045):
            return
        if self.pick_lift_views and np.linalg.norm(xyz-self.pick_lift_views[-1][0]['xyz']) < .045:
            return
        views = {}
        for camera in ('cam_high', 'cam_arm_wrist'):
            try:
                views[camera] = self.robot.capture(camera)
            except (RuntimeError, ValueError, OSError):
                continue
        if views:
            self.pick_lift_views.append((pose, views))

    def wire(self):
        data=dict(history=self.history,tools=self.tools,step=self.reference_step,
                  close_pose=None if self.close is None else self.close['pose'])
        arrays=[self.reference[k] for k in ('rgb','depth','intrinsics','t_base_cam')]
        if self.close is not None:arrays.extend(self.close['frame'][k] for k in ('rgb','depth','intrinsics','t_base_cam'))
        return data,arrays


def legacy_hints(legacy):
    if legacy is None:return {}
    target=getattr(legacy,'target_before',None)
    component=None
    if target is not None and getattr(target,'observed',False):
        center=list(target.center);extent=list(target.extent)
        if len(center)>=3 and len(extent)>=3:
            component=dict(cx=float(center[0]),cy=float(center[1]),dx=float(extent[0]),
                dy=float(extent[1]),top=float(center[2]+extent[2]/2),h=float(extent[2]))
    code=next((e.get('diag') for e in reversed(legacy.events) if e.get('code')=='DIAGNOSIS'),None)
    return dict(target=component,receiver_anchor=getattr(legacy,'receiver_anchor',None),diagnosis=code,
                pick_prompt=getattr(legacy,'pick_prompt',None),
                locked_reference=getattr(legacy,'_locked_reference',None))


def measured_context(reference,arrays,public_frame,hints):
    
    from recovery_agent import sensor_frontend as sensor
    from recovery_agent.evidence_verifier import intent_reference,geometry
    frame=public_frame(arrays[:4])
    table,components=sensor.clusters_from_frame(frame,'pose',cell_xy=.006,cell_z=.0125)
    history=reference['history'];closes=[c for c in history if c['op']=='grip' and c['width']<.025]
    releases=[c for c in history if c['op']=='grip' and c['width']>=.025
              and c.get('placement_intent') is True]
    grasp=None;fit=None;close_eef=None;close_rotation=None
    close=reference.get('close_pose')
    if close is not None:
        close_eef=np.asarray(close['xyz']);close_rotation=np.asarray(close['rotation'])
        grasp=NS(close_eef=close_eef,center=None)
        if len(arrays)>=8:
            _,observed=sensor.clusters_from_frame(public_frame(arrays[4:8]),'pose',cell_xy=.006,cell_z=.0125)
            choices=[c for c in observed if len(c['points'])>=30 and max(c['dx'],c['dy'])<.32]
            picked=intent_reference(choices,close_eef)
            if picked is not None:
                center=geometry(picked['points'])['center'];fit=dict(center=center,blob=picked)
                grasp.center=center
    placement=NS(goal_xyz=np.asarray(releases[-1].get('intended_release_xyz') or releases[-1]['release_eef'])) if releases else None
    reference_anchor=hints.get('target')
    locked_source=None
    locked=hints.get('locked_reference')
    if locked is not None:
        from recovery_agent.evidence_verifier import measured_component
        locked_source=measured_component(locked)
    goal_anchor=None
    if hints.get('receiver_anchor') is not None:
        p=hints['receiver_anchor'];goal_anchor=dict(cx=float(p[0]),cy=float(p[1]),top=float(p[2]))
    return dict(_pose_clean_observation=(frame,table,components,sensor._deproject_all(frame)),
        _pose_clean_step=reference['step'],_native_command_history=history,
        _pose_fit_at_close=fit,_pose_grasp_eef=close_eef,_pose_grasp_rotation=close_rotation,
        _target=NS(anchor=reference_anchor,current=reference_anchor,verdict=NS(code=hints.get('diagnosis') or 'UNAVAILABLE')),
        _goal=NS(anchor=goal_anchor),_recovery=NS(placement=placement,grasp=grasp),_last_diagnosis=None,
        _locked_source=locked_source)


def reference_source(instruction,tools):
    
    return ('"""Actual public RPent tool intentions; historical, not a fresh plan.\n'
        'No frozen task program exists in this online RPent run.\n'
        'Use the measured Agent API; old coordinates may be stale.\n"""\n'
        +'instruction = '+repr(instruction)+'\n'
        +'recorded_tool_calls = '+repr(tools)+'\n'
        +'def move(api, xyz, rotation=None, seconds=.6):\n    return api.move(xyz,rotation,seconds)\n'
        +'def grip(api, width_m):\n    return api.grip(width_m)\n'
        +'def settle(api, seconds=.5):\n    return api.settle(seconds)\n'
        +'def graspvla(api, text, hint_xyz=None, max_native_steps=200):\n    return api.graspvla(text,hint_xyz,max_native_steps)\n')
