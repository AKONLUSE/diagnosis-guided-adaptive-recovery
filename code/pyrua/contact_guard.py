
from __future__ import annotations
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
import json,os,time,uuid
import numpy as np

GOAL_PROXIMITY_M=.05
CONTEXT_NAME='bridge_command_goal.json'

def xyz(value):
    value=json.loads(value) if isinstance(value,str) else value
    p=np.asarray(value,float)
    if p.shape!=(3,) or not np.isfinite(p).all():raise ValueError('Bridge contact goal must be finite world XYZ in metres')
    return p.tolist()

def decision(context,position,*,phase='PROGRAM',passive=False):
    distance=None
    if context.get('active') and context.get('goal_xyz') is not None:
        distance=float(np.linalg.norm(np.asarray(xyz(context['goal_xyz']))-np.asarray(xyz(position))))
    near=distance is not None and distance<=GOAL_PROXIMITY_M+1e-9
    closing=bool(context.get('active') and context.get('closing_gripper'))
    enabled=phase!='RETREAT' and (passive or not closing and not near)
    reason=('RETREAT' if phase=='RETREAT' else 'PASSIVE_RECORDING' if passive else
        'CLOSING_GRIPPER' if closing else 'WITHIN_5CM_OF_DECLARED_GOAL' if near else
        'GOAL_UNAVAILABLE' if distance is None else 'OUTSIDE_5CM')
    return dict(enabled=bool(enabled),reason=reason,goal_distance_m=distance,
        near_goal=bool(near),closing_gripper=closing,threshold_m=GOAL_PROXIMITY_M,
        goal_source=context.get('goal_source'),command_id=context.get('command_id'))

def atomic_context(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    pending=path.with_name(path.name+f'.{os.getpid()}.{uuid.uuid4().hex}.pending')
    pending.write_text(json.dumps(value,allow_nan=False));pending.replace(path)

@contextmanager
def command_context(path,name,parameters,*,contact_goal=None,eef=None):
    path=Path(path)
    try:previous=json.loads(path.read_text())
    except (OSError,ValueError):previous={}
    if previous.get('owner_pid')!=os.getpid():previous={}
    goal=None;source=None
    if name in ('move_to','move_pose'):
        goal=xyz(parameters['xyz']);source='original_declared_cartesian_goal'
    elif name in ('pi0_pick','pi0_doubled'):
        goal=xyz(contact_goal);source='planner_declared_contact_tcp_from_public_perception'
    elif name in ('rotate_pitch','rotate_wrist'):
        goal=xyz(eef);source='declared_stationary_pose_goal'
    context=dict(active=True,owner_pid=os.getpid(),command_id=uuid.uuid4().hex,
        tool_name=name,goal_xyz=goal,goal_source=source,
        closing_gripper=name=='set_gripper' and float(parameters.get('gripper',-1))>0,
        created_monotonic_s=time.monotonic(),private_gt_used=False)
    atomic_context(path,context)
    try:yield context
    finally:atomic_context(path,previous if previous.get('active') else dict(active=False,owner_pid=os.getpid()))

class WorkerGate:
    def __init__(self,monitor,robot):
        self.monitor,self.robot=monitor,robot
        self.detector=monitor.alarm
        self.path=monitor.out/CONTEXT_NAME
        self.last_step=None;self.context={};self.status=None
        self.suppressed_raw_alarms=0
        self.passive=os.environ.get('AVOIDANCE_PASSIVE','0')=='1'

    def log(self,event,**fields):
        with (self.monitor.out/'bridge_goal_guard.jsonl').open('a') as f:
            f.write(json.dumps(dict(event=event,native_step=int(self.robot.sim_steps),
                monotonic_s=time.monotonic(),**fields),allow_nan=False)+'\n')

    def refresh(self,*,force_context=False):
        m=self.monitor
        if force_context or self.last_step!=m.steps:
            try:self.context=json.loads(self.path.read_text())
            except (OSError,ValueError):self.context={}
            self.last_step=m.steps
        try:status=decision(self.context,self.robot.get_cartesian(),phase=m.phase,passive=self.passive)
        except (ValueError,TypeError,KeyError):
            status=decision({},self.robot.get_cartesian(),phase=m.phase,passive=self.passive)
            status['context_error']='INVALID_PUBLIC_COMMAND_CONTEXT'
        if self.status is None or status['enabled']!=self.status['enabled']:
            
            
            self.detector.reset()
            self.log('BRIDGE_GOAL_GATE_CHANGED',**status)
        self.status=status
        if not status['enabled']:m.alert=None
        return status

class GatedAlarm:
    def __init__(self,detector,gate):self.detector,self.gate=detector,gate
    def __getattr__(self,name):return getattr(self.detector,name)
    def reset(self):return self.detector.reset()
    def update(self,time_s,residual,phase):
        status=self.gate.refresh()
        raw=self.detector.update(time_s,residual,phase)
        if not status['enabled']:
            if raw.get('alarm'):
                self.gate.suppressed_raw_alarms+=1
                self.gate.log('BRIDGE_GOAL_GATE_SUPPRESSED_ALARM',score=float(raw['score']),**status)
            return dict(raw,alarm=False)
        return raw

def attach_worker(monitor,robot):
    if getattr(monitor,'_bridge_goal_gate',None) is not None:return monitor._bridge_goal_gate
    gate=WorkerGate(monitor,robot)
    monitor.alarm=GatedAlarm(monitor.alarm,gate)
    original_packet=monitor.packet
    def packet():
        status=gate.refresh(force_context=True)
        return dict(original_packet(),bridge_goal_guard=dict(status,
            suppressed_raw_alarms=gate.suppressed_raw_alarms))
    monitor.packet=packet;monitor.inner._avoidance_packet=packet;monitor._bridge_goal_gate=gate
    return gate

def install_worker():
    from collision_guardian import env_server
    original=env_server.install_avoidance_worker
    if getattr(original,'_bridge_goal_gate_installed',False):return
    def install(robot,out):
        monitor,provenance=original(robot,out)
        attach_worker(monitor,robot)
        return monitor,dict(provenance,bridge_goal_proximity_m=GOAL_PROXIMITY_M,
            bridge_closing_gripper_protected=True,goal_source='declared-public-command-only')
    install._bridge_goal_gate_installed=True
    env_server.install_avoidance_worker=install

def install_agent():
    if os.environ.get('AVOIDANCE_ARM','1')!='1':return
    from robots.libero import toolkit as module
    NativeToolkit=module.LiberoToolkit
    if getattr(NativeToolkit,'_bridge_goal_guard_toolkit',False):return
    class BridgeToolkit(NativeToolkit):
        _bridge_goal_guard_toolkit=True
        _SPECS=deepcopy(NativeToolkit._SPECS)
        for name in ('pi0_pick','pi0_doubled'):
            spec=_SPECS[name]
            spec['description']+=' Bridge requires contact_goal_xyz: the intended EEF/TCP contact position from current public RGB-D perception. GMO takeover is suppressed within the final 5cm of this declared goal. Do not use a pre-position point or a short action-chunk endpoint as the contact goal.'
            spec['input_schema']['properties']['contact_goal_xyz']=dict(type='array',items=dict(type='number'),
                minItems=3,maxItems=3,description='World-frame EEF/TCP contact goal in metres, localized from current public RGB-D; no GT.')
            spec['input_schema']['required']=[*spec['input_schema'].get('required',[]),'contact_goal_xyz']

        def _step(self,name,**kwargs):
            parameters=dict(kwargs);goal=parameters.pop('contact_goal_xyz',None)
            if name in ('pi0_pick','pi0_doubled') and goal is None:
                from robots.libero.tools import view_driver_state
                return dict(view_driver_state(),bridge_status='CONTACT_GOAL_REQUIRED',
                    error='Bridge requires the perceived contact_goal_xyz before running a VLA contact skill. Localize the intended contact TCP from current images and back_project; then retry. No action was executed.')
            if name in ('pi0_pick','pi0_doubled'):goal=xyz(goal)
            path=Path(os.environ['AVOIDANCE_OUT'])/CONTEXT_NAME
            with command_context(path,name,parameters,contact_goal=goal,
                    eef=self._primitives._last_obs_eef_pos) as context:
                result=super()._step(name,**parameters)
                if isinstance(result,dict):
                    result=dict(result,bridge_contact_guard=dict(goal_xyz=context['goal_xyz'],
                        goal_source=context['goal_source'],threshold_m=GOAL_PROXIMITY_M,
                        closing_gripper=context['closing_gripper']))
                return result
    module.LiberoToolkit=BridgeToolkit
