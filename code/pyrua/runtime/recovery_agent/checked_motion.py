
import numpy as np
from .errors import AgentPhysicalStop


def checked_move(robot, xyz, rotation=None, seconds=.6, arm='arm', control=None):
    
    from robosuite.utils import transform_utils as T
    target=np.asarray(xyz,float)
    rot=None if rotation is None else np.asarray(rotation,float)
    if target.shape!=(3,) or not np.isfinite(target).all():raise ValueError('finite xyz required')
    if rot is not None and (rot.shape!=(3,3) or not np.isfinite(rot).all() or
            np.linalg.norm(rot.T@rot-np.eye(3))>.01 or abs(np.linalg.det(rot)-1)>.01):
        raise ValueError('proper rotation required')
    if not .15<=float(seconds)<=1.5:raise ValueError('bounded duration required')
    control=control or {}
    tolerance=float(control.get('position_tolerance_m',.012))
    angle_tolerance=float(control.get('rotation_tolerance_rad',.08))
    minimum=float(control.get('min_displacement_m',0.))
    speed=float(control.get('max_translation_step_m',.05))
    if not (.001<=tolerance<=.012 and .03<=angle_tolerance<=.15 and
            0<=minimum<=.04 and .002<=speed<=.05):
        raise ValueError('invalid measured motion control contract')
    limit=max(40,int(np.ceil(120*float(seconds))))
    start=int(robot.sim_steps); samples=[]; errors=[]; status='STEP_LIMIT'
    origin=np.asarray(robot.get_cartesian(arm),float).copy()
    empty_samples=0; payload_samples=[]
    for _ in range(limit):
        pos=np.asarray(robot.get_cartesian(arm),float)
        current=np.asarray(robot.get_tool_rotation(arm),float)
        delta=target-pos
        angular=np.zeros(3) if rot is None else T.quat2axisangle(T.mat2quat(rot@current.T))
        samples.append(dict(step=int(robot.sim_steps),xyz=pos.tolist(),rotation=current.tolist()))
        errors.append(float(np.linalg.norm(delta)+.04*np.linalg.norm(angular)))
        if control.get('payload_guard'):
            qpos=getattr(robot,'obs',{}).get('robot0_gripper_qpos')
            if qpos is not None:
                width=float(np.sum(np.abs(np.asarray(qpos))))
                payload_samples.append(dict(step=int(robot.sim_steps),width_m=width))
                empty_samples=empty_samples+1 if width<.0015 else 0
                if empty_samples>=2:
                    status='PAYLOAD_LOST';break
        if (np.linalg.norm(delta)<=tolerance and np.linalg.norm(angular)<=angle_tolerance
                and np.linalg.norm(pos-origin)>=minimum):
            status='ARRIVED';break
        if len(samples)>=13:
            motion=np.linalg.norm(pos-np.asarray(samples[-13]['xyz']))
            previous_rotation=np.asarray(samples[-13]['rotation'])
            rotation_motion=np.arccos(np.clip((np.trace(current@previous_rotation.T)-1)/2,-1.,1.))
            if motion<.0015 and rotation_motion<.025 and errors[-13]-errors[-1]<.001:
                status='STALLED';break
        before=int(robot.sim_steps)
        length=float(np.linalg.norm(delta))
        limited=delta*min(1.,speed/max(length,1e-12))
        try:
            robot._step_env(np.clip(limited/.05,-1.,1.),np.clip(angular/.30,-1.,1.))
        except AgentPhysicalStop as exc:
            status=str(exc);break
        if int(robot.sim_steps)==before:
            status='STREAM_NOT_ADVANCING';break
    actual=np.asarray(robot.get_cartesian(arm),float)
    robot.last_move_residual=float(np.linalg.norm(target-actual))
    return dict(residual=robot.last_move_residual,status=status,
                native_steps=int(robot.sim_steps)-start,actual_xyz=actual.tolist(),
                actual_rotation=np.asarray(robot.get_tool_rotation(arm)).tolist(),
                control=control,payload_samples=payload_samples,
                samples=samples[::max(1,len(samples)//12)][-14:])
