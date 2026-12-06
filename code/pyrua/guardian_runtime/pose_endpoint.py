
from functools import wraps
import numpy as np

from collision_guardian.bridge_contract import BridgeCollisionRuntime
from collision_guardian.tape import ProgramTape
from vla_detour import local_endpoint

ORIGINAL = BridgeCollisionRuntime.motion
POLICY = 'temporary-pose-endpoint-same-as-vla-v1'


def motion_action(goal, evidence, gripper):
    
    eef = np.asarray(evidence['eef'], float)
    goal = np.asarray(goal, float)
    if eef.shape != (3,) or goal.shape != (3,) or not np.isfinite([eef, goal]).all():
        raise ValueError('INVALID_POSE_COLLISION_EVIDENCE')
    return np.r_[goal-eef, [0., 0., 0., float(gripper)]].tolist()


@wraps(ORIGINAL)
def motion(runtime, manager, interrupted, original_goal, kwargs, pose):
    goal = np.asarray(original_goal, float).reshape(3).copy()
    action = motion_action(goal, interrupted.evidence, kwargs.get('gripper',
        getattr(runtime.prim, '_bridge_last_gripper_command', -1.)))
    sequence = getattr(runtime, '_pose_endpoint_sequence', 0)+1
    runtime._pose_endpoint_sequence = sequence
    out = runtime.out/'pose_endpoints'/f'collision_{sequence:03d}'
    capture = dict(evidence=dict(interrupted.evidence), action=action)
    refreshed = []

    def refresh():
        
        target = local_endpoint(runtime.prim, capture, out, manager=manager)
        refreshed.append(np.asarray(target, float).tolist())
        runtime.event('TEMP_POSE_ENDPOINT_REFRESHED', policy=POLICY,
            original_goal=goal.tolist(), recovery_goal=refreshed[-1],
            commanded_direction_source='original_goal_minus_collision_eef',
            endpoint_dir=str(out), private_gt_used=False)
        return target

    runtime.event('TEMP_POSE_ENDPOINT_START', policy=POLICY,
        original_goal=goal.tolist(), pose_mode=bool(pose),
        native_step=manager.state()['native_step'])
    runtime.event('BRIDGE_ORIGINAL_GOAL', original_goal=goal.tolist(),
        semantic_target_resolution=False, endpoint_refresh=True,
        temporary_endpoint_policy=POLICY)
    with ProgramTape.recovery():
        result = manager.recover(interrupted, goal, kwargs, pose,
            endpoint_refresher=refresh, resume_vla_after_retreat=False)
    result = dict(result, endpoint_policy=POLICY,
        original_goal=goal.tolist(), recovery_goal=refreshed[-1] if refreshed else None,
        original_goal_reached=bool(np.linalg.norm(goal-runtime.prim._last_obs_eef_pos)
            < float(kwargs.get('tol', manager.cfg.tolerance))))
    runtime.event('TEMP_POSE_ENDPOINT_FINISH', result=result,
        native_step=manager.state()['native_step'])
    return result


def install():
    if getattr(BridgeCollisionRuntime.motion, '_temporary_pose_endpoint', False):
        return
    motion._temporary_pose_endpoint = True
    BridgeCollisionRuntime.motion = motion


def uninstall():
    if BridgeCollisionRuntime.motion is motion:
        BridgeCollisionRuntime.motion = ORIGINAL
