
from contextvars import ContextVar
from functools import wraps
import numpy as np

from avoidance.adapter import Adapter
from avoidance.vendor import collision_instance_planning as instances
from collision_guardian.conservative_envelope import FixedToolPlanningScene
import vla_detour

POLICY = 'temporary-guardian-current-eef-nearest-obb-3cm-v1'
THRESHOLD_M = .03
ACTIVE = ContextVar('temporary_held_obb_filter_owner', default=None)
ORIGINALS = {}


def filter_geometry(geometry, tool_pose, holding, table_z):
    
    pose = np.asarray(tool_pose, float)
    if pose.shape != (4, 4) or not np.isfinite(pose).all():
        raise ValueError('CURRENT_CAPTURE_TOOL_POSE_REQUIRED')
    eef = pose[:3, 3]
    status = holding.get('status', 'UNKNOWN')
    command = float(holding.get('gripper_command', -1.))
    decision = dict(policy=POLICY, threshold_m=THRESHOLD_M,
        current_eef=eef.tolist(), holding_status=status,
        holding_confirmed=bool(holding.get('confirmed')),
        holding_source=holding.get('source'), holding_reason=holding.get('reason'),
        gripper_command=command, applied=False, removed_obb=None,
        obstacle_count_before=len(geometry.boxes), private_gt_used=False)
    if holding.get('source') != 'legacy_guardian':
        reason = 'LEGACY_GUARDIAN_EVIDENCE_REQUIRED'
    elif status == 'EMPTY' or holding.get('reason') == 'RELEASED':
        reason = 'EMPTY_OR_RELEASED'
    elif not np.isfinite(command) or command <= 0:
        reason = 'OPEN_GRIPPER_COMMAND'
    elif status == 'HOLDING' and holding.get('confirmed'):
        reason = 'GUARDIAN_HOLDING'
    elif status == 'UNKNOWN':
        reason = 'UNKNOWN_CLOSED_3CM_FALLBACK'
    else:
        reason = 'HOLDING_NOT_CONFIRMED'
    eligible = reason in ('GUARDIAN_HOLDING', 'UNKNOWN_CLOSED_3CM_FALLBACK')
    candidates = []
    for i, box in enumerate(geometry.boxes):
        if np.asarray(box.corners())[:, 2].max() <= table_z+.01:
            continue
        distance = float(box.distances(eef[None])[0])
        if not np.isfinite(distance):
            raise ValueError('NONFINITE_OBB_SURFACE_DISTANCE')
        candidates.append((distance, i, box))
    if candidates:
        distance, index, box = min(candidates, key=lambda item: item[0])
        decision.update(nearest_obb_id=str(box.id), nearest_distance_m=distance)
        if eligible and distance <= THRESHOLD_M+1e-12:
            decision.update(applied=True, removed_obb=box.to_dict())
            geometry.boxes = [b for i, b in enumerate(geometry.boxes) if i != index]
        elif eligible:
            reason = 'NEAREST_OBB_OUTSIDE_3CM'
    elif eligible:
        reason = 'NO_OBB_ABOVE_TABLE'
    decision.update(reason=reason, obstacle_count_after=len(geometry.boxes))
    geometry._temporary_held_obb_filter = decision
    return decision


def install():
    if ORIGINALS:
        return
    ORIGINALS.update(recover=Adapter.recover, build=instances.build_scene,
                     metadata=FixedToolPlanningScene.metadata,
                     request=FixedToolPlanningScene.planning_request,
                     endpoint=vla_detour.choose_endpoint)

    @wraps(ORIGINALS['recover'])
    def recover(manager, *args, **kwargs):
        token = ACTIVE.set(manager)
        try:
            return ORIGINALS['recover'](manager, *args, **kwargs)
        finally:
            ACTIVE.reset(token)

    @wraps(ORIGINALS['build'])
    def build(frames, bounds, tool_pose, state=None, config=instances.DEFAULT_CONFIG,
              table_z=0., crop_padding=.15):
        manager = ACTIVE.get()
        before = manager.state() if manager is not None else None
        geometry = ORIGINALS['build'](frames, bounds, tool_pose, state, config,
                                      table_z, crop_padding)
        if manager is not None:
            holding = manager.holding_evidence(before).as_dict()
            decision = filter_geometry(geometry, tool_pose, holding, table_z)
            after = manager.state()
            if (before.get('session') != after.get('session') or
                    before['native_step'] != after['native_step']):
                raise RuntimeError('HELD_OBB_FILTER_CHANGED_PHYSICS_STATE')
            decision.update(native_step=before['native_step'],
                native_step_after=after['native_step'],
                scope='shared-endpoint-agent-obstacles-and-route-diagnostics')
            manager.log('TEMP_HELD_OBB_FILTER', **decision)
        
        return geometry

    @wraps(ORIGINALS['metadata'])
    def metadata(scene, mode):
        result = ORIGINALS['metadata'](scene, mode)
        decision = getattr(scene.geometry, '_temporary_held_obb_filter', None)
        if decision is not None:
            
            result['temporary_held_obb_filter'] = decision
        return result

    @wraps(ORIGINALS['request'])
    def request(scene, mode, feedback):
        result = ORIGINALS['request'](scene, mode, feedback)
        decision = getattr(scene.geometry, '_temporary_held_obb_filter', None)
        if decision is not None:
            result['hard_constraints']['obstacle_filter_policy'] = POLICY
        return result

    @wraps(ORIGINALS['endpoint'])
    def endpoint(scene, *args, **kwargs):
        goal, audit = ORIGINALS['endpoint'](scene, *args, **kwargs)
        decision = getattr(scene.geometry, '_temporary_held_obb_filter', None)
        if decision is not None:
            audit['temporary_held_obb_filter'] = decision
        return goal, audit

    Adapter.recover = recover
    instances.build_scene = build
    FixedToolPlanningScene.metadata = metadata
    FixedToolPlanningScene.planning_request = request
    vla_detour.choose_endpoint = endpoint


def uninstall():
    if not ORIGINALS:
        return
    Adapter.recover = ORIGINALS['recover']
    instances.build_scene = ORIGINALS['build']
    FixedToolPlanningScene.metadata = ORIGINALS['metadata']
    FixedToolPlanningScene.planning_request = ORIGINALS['request']
    vla_detour.choose_endpoint = ORIGINALS['endpoint']
    ORIGINALS.clear()
