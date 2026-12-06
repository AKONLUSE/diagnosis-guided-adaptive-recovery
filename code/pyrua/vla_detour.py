
from pathlib import Path

import numpy as np

from collision_guardian.common import write_json
from collision_guardian.conservative_envelope import (
    FixedToolPlanningScene, fixed_tool_signature, fixed_tool_envelope, ENVELOPE_POLICY,
)
from collision_guardian.target_binding import frames_from_capture


class LocalEndpointError(RuntimeError):
    def __init__(self, reason):
        self.reason = reason
        super().__init__(reason)


def choose_endpoint(scene, pose, evidence, action, bounds, tool):
    
    pose, bounds = np.asarray(pose, float), np.asarray(bounds, float)
    eef = np.asarray(evidence['eef'], float)
    if (pose.shape != (4, 4) or bounds.shape != (2, 3) or eef.shape != (3,)
            or not all(np.isfinite(x).all() for x in (pose, bounds, eef))):
        raise LocalEndpointError('LOCAL_ENDPOINT_INVALID_GEOMETRY')
    action = np.asarray(action if action is not None else [], float)
    heading = action[:3].copy() if action.shape == (7,) else np.zeros(3)
    source = 'interrupted_vla_action_translation'
    if np.linalg.norm(heading[:2]) < 1e-3:
        heading = -np.asarray(evidence['escape_direction_world'], float).copy()
        source = 'opposite_existing_retreat_direction'
    if heading.shape != (3,) or not np.isfinite(heading).all():
        raise LocalEndpointError('LOCAL_ENDPOINT_NO_HORIZONTAL_HEADING')
    heading[2] = 0.
    if np.linalg.norm(heading) < 1e-6:
        raise LocalEndpointError('LOCAL_ENDPOINT_NO_HORIZONTAL_HEADING')
    heading /= np.linalg.norm(heading)
    candidates = []
    for box in scene.geometry.boxes:
        corners = np.asarray(box.corners(), float)
        if corners[:, 2].max() <= scene.table_z + .01:
            continue
        candidates.append((float(box.distances(eef[None])[0]), box, corners))
    if not candidates:
        raise LocalEndpointError('LOCAL_ENDPOINT_NO_RGBD_OBSTACLE_ABOVE_TABLE')
    distance, box, corners = min(candidates, key=lambda item: item[0])
    vertices = np.asarray(tool.vertices_eef, float) @ pose[:3, :3].T
    padding = float(np.max(np.abs(vertices @ heading))) + .03
    far = float(np.max(corners @ heading)) + padding
    goal = eef + heading * max(far - float(eef @ heading), .03)
    goal[2] = max(float(pose[2, 3]), float(eef[2]), float(scene.z_floor))
    if not np.isfinite(goal).all() or np.any(goal < bounds[0]) or np.any(goal > bounds[1]):
        raise LocalEndpointError('LOCAL_ENDPOINT_OUTSIDE_WORKSPACE')
    return goal, dict(
        source='nearest-current-rgbd-obb-and-commanded-motion',
        collision_eef=eef, start=pose[:3, 3], goal=goal,
        direction_source=source, heading=heading, padding_m=padding,
        nearest_surface_distance_m=distance, obstacle_id=str(box.id),
        obstacle=box.to_dict(), tool_envelope=tool.as_dict(),
        private_gt_used=False,
    )


def local_endpoint(prim, interruption, out, *, manager):
    
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    try:
        before = manager.state()
        raw = prim.env._client.call('env.avoidance_capture', timeout_s=120)
        after = manager.state()
        if (before.get('session') != after.get('session')
                or before['native_step'] != after['native_step']):
            raise LocalEndpointError('CAPTURE_CHANGED_PHYSICS_STATE')
        pose = np.asarray(raw['tool_pose'], float)
        bounds = tuple(np.asarray(raw['workspace'], float))
        scene = FixedToolPlanningScene(
            frames_from_capture(raw), bounds, fixed_tool_signature(),
            pose[:3, 3], pose[:3, 3], table_z=float(raw['table_z']),
            tool_pose=pose,
        )
        write_json(out/'geometry.json', scene.metadata('over'))
        for i, frame in enumerate(scene.frames):
            np.savez_compressed(out/f'rgbd_{i}.npz', rgb=frame.rgb, depth=frame.depth,
                                intrinsics=frame.intrinsics, t_base_cam=frame.t_base_cam,
                                robot_self_mask=frame.robot_self_mask)
        goal, metadata = choose_endpoint(
            scene, pose, interruption['evidence'], interruption.get('action'), bounds,
            fixed_tool_envelope(),
        )
        metadata.update(native_step=before['native_step'], holding_policy='ignored',
                        payload_geometry_used=False, envelope_policy=ENVELOPE_POLICY)
        write_json(out/'endpoint.json', metadata)
        return goal
    except Exception as exc:
        write_json(out/'error.json', dict(error_type=type(exc).__name__,
                   reason=getattr(exc, 'reason', str(exc)[:200])))
        raise


def recover_vla_chunk(runtime, interruption, *, skill_origin, recover_chunk):
    
    manager = runtime.manager()
    original = manager.recover
    sentinel = object()
    previous = manager.__dict__.get('recover', sentinel)
    sequence = getattr(runtime, '_vla_detour_sequence', 0) + 1
    runtime._vla_detour_sequence = sequence
    out = runtime.out/'vla_endpoints'/f'collision_{sequence:03d}'

    def detour(interrupted, xyz, kwargs, pose, **options):
        options['resume_vla_after_retreat'] = False
        options['endpoint_refresher'] = lambda: local_endpoint(
            runtime.prim, dict(evidence=interrupted.evidence, action=interruption.get('action')),
            out, manager=manager,
        )
        return original(interrupted, xyz, kwargs, pose, **options)

    runtime.event('BRIDGE_VLA_DETOUR_START', endpoint_dir=str(out),
                  native_step=manager.state()['native_step'])
    manager.recover = detour
    try:
        result = recover_chunk(runtime, interruption, skill_origin=skill_origin)
    finally:
        if previous is sentinel:
            del manager.recover
        else:
            manager.recover = previous
    result = dict(result, vla_detour_endpoint_dir=str(out))
    runtime.event('BRIDGE_VLA_DETOUR_FINISH', result=result,
                  native_step=manager.state()['native_step'])
    return result
