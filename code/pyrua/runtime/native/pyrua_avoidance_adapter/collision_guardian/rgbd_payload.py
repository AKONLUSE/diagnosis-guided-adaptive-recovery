




from pathlib import Path
import json
import math
import numpy as np
from scipy.spatial import cKDTree

from avoidance.vendor.collision_scene_3d import SceneState, build_scene, fuse_frames
from .obb_endpoint import ToolEnvelope


def scene_state_for(prim):
    state = getattr(prim, '_pyrua_rgbd_scene_state', None)
    if state is None:
        state = SceneState()
        prim._pyrua_rgbd_scene_state = state
    return state


def select_and_bind(state, geometry, pose):
    pose = np.asarray(pose, float)
    candidates = []
    for box in geometry.raw_boxes or geometry.boxes:
        points = geometry.cloud[box.point_indices]
        if len(points) < 15: continue
        delta = points-pose[:3, 3]
        closing = (np.linalg.norm(delta[:, :2], axis=1) < .09) & (delta[:, 2] > -.10) & (delta[:, 2] < .045)
        if closing.any():
            score = float(np.linalg.norm(box.center[:2]-pose[:2, 3]) + box.distances(pose[:3, 3]))
            candidates.append((score, points))
    if not candidates:
        state.payload.clear()
        return dict(status='UNCONFIRMED', reason='NO_RGBD_CARGO')
    points = min(candidates, key=lambda item: item[0])[1]
    delta = geometry.cloud-pose[:3, 3]
    nearby = (np.linalg.norm(delta[:, :2], axis=1) < .12) & (delta[:, 2] > -.12) & (delta[:, 2] < .06)
    state.payload.bind(points, pose, candidates=geometry.cloud[nearby])
    return dict(status='BOUND', template_points=len(state.payload.local_points),
                radius_m=state.payload.radius(), source='multi-view-rgbd-attached-template')


class NativePayloadObserver:
    def __init__(self, robot, out):
        self.robot, self.out = robot, Path(out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.state = SceneState()
        self.was_closed = False
        self.binding_id = self.capture_step = None
        self.sequence = 0
        self.attempts = 0
        self.confirmed_retry = False
        self.held_steps = 0

    def event(self, event, **fields):
        with (self.out/'events.jsonl').open('a') as stream:
            stream.write(json.dumps(dict(event=event, native_step=int(self.robot.sim_steps), **fields))+'\n')

    def bind(self, reason):
        from .target_binding import frames_from_capture
        
        raw = self.robot.sensor_capture()
        pose = np.asarray(raw['tool_pose'], float)
        bounds = tuple(np.asarray(x, float) for x in raw['workspace'])
        frames = frames_from_capture(raw)
        self.attempts += 1
        folder = self.out/f'capture_{self.attempts:03d}'
        folder.mkdir(exist_ok=False)
        from PIL import Image
        for index, frame in enumerate(frames):
            prefix = folder/f'{index:02d}_{frame.camera}'
            Image.fromarray(np.asarray(frame.rgb,np.uint8)).save(prefix.with_suffix('.png'))
            np.savez_compressed(prefix.with_suffix('.npz'), depth=frame.depth,
                robot_self_mask=frame.robot_self_mask, intrinsics=frame.intrinsics,
                t_base_cam=frame.t_base_cam)
        np.save(folder/'tool_pose.npy',pose)
        self.state.payload.clear()
        geometry = build_scene(frames, bounds, pose, self.state,
                               table_z=float(raw['table_z']))
        result = select_and_bind(self.state, geometry, pose)
        if result['status'] == 'BOUND':
            self.sequence += 1
            self.binding_id = f'rgbd-cargo-{self.sequence}'
            self.capture_step = int(self.robot.sim_steps)
            np.savez_compressed(self.out/f'template_{self.sequence:03d}.npz',
                                local_points=self.state.payload.local_points, tool_pose=pose)
        else:
            self.binding_id = self.capture_step = None
        self.event('RGBD_PAYLOAD_'+result['status'], reason=reason, observation=result,
                   binding_id=self.binding_id, capture_artifacts=str(folder))

    def before_action(self, action, context):
        closed = float(action[-1]) > 0
        if not closed:
            if self.was_closed or self.state.payload.local_box is not None:
                self.state.payload.clear(); self.binding_id = self.capture_step = None
                self.event('RGBD_PAYLOAD_CLEARED', reason='GRIPPER_OPEN')
            self.confirmed_retry = False
            self.held_steps = 0
        elif not self.was_closed:
            self.confirmed_retry = False
            try: self.bind('BEFORE_CLOSE')
            except Exception as exc:
                self.state.payload.clear(); self.binding_id = self.capture_step = None
                self.event('RGBD_PAYLOAD_UNCONFIRMED', reason='CAPTURE_OR_GEOMETRY_ERROR', error_type=type(exc).__name__)
        elif self.state.payload.local_box is None and not self.confirmed_retry:
            
            
            
            gap = gripper_gap(self.robot)
            self.held_steps = self.held_steps+1 if gap is not None and .0025 < gap < .070 else 0
            if self.held_steps >= 3:
                self.confirmed_retry = True
                try: self.bind('FIRST_CLOSED_GRIPPER_RETRY')
                except Exception as exc:
                    self.event('RGBD_PAYLOAD_UNCONFIRMED', reason='HELD_CAPTURE_ERROR', error_type=type(exc).__name__)
        self.was_closed = closed

    def export(self):
        command = float(getattr(self.robot, '_grip_cmd', 1. if self.was_closed else -1.))
        available = bool(command > 0 and self.was_closed and self.state.payload.local_box is not None)
        result = dict(source='multi-view-rgbd-attached-template', available=available,
                      held_confirmed=available, binding_id=self.binding_id,
                      capture_step=self.capture_step, gripper_command=command,
                      holding_source='rgbd-template-and-gripper-command')
        if available:
            result['local_points'] = self.state.payload.local_points.tolist()
        return result


def gripper_gap(robot):
    obs = getattr(robot, 'obs', {})
    joints = obs.get('robot0_gripper_qpos') if isinstance(obs, dict) else None
    if joints is None:
        return None
    gap = float(np.abs(np.asarray(joints, float)).sum())
    return gap if np.isfinite(gap) else None


def sensor_hold(robot):
    
    observer = getattr(robot, '_rgbd_payload_observer', None)
    observed = observer.export() if observer is not None else {}
    return dict(source='rgbd-template-and-gripper-command',
                confirmed=bool(observed.get('available')),
                bodies=[], possible_bodies=[],
                gripper_command=float(getattr(robot, '_grip_cmd', -1.)),
                finger_gap_m=gripper_gap(robot),
                binding_id=observed.get('binding_id'))


def holding_evidence(packet):
    
    from .holding import HoldingEvidence, HOLDING, EMPTY, UNKNOWN
    hold = packet.get('hold') or {}
    supported = hold.get('source') == 'legacy_guardian'
    command = float(hold.get('gripper_command', -1.)) if supported else -1.
    status = hold.get('status', UNKNOWN) if supported else UNKNOWN
    if status not in (HOLDING, EMPTY, UNKNOWN):
        status = UNKNOWN
    confirmed = bool(supported and status == HOLDING and hold.get('confirmed'))
    if status == HOLDING and not confirmed:
        status = UNKNOWN
    return HoldingEvidence(
        status=status,
        confirmed=confirmed, held_bodies=(), possible_bodies=(),
        gripper_command=command, finger_gap_m=hold.get('finger_gap_m') if supported else None,
        source='legacy_guardian' if supported else 'unavailable',
        session=str(packet.get('session', '')), native_step=int(packet.get('native_step', -1)),
        lost_after_verified=bool(supported and hold.get('lost_after_verified')),
        expected_target_held=None,
        reason=hold.get('reason', 'HOLD_UNOBSERVABLE') if supported else 'LEGACY_HOLD_EVIDENCE_REQUIRED',
    )


def install(robot, out):
    observer = NativePayloadObserver(robot, Path(out)/'payload_observation')
    previous = getattr(robot, 'before_action', None)

    def before(action, context):
        if previous is not None: previous(action, context)
        observer.before_action(action, context)

    robot._rgbd_payload_observer = observer
    robot.before_action = before
    observer.previous_hook, observer.hook = previous, before
    return observer


def close(robot):
    observer = getattr(robot, '_rgbd_payload_observer', None)
    if observer is not None:
        if robot.before_action is observer.hook: robot.before_action = observer.previous_hook
        robot._rgbd_payload_observer = None


def apply_capture(state, raw, session, *, holding):
    old_session = getattr(state, '_rgbd_payload_session', None)
    if old_session is not None and old_session != session:
        state.__dict__.update(SceneState().__dict__)
        state._rgbd_payload_id = None
    state._rgbd_payload_session = session
    observed = raw.get('payload_observation') or {}
    usable = bool(holding and observed.get('available'))
    if not usable:
        state.payload.clear(); state._rgbd_payload_id = None
        state._rgbd_payload_binding = dict(available=False, reason='NO_RGBD_TEMPLATE_WITH_CLOSED_GRIPPER')
        return
    if state.payload.local_box is None or getattr(state, '_rgbd_payload_id', None) != observed['binding_id']:
        local = np.asarray(observed['local_points'], float)
        if local.ndim != 2 or local.shape[1] != 3 or len(local) < 15 or not np.isfinite(local).all():
            raise ValueError('INVALID_RGBD_PAYLOAD_TEMPLATE')
        pose = np.asarray(raw['tool_pose'], float)
        state.payload.bind(local@pose[:3, :3].T+pose[:3, 3], pose)
        state._rgbd_payload_id = observed['binding_id']
    state._rgbd_payload_binding = {k:v for k,v in observed.items() if k != 'local_points'}


def measured_signature(state, *, holding):
    if not holding or state is None or state.payload.local_box is None:
        
        
        return dict(holding=bool(holding), cargo_geometry_available=False,
                    envelope=dict(radius=.05, xy_padding=.082, down=.02, up=.07),
                    source='robot-tool-calibration; cargo geometry unavailable')
    radius = max(math.hypot(.05, .07), state.payload.radius())
    return dict(holding=True, cargo_geometry_available=True,
                envelope=dict(radius=radius, xy_padding=radius+.032,
                down=radius, up=radius), source='multi-view-rgbd-attached-template')


def measured_tool_envelope(state, *, holding):
    signature = measured_signature(state, holding=holding)
    if not holding or state is None or state.payload.local_box is None:
        return ToolEnvelope.from_planning_signature(signature)
    calibrated = ToolEnvelope.from_planning_signature(dict(envelope=dict(
        radius=.05, xy_padding=.082, down=.02, up=.07)))
    vertices = np.r_[np.asarray(calibrated.vertices_eef), state.payload.local_box.corners()]
    return ToolEnvelope(tuple(map(tuple, vertices.tolist())), signature['envelope']['radius'],
                        source='calibrated tool and multi-view-rgbd-attached-template')


def semantic_payload(scene, frames, bounds, pose):
    
    geometry = scene.geometry
    boxes = list(geometry.raw_boxes)
    views, pixels = geometry.views, geometry.pixels
    points = scene.state.payload.world_points(pose)
    if not len(points): return boxes, views, pixels
    cloud, source_views, source_pixels = fuse_frames(frames, bounds)
    if not len(cloud): return boxes, views, pixels
    distance, _ = cKDTree(points).query(cloud)
    match = distance <= scene.state.payload.config.match_m
    if int(match.sum()) < 15: return boxes, views, pixels
    box = scene.state.payload.box(pose)
    box.id = 'PAYLOAD'; box.members = ('PAYLOAD',)
    box.point_indices = np.arange(len(views), len(views)+int(match.sum()))
    boxes.append(box)
    return boxes, np.r_[views, source_views[match]], np.r_[pixels, source_pixels[match]]
