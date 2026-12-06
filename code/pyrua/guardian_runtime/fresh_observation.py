
from contextvars import ContextVar
from functools import wraps
from pathlib import Path
from threading import RLock
from types import MethodType
import hashlib
import json
import uuid
import numpy as np

POLICY = 'temporary-legacy-guardian-current-rgbd-v1'
CAPTURE_SIZE = 1024
PRIVATE_OUTPUT = ContextVar('guardian_private_observation_output', default=None)
CURRENT_READER = ContextVar('guardian_private_observation_owner', default=None)
LOCK = RLock()
ORIGINALS = {}


def unwrap(primitive):
    from collision_guardian.legacy_support import SupportFramePrimitives
    while isinstance(primitive, SupportFramePrimitives):
        primitive = primitive.native
    return primitive


class FreshReader:
    def __init__(self, legacy, tools, segment, output):
        self.legacy, self.tools = legacy, tools
        self.native_segment, self.output = segment, output
        self.sequence = 0
        self.reader_id = uuid.uuid4().hex[:12]
        self.last_checkpoint = None
        self.last_folder = None

    @staticmethod
    def checkpoint(primitive):
        packet = primitive.env._client.call('env.avoidance_state', timeout_s=30)
        eef = np.asarray(primitive._last_obs_eef_pos, float)
        if eef.shape != (3,) or not np.isfinite(eef).all():
            raise RuntimeError('CURRENT_PROPRIOCEPTION_UNAVAILABLE')
        return dict(session=str(packet['session']), native_step=int(packet['native_step']),
                    eef=eef.tolist())

    @staticmethod
    def unchanged(before, after):
        if before != after:
            raise RuntimeError('GUARDIAN_OBSERVATION_STATE_CHANGED')

    def segment(self, primitive, prompt='', camera='agentview', step=None,
                point=None, min_score=.2):
        self.sequence += 1
        folder = Path(self.output())/'guardian_fresh'/f'capture_{self.reader_id}_{self.sequence:05d}'
        folder.mkdir(parents=True, exist_ok=False)
        self.last_folder, self.last_checkpoint = folder, None
        audit = dict(policy=POLICY, capture_index=self.sequence, camera=camera,
                     prompt=prompt, private_gt_used=False, physics_advanced=False)
        try:
            before = self.checkpoint(primitive)
            audit.update(before=before)
            if camera not in ('agentview', 'wrist'):
                raise ValueError('UNKNOWN_GUARDIAN_CAMERA')
            actual = 'agentview' if camera == 'agentview' else 'robot0_eye_in_hand'
            rgb, depth = primitive.env.render_camera(camera_name=actual,
                height=CAPTURE_SIZE, width=CAPTURE_SIZE, depth=True)
            meta = primitive.env.get_camera_meta(actual, CAPTURE_SIZE, CAPTURE_SIZE)
            if not meta:
                raise RuntimeError('CURRENT_CAMERA_CALIBRATION_UNAVAILABLE')
            rgb = np.asarray(rgb, np.uint8)
            metric = self.tools._metric_depth(depth, meta)
            if rgb.shape != (CAPTURE_SIZE, CAPTURE_SIZE, 3) or metric.shape != rgb.shape[:2]:
                raise ValueError('CURRENT_RGB_DEPTH_SHAPE_MISMATCH')
            world = self.tools._world_from_depth(metric[::-1], meta).astype(np.float16)
            image = self.tools.artifact_path(folder, 'image', step=0, camera=camera, resolution='high')
            world_path = self.tools.artifact_path(folder, 'world', step=0, camera=camera, resolution='high')
            image.parent.mkdir(parents=True); world_path.parent.mkdir(parents=True)
            self.tools.imageio.imwrite(image, rgb[::-1])
            np.save(world_path, world)
            self.unchanged(before, self.checkpoint(primitive))
            token = PRIVATE_OUTPUT.set(folder)
            try:
                
                
                result = self.native_segment(primitive, prompt=prompt, camera=camera,
                    step=0, point=point, min_score=min_score)
            finally:
                PRIVATE_OUTPUT.reset(token)
            after = self.checkpoint(primitive)
            self.unchanged(before, after)
            self.last_checkpoint = after
            audit.update(after=after, resolution=[CAPTURE_SIZE, CAPTURE_SIZE],
                image_path=str(image), world_path=str(world_path),
                image_sha256=hashlib.sha256(image.read_bytes()).hexdigest(),
                world_sha256=hashlib.sha256(world_path.read_bytes()).hexdigest(),
                camera_calibration=meta, result=result)
            self.legacy._log('GUARDIAN_FRESH_PERCEPTION', native_step=after['native_step'],
                capture_index=self.sequence, camera=camera, capture_dir=str(folder),
                found=bool(result.get('found')), physics_advanced=False)
            
            
            return dict(result, guardian_fresh=dict(policy=POLICY,
                native_step=after['native_step'], session=after['session']))
        except Exception as exc:
            audit.update(error_type=type(exc).__name__, reason=str(exc)[:250])
            self.legacy._log('GUARDIAN_FRESH_PERCEPTION_UNAVAILABLE',
                capture_index=self.sequence, capture_dir=str(folder),
                error_type=type(exc).__name__, reason=str(exc)[:250])
            return dict(found=False, world_xyz=None,
                        error='GUARDIAN_CURRENT_OBSERVATION_UNAVAILABLE')
        finally:
            (folder/'observation.json').write_text(json.dumps(audit, indent=2,
                default=lambda x:x.tolist() if hasattr(x, 'tolist') else str(x))+'\n')

    def wrap(self, original):
        @wraps(original)
        def observe(*args, **kwargs):
            with LOCK:
                primitive = unwrap(self.legacy.prim)
                saved_bound = primitive.segment
                had_override = 'segment' in primitive.__dict__
                saved_override = primitive.__dict__.get('segment')
                self.last_checkpoint = None

                def segment(base, *a, **kw):
                    if CURRENT_READER.get() is not self:
                        return saved_bound(*a, **kw)
                    return self.segment(base, *a, **kw)

                primitive.segment = MethodType(segment, primitive)
                token = CURRENT_READER.set(self)
                try:
                    result = original(*args, **kwargs)
                    if self.last_checkpoint is not None:
                        self.unchanged(self.last_checkpoint, self.checkpoint(primitive))
                    return result
                except RuntimeError as exc:
                    if str(exc) != 'GUARDIAN_OBSERVATION_STATE_CHANGED':
                        raise
                    self.legacy._log('GUARDIAN_FRESH_RESULT_INVALIDATED',
                                     reason=str(exc), capture_dir=str(self.last_folder))
                    return None
                finally:
                    CURRENT_READER.reset(token)
                    if had_override:
                        primitive.segment = saved_override
                    else:
                        del primitive.segment
        return observe


def attach(legacy):
    if getattr(legacy, '_fresh_rgbd_reader', None) is not None:
        return legacy
    reader = FreshReader(legacy, ORIGINALS['tools'], ORIGINALS['segment'], ORIGINALS['output'])
    legacy._fresh_rgbd_reader = reader
    legacy._seg_target = reader.wrap(legacy._seg_target)
    legacy._relocalize_receiver = reader.wrap(legacy._relocalize_receiver)
    return legacy


def install():
    if ORIGINALS:
        return
    import guardian_avoidance_rpent as entry
    from robots.libero import tools
    guardian = entry.legacy_module().Guardian
    ORIGINALS.update(tools=tools, guardian=guardian, init=guardian.__init__,
                     output=tools.get_output_dir, segment=tools.LiberoPrimitives.segment)

    def output():
        private = PRIVATE_OUTPUT.get()
        return private if private is not None else ORIGINALS['output']()

    @wraps(ORIGINALS['init'])
    def init(legacy, *args, **kwargs):
        ORIGINALS['init'](legacy, *args, **kwargs)
        attach(legacy)

    tools.get_output_dir = output
    guardian.__init__ = init


def uninstall():
    if not ORIGINALS:
        return
    ORIGINALS['tools'].get_output_dir = ORIGINALS['output']
    ORIGINALS['guardian'].__init__ = ORIGINALS['init']
    ORIGINALS.clear()
