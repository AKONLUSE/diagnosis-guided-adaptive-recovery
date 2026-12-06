




from __future__ import annotations
import copy
import json
import os
from pathlib import Path
from types import SimpleNamespace
import xml.etree.ElementTree as ET
import numpy as np
from .common import HORIZON, read_json


def namespace(value):
    return SimpleNamespace(**{k: namespace(v) if isinstance(v, dict) else v for k, v in value.items()})


class NativeConfig:
    @classmethod
    def load(cls, path):
        path = Path(path)
        if not path.is_file() and os.environ.get('COLLISION_CASE_CONFIG'):
            path = Path(os.environ['COLLISION_CASE_CONFIG'])
        value = read_json(path)
        cfg = namespace(value)
        cfg._source = str(path.resolve())
        return cfg


def robot_element_ids(model, kind):
    count = getattr(model, 'n' + kind)
    getter = getattr(model, kind + '_id2name')
    result = set()
    for i in range(count):
        name = getter(i) or ''
        body_id = int(model.geom_bodyid[i]) if kind == 'geom' else int(model.site_bodyid[i])
        body = model.body_id2name(body_id) or ''
        if name.startswith(('robot0_', 'gripper0_')) or body.startswith(('robot0_', 'gripper0_')):
            result.add(i)
    return sorted(result)


def install_model_hook(*, board=True):
    
    from libero.libero.envs.bddl_base_domain import BDDLBaseDomain
    from .vendor.bridge.collision_geometry import overhead_xml
    from .vendor.bridge.collision_sensor_rig import rig_xml, VIEW_PROFILES
    from .vendor.encore.tools.floating_board_scenarios import fixture_xml
    original = BDDLBaseDomain._load_model
    if getattr(original, '_pyrua_collision_hook', False):
        return

    def load(self):
        original(self)
        xml = self.model.get_xml()
        if board:
            xml = fixture_xml(xml)
        xml = rig_xml(overhead_xml(xml), views=VIEW_PROFILES['four'])
        fresh = ET.fromstring(xml)
        
        self.model.root.clear()
        self.model.root.attrib.update(fresh.attrib)
        self.model.root.extend(list(fresh))
        for name in ('worldbody', 'asset', 'actuator', 'sensor', 'tendon', 'equality', 'contact'):
            element = self.model.root.find(name)
            if element is not None:
                setattr(self.model, name, element)
    load._pyrua_collision_hook = True
    BDDLBaseDomain._load_model = load


def prepare_native(inner):
    
    sim = inner.sim
    if not hasattr(sim, 'step2'):
        sim.step2 = lambda *args, **kwargs: None
    for native in inner.robots:
        if not hasattr(native, 'part_controllers'):
            native.part_controllers = {'arm': native.controller}
        if not hasattr(native, '_ref_arm_joint_actuator_indexes'):
            from avoidance.vendor.guardian_gmo_signals import actuators_for_joints
            ids = [int(sim.model.joint_name2id(name)) for name in native.robot_joints]
            native._ref_arm_joint_actuator_indexes = actuators_for_joints(sim.model, ids)


class DirectEnvClient:
    
    return_all_frames = False

    def __init__(self, robot):
        self.robot = robot
        self._client = SimpleNamespace(call=self._call)
        self._handled_gmo_event = 0
        self._last_motion = None

    @property
    def episode_terminated(self):
        return self.robot.task_success

    @property
    def episode_truncated(self):
        return self.robot.sim_steps >= self.robot.cfg.libero.horizon and not self.robot.task_success

    def observation(self):
        from scipy.spatial.transform import Rotation
        raw = self.robot.obs
        
        return dict(main_images=np.ascontiguousarray(raw['agentview_image'][::-1, ::-1]),
            wrist_images=np.ascontiguousarray(raw['robot0_eye_in_hand_image'][::-1, ::-1]),
            states=np.r_[raw['robot0_eef_pos'], Rotation.from_quat(raw['robot0_eef_quat']).as_rotvec(),
                         raw['robot0_gripper_qpos']].astype(np.float32),
            task_descriptions=self.robot.task_language)

    def reset(self):
        if self.robot.sim_steps:
            raise RuntimeError('SINGLE_EPISODE_WORKER_REQUIRES_FRESH_PROCESS')
        self._handled_gmo_event = 0
        self._last_motion = None
        return self.observation(), {}

    def step(self, action):
        if self.robot.terminated:
            raise RuntimeError('ENVIRONMENT_TERMINATED')
        eef_before = self.get_cartesian('arm').copy()
        self.robot.step_raw(action)
        eef_after = self.get_cartesian('arm').copy()
        self._last_motion = dict(
            action=np.asarray(action, float).tolist(),
            start=eef_before.tolist(),
            goal=eef_after.tolist(),
            native_step=int(self.robot.sim_steps),
        )
        return self.observation(), 0., self.episode_terminated, self.episode_truncated, {}

    def chunk_step(self, actions, *, return_all_frames=None):
        actions = np.asarray(actions)
        if actions.ndim != 2 or actions.shape[1] != 7:
            raise ValueError('INVALID_CHUNK_ACTIONS')
        rows = []
        interruption = None
        monitor = (
            getattr(self.robot, '_avoidance_monitor', None)
            if os.environ.get('AVOIDANCE_TASK_ENDPOINT', '1') == '1'
            else None
        )
        initial_event = self._alert_event(monitor)
        if initial_event > self._handled_gmo_event:
            interruption = self._interruption(
                monitor,
                requested_count=len(actions),
                executed_count=0,
                action=None,
                eef_before=self.get_cartesian('arm'),
                eef_after=self.get_cartesian('arm'),
                include_current_observation=True,
            )
            self._handled_gmo_event = initial_event
        for action in actions:
            if interruption is not None:
                break
            if self.robot.terminated:
                break
            eef_before = self.get_cartesian('arm').copy()
            
            row = self.step(action)
            rows.append(row)
            eef_after = self.get_cartesian('arm').copy()
            self._last_motion = dict(
                action=np.asarray(action, float).tolist(),
                start=eef_before.tolist(),
                goal=eef_after.tolist(),
                native_step=int(self.robot.sim_steps),
            )
            event_id = self._alert_event(monitor)
            if event_id > max(initial_event, self._handled_gmo_event):
                interruption = self._interruption(
                    monitor,
                    requested_count=len(actions),
                    executed_count=len(rows),
                    action=action,
                    eef_before=eef_before,
                    eef_after=eef_after,
                    include_current_observation=False,
                )
                self._handled_gmo_event = event_id
        if interruption is not None:
            frames = bool(
                return_all_frames
                if return_all_frames is not None
                else self.return_all_frames
            )
            return (
                [row[0] for row in rows] if frames else (
                    rows[-1][0] if rows else None
                ),
                np.asarray([row[1] for row in rows]),
                np.asarray([row[2] for row in rows]),
                np.asarray([row[3] for row in rows]),
                dict(bridge_interruption=interruption),
            )
        if not rows:
            raise RuntimeError('ENVIRONMENT_TERMINATED')
        frames = bool(return_all_frames if return_all_frames is not None else self.return_all_frames)
        return ([row[0] for row in rows] if frames else rows[-1][0],
                np.asarray([r[1] for r in rows]), np.asarray([r[2] for r in rows]),
                np.asarray([r[3] for r in rows]), {})

    def get_cartesian(self, arm='arm'):
        return self.robot.get_cartesian(arm)

    @staticmethod
    def _alert_event(monitor):
        if monitor is None:
            return 0
        try:
            alert = monitor.packet().get('alert')
        except Exception:
            return 0
        return int((alert or {}).get('event_id', 0) or 0)

    def _interruption(
        self,
        monitor,
        *,
        requested_count,
        executed_count,
        action,
        eef_before,
        eef_after,
        include_current_observation,
    ):
        packet = monitor.packet()
        alert = dict(packet.get('alert') or {})
        motion = self._last_motion or {}
        start = np.asarray(eef_before, float)
        goal = np.asarray(eef_after, float)
        motion_fresh = (
            motion
            and int(motion.get('native_step', -10_000))
            >= int(self.robot.sim_steps) - 3
        )
        if float(np.linalg.norm(goal - start)) < 1e-6 and motion_fresh:
            start = np.asarray(motion.get('start', start), float)
            goal = np.asarray(motion.get('goal', goal), float)
            action = motion.get('action', action)
        result = dict(
            kind='GMO_COLLISION',
            session=packet.get('session'),
            event_id=int(alert.get('event_id', 0) or 0),
            command_id=None,
            native_step=int(self.robot.sim_steps),
            executed_count=int(executed_count),
            requested_count=int(requested_count),
            action=None if action is None else np.asarray(action, float).tolist(),
            eef_before=start.tolist(),
            eef_after=goal.tolist(),
            executed_native_step=(
                None if not motion_fresh else int(motion.get('native_step'))
            ),
            raw_alert=alert,
        )
        from avoidance.retreat import recent_motion_world
        result['recent_motion_world'] = recent_motion_world(
            getattr(self.robot, '_collision_history', ()))
        if include_current_observation:
            result['current_observation'] = self.observation()
        return result

    def acknowledge_gmo_event(self, event_id):
        self._handled_gmo_event = max(
            self._handled_gmo_event,
            int(event_id or 0),
        )
        return dict(acknowledged_event_id=self._handled_gmo_event)

    def raw_obs(self):
        
        
        return self.robot.obs

    def elapsed_steps(self):
        return self.robot.sim_steps

    def get_task_language(self):
        return self.robot.task_language

    def cached_image(self):
        return self.observation()['main_images']

    def render_camera(self, camera_name='agentview', height=1024, width=1024, depth=False):
        return self.robot.env.env.sim.render(width=width, height=height, camera_name=camera_name, depth=depth)

    def get_camera_meta(self, camera_name='agentview', height=256, width=256):
        from robosuite.utils import camera_utils as cu
        sim = self.robot.env.env.sim
        extent = float(sim.model.stat.extent)
        return dict(camera_name=camera_name, height=height, width=width,
            intrinsic_K=cu.get_camera_intrinsic_matrix(sim, camera_name, height, width).tolist(),
            extrinsic_cam2world=cu.get_camera_extrinsic_matrix(sim, camera_name).tolist(),
            depth_near=float(sim.model.vis.map.znear)*extent,
            depth_far=float(sim.model.vis.map.zfar)*extent)

    def _call(self, method, kwargs=None, **unused):
        if method == 'env.avoidance_capture':
            return self.robot.sensor_capture()
        raise ValueError('unknown direct sensor method: ' + method)


class NativeRobot:
    def __init__(self, cfg, xml_processor=None, *, headless=False):
        from .gpu import claim_gpu_pid, environment, physical_index
        selected = physical_index(os.environ.get('MUJOCO_EGL_DEVICE_ID', '1'))
        if os.environ.get('MUJOCO_GL') not in (None, 'egl'):
            raise ValueError('collision simulation requires explicitly pinned EGL')
        import sys
        if 'robosuite' in sys.modules and os.environ.get('MUJOCO_GL') != 'egl':
            raise ValueError('configure the physical GPU/EGL before importing robosuite')
        owners = set(filter(None, os.environ.get('COLLISION_OWNED_GPU_PIDS', '').split(',')))
        owners.add(str(os.getpid()))
        os.environ['COLLISION_OWNED_GPU_PIDS'] = ','.join(sorted(owners))
        claim_gpu_pid(os.getpid())
        os.environ.update(environment(selected))
        if os.environ.get('CUDA_VISIBLE_DEVICES'):
            for item in os.environ['CUDA_VISIBLE_DEVICES'].split(','):
                physical_index(item)
        self.cfg = copy.deepcopy(cfg)
        from .vendor.encore.tools.collision_video_quality import enable_render_context_guard
        enable_render_context_guard()
        install_model_hook()
        from libero.libero.envs import OffScreenRenderEnv
        from libero.libero.envs.env_wrapper import ControlEnv
        
        
        
        
        
        kwargs = dict(
            bddl_file_name=cfg.libero.bddl_file,
            horizon=int(cfg.libero.horizon),
            ignore_done=True,
            control_freq=20,
            render_gpu_device_id=selected,
        )
        if getattr(cfg.libero, 'robots', None):
            kwargs['robots'] = cfg.libero.robots
        if headless:
            kwargs.update(
                use_camera_obs=False,
                has_renderer=False,
                has_offscreen_renderer=False,
                camera_names=[],
                camera_depths=False,
            )
            self.env = ControlEnv(**kwargs)
        else:
            kwargs.update(
                camera_heights=256,
                camera_widths=256,
                camera_depths=True,
                camera_names=[
                    'agentview',
                    'robot0_eye_in_hand',
                    'guardian_topview',
                ],
            )
            self.env = OffScreenRenderEnv(**kwargs)
        self.env.seed(int(cfg.libero.seed))
        self.env.reset()
        inner = self.env.env
        prepare_native(inner)
        from robosuite.utils import camera_utils
        self._cu = camera_utils
        self._camera_map = dict(cam_high='agentview', cam_top='guardian_topview',
            cam_arm_wrist='robot0_eye_in_hand', guardian_side_left='guardian_side_left',
            guardian_side_right='guardian_side_right')
        self.frames, self._collision_top_frames, self._collision_frame_steps, self.frame_times = [], [], [], []
        self._grip_cmd = -1.
        self.sim_steps = 0
        self.terminated = self.task_success = False
        self.first_success_step = None
        self.termination_reason = 'RUNNING'
        from collections import deque
        self._collision_history = deque(maxlen=2000)
        self.task_language = getattr(cfg.libero, 'language', '')
        
        from libero.libero import benchmark
        suite = benchmark.get_benchmark_dict()[cfg.libero.suite]()
        states = suite.get_task_init_states(int(cfg.libero.task_id))
        self.obs = self.env.set_init_state(states[int(cfg.libero.seed) % len(states)])
        for _ in range(15):
            self.obs, _, _, _ = self.env.step(np.r_[np.zeros(6), -1.])
        from .vendor.bridge.collision_sensor_rig import _support
        self.table_z = float(_support(ET.fromstring(inner.model.get_xml()))[2])
        self.cfg.table_z = self.table_z
        self.cfg.safety.workspace_z = [self.table_z-.02, self.table_z+.8]
        if self.task_language == '':
            self.task_language = suite.get_task(int(cfg.libero.task_id)).language
        self._collision_geometry = 'instances-v2'
        self._collision_sensor_rig = None
        if not headless:
            from .vendor.bridge.collision_sensor_rig import SensorRig, VIEW_PROFILES
            self._collision_sensor_rig = SensorRig(self, views=VIEW_PROFILES['four'])
        self.client = DirectEnvClient(self)
        self.prim = None
        self.last_motion_report = {}
        self.last_move_residual = 0.
        self.before_action = None
        self.after_action = None
        self.headless = bool(headless)

    def bind_primitives(self, *, model=None, sam3_client=None):
        from robots.libero.tools import LiberoPrimitives
        self.prim = LiberoPrimitives(self.client, model, sam3_client)
        self.prim.set_obs(self.client.observation())
        
        
        self._primitive_move = LiberoPrimitives.move_to
        self._primitive_pose = LiberoPrimitives.move_pose
        return self.prim

    def _step_env(self, delta_pos, delta_rot=None):
        if self.terminated:
            return None
        action = np.r_[np.clip(np.asarray(delta_pos, float), -1., 1.),
            np.zeros(3) if delta_rot is None else np.clip(np.asarray(delta_rot, float), -1., 1.), self._grip_cmd]
        inner = getattr(self.env, 'env', None)
        sim = getattr(inner, 'sim', None)
        sim_time = float(
            getattr(getattr(sim, 'data', None), 'time', 0.0)
        )
        context = dict(
            session=getattr(
                getattr(self, '_avoidance_monitor', None),
                'session',
                getattr(self, '_session', None),
            ),
            native_step=int(self.sim_steps),
            sim_time_s=sim_time,
            recovery_phase=getattr(
                getattr(self, '_avoidance_monitor', None),
                'phase',
                'PROGRAM',
            ),
        )
        before_action = getattr(self, 'before_action', None)
        if before_action is not None:
            before_action(action.copy(), context)
        motion_policy = getattr(self, '_bridge_motion_policy', None)
        if motion_policy is not None:
            motion_policy.before_action(action, context['recovery_phase'])
        self.obs, _, _, _ = self.env.step(action)
        self.sim_steps += 1
        after_physics = getattr(self, 'after_physics', None)
        if after_physics is not None:
            after_physics(self.obs)
        self.task_success = bool(self.env.check_success())
        if self.task_success and self.first_success_step is None:
            self.first_success_step = self.sim_steps
        self.terminated = self.task_success or self.sim_steps >= self.cfg.libero.horizon
        self.termination_reason = ('TASK_SUCCESS' if self.task_success else
                                   'STEP_LIMIT' if self.sim_steps >= self.cfg.libero.horizon
                                   else 'RUNNING')
        self._collision_history.append(self.get_cartesian('arm'))
        after_action = getattr(self, 'after_action', None)
        if after_action is not None:
            after_inner = getattr(self.env, 'env', None)
            after_sim = getattr(after_inner, 'sim', None)
            after_action(
                action.copy(),
                dict(context, native_step=int(self.sim_steps)),
                dict(
                    obs=self.obs,
                    task_success=bool(self.task_success),
                    terminated=bool(self.terminated),
                    sim_time_s=float(
                        getattr(
                            getattr(after_sim, 'data', None),
                            'time',
                            0.0,
                        )
                    ),
                ),
            )
        return self.obs

    def step_raw(self, action):
        action = np.asarray(action, dtype=float)
        if action.shape != (7,) or not np.isfinite(action).all():
            raise ValueError('INVALID_NATIVE_ACTION')
        self._grip_cmd = float(action[-1])
        return self._step_env(action[:3], action[3:6])

    def get_cartesian(self, arm='arm'):
        return np.asarray(self.obs['robot0_eef_pos'], float).copy()

    def get_tool_rotation(self, arm='arm'):
        from scipy.spatial.transform import Rotation
        return Rotation.from_quat(self.obs['robot0_eef_quat']).as_matrix()

    def get_gripper(self, arm='arm'):
        gap = float(np.abs(self.obs['robot0_gripper_qpos']).sum())
        return dict(width_m=gap, effort=3. if self._grip_cmd > 0 and gap > .005 else .05)

    def _report(self, start, goal, result):
        residual = float(np.linalg.norm(self.get_cartesian()-goal))
        self.last_move_residual = residual
        self.last_motion_report = dict(status='terminated' if self.terminated else
            'converged' if residual < .012 else 'not_converged', start=list(start),
            goal=list(goal), residual=residual)
        return result

    def move_cartesian(self, arm, xyz, seconds=2., **kwargs):
        if self.prim is None:
            self.bind_primitives()
        start = self.get_cartesian(arm)
        self.prim.set_obs(self.client.observation())
        options = dict(gripper=self._grip_cmd, max_steps=max(1, int(seconds*self.env.env.control_freq)))
        if 'pos_tol' in kwargs:
            options['tol'] = kwargs['pos_tol']
        result = self._primitive_move(self.prim, np.asarray(xyz).tolist(), **options)
        return self._report(start, np.asarray(xyz), result)

    def move_pose(self, arm, xyz, rotation=None, seconds=3., **kwargs):
        if rotation is None:
            return self.move_cartesian(arm, xyz, seconds=seconds, **kwargs)
        
        
        from scipy.spatial.transform import Rotation
        start = self.get_cartesian(arm)
        target, rotation = np.asarray(xyz, float), np.asarray(rotation, float)
        tol = float(kwargs.get('pos_tol', .012))
        for _ in range(max(1, int(seconds*self.env.env.control_freq))):
            if self.terminated:
                break
            error = target-self.get_cartesian(arm)
            turn = Rotation.from_matrix(rotation@self.get_tool_rotation(arm).T).as_rotvec()
            if np.linalg.norm(error) < tol and np.linalg.norm(turn) < .05:
                break
            self._step_env(np.clip(error, -.02, .02)/.05, np.clip(turn, -.08, .08)/.10)
            if self.prim is not None:
                self.prim.set_obs(self.client.observation())
        return self._report(start, target, {})

    def set_gripper(self, arm, width_m, **kwargs):
        self._grip_cmd = -1. if float(width_m) > .025 else 1.
        for _ in range(max(1, int(kwargs.get('seconds', .25)*self.env.env.control_freq))):
            if self.terminated:
                break
            self._step_env(np.zeros(3))

    def capture(self, camera):
        from robosuite.utils import camera_utils as cu
        from avoidance.frames import Frame
        name = self._camera_map.get(camera, camera)
        sim = self.env.env.sim
        rgb, raw = sim.render(width=512, height=512, camera_name=name, depth=True)
        seg = np.asarray(sim.render(width=512, height=512, camera_name=name, segmentation=True))[::-1]
        mask = (seg[:, :, 0] == 5) & np.isin(seg[:, :, 1], list(robot_element_ids(sim.model, 'geom')))
        return Frame(camera, np.asarray(rgb)[::-1].copy(),
            cu.get_real_depth_map(sim, np.asarray(raw)[::-1]).squeeze(),
            cu.get_camera_intrinsic_matrix(sim, name, 512, 512),
            cu.get_camera_extrinsic_matrix(sim, name), mask)

    def sensor_capture(self):
        frames = self._collision_sensor_rig.capture()
        from .vendor.bridge.collision_sensor_rig import tool_pose
        
        
        wire = [dict(camera=f.camera, rgb=f.rgb, depth=f.depth, intrinsics=f.intrinsics,
                     t_base_cam=f.t_base_cam, robot_self_mask=f.robot_self_mask) for f in frames]
        result=dict(frames=wire, tool_pose=tool_pose(self),
            table_z=self.table_z, workspace=[[-.65, -.75, self.table_z-.02], [.65, .75, self.table_z+.8]],
            provenance='encore-four-view-rgbd-512; robot-only self mask; no obstacle identities')
        observer=getattr(self,'_rgbd_payload_observer',None)
        if observer is not None:
            result['payload_observation']=observer.export()
        return result

    def shutdown(self):
        self.env.close()
