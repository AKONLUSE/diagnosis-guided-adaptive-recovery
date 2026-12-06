
import json
import os
import time
import traceback
from pathlib import Path
from types import SimpleNamespace
import numpy as np


class WorkerMonitor:
    def __init__(self, env):
        self.env = env
        inner = getattr(env, 'env', env)
        while hasattr(inner, 'env'):
            inner = inner.env
        self.inner = inner
        self.mode = os.environ.get('AVOIDANCE_DETECTOR', 'gmo-v2')
        self.phase = 'PROGRAM'
        self.out = Path(os.environ.get('AVOIDANCE_OUT', os.environ.get('DISTURB_OUT', '/tmp')))
        self.out.mkdir(parents=True, exist_ok=True)
        self.session = '%d-%d' % (os.getpid(), time.time_ns())
        self.steps = self.samples = self.event_id = 0
        self.alert = None
        self.current = None
        self.status, self.error = 'READY', None
        self.tap = self.observer = self.alarm = self.raw = None
        self.grip = -1.
        if self.mode in ('gmo-v2', 'collect'):
            try:
                self._install_motor_tap()
            except Exception as exc:
                self.status, self.error = 'UNAVAILABLE', str(exc)
        native = getattr(env.step, '__avoidance_native__', env.step)

        def step(action):
            self.grip = float(np.asarray(action).reshape(-1)[-1])
            result = native(action)
            self.steps += 1
            return result

        step.__avoidance_native__ = native
        env.step = step
        inner._avoidance_packet = self.packet
        inner._avoidance_capture = self.capture
        inner._avoidance_phase = self.set_phase

    def _install_motor_tap(self):
        from .vendor.guardian_gmo_signals import MotorSignalTap
        from .vendor.guardian_gmo import MomentumObserver
        from .vendor.guardian_gmo_v2 import GMOConsensusAlarm
        shim = SimpleNamespace(env=SimpleNamespace(env=self.inner))
        self.tap = MotorSignalTap(shim)
        self.observer = MomentumObserver(self.tap.dynamics)
        self.nominal_path = self.out/('nominal_%s.xml' % self.session)
        self.nominal_path.write_text(self.tap.dynamics.xml)
        meta=dict(episode_group=os.environ.get('AVOIDANCE_EPISODE_ID'),
                  declared_clean=not bool(os.environ.get('DISTURB_KIND')),
                  baseline_recovery_enabled=os.environ.get('GUARDIAN_ARM')=='1',
                  backend='pyrua-rpent')
        (self.out/('motor_meta_%s.json'%self.session)).write_text(json.dumps(meta,indent=2))
        if self.mode == 'gmo-v2':
            calibration = json.loads(Path(os.environ['AVOIDANCE_CALIBRATION']).read_text())
            if calibration.get('backend') != 'pyrua-rpent':
                raise ValueError('a PyRUA calibration is required; Encore thresholds are not auto-reused')
            if calibration.get('development_only') and os.environ.get('AVOIDANCE_ALLOW_DEVELOPMENT_CALIBRATION')!='1':
                raise ValueError('development-only calibration requires explicit opt-in')
            if calibration.get('nominal_xml') != self.tap.dynamics.xml:
                raise ValueError('calibration robot model differs (direct XML comparison)')
            from .config import gmo_threshold
            self.alarm = GMOConsensusAlarm(
                calibration, multiplier=gmo_threshold()/float(calibration['threshold'])
            )
        self.raw = (self.out/('motor_%s.jsonl' % self.session)).open('w', buffering=1)
        self.tap.install(self.sample, lambda: None)

    def sample(self, sample):
        from .vendor.guardian_gmo import phase_name
        try:
            if self.observer.previous is not None and sample['time_s'] <= self.observer.previous[0]:
                self.observer.reset()
                if self.alarm:
                    self.alarm.reset()
            residual, reset = self.observer.update(sample['time_s'], sample['q'], sample['dq'], sample['torque_nm'])
            native = self.inner.robots[0]
            gripper_indexes = native._ref_gripper_joint_pos_indexes
            if isinstance(gripper_indexes, dict):
                gripper_indexes = next(iter(gripper_indexes.values()))
            gap = float(np.abs(self.inner.sim.data.qpos[gripper_indexes]).sum())
            phase = phase_name(self.grip, gap)
            self.samples += 1
            row = dict(time_s=sample['time_s'], q=sample['q'].tolist(), dq=sample['dq'].tolist(),
                       torque_nm=sample['torque_nm'].tolist(), residual_nm=residual.tolist(),
                       phase=phase, reset=bool(reset), control_step=self.steps)
            self.raw.write(json.dumps(row)+'\n')
            if self.alarm:
                decision = self.alarm.update(sample['time_s'], residual, phase)
                self.current = dict(
                    available=True,
                    score=float(decision['score']),
                    threshold=float(self.alarm.threshold),
                    latched=bool(decision.get('latched', False)),
                    phase=phase,
                    sample_time_s=float(sample['time_s']),
                    sample_count=int(self.samples),
                )
                if decision['alarm'] and self.phase != 'RETREAT':
                    self.event_id += 1
                    self.alert = dict(event_id=self.event_id, score=decision['score'],
                        threshold=self.alarm.threshold, phase=phase, internal_time_s=sample['time_s'])
        except Exception as exc:
            self.status, self.error = 'UNAVAILABLE', str(exc)
            self.traceback = traceback.format_exc()

    def packet(self):
        packet = dict(schema='pyrua-avoidance-sensors-v1', session=self.session, status=self.status,
                      error=self.error, worker_steps=self.steps, motor_samples=self.samples,
                      detector=self.mode, alert=self.alert,
                      gmo_current=dict(self.current) if self.current else dict(
                          available=False, reason='NO_GMO_SAMPLE'),
                      recovery_phase=self.phase,
                      threshold=None if self.alarm is None else self.alarm.threshold)
        if hasattr(self, 'traceback'):
            packet['traceback'] = self.traceback
        return packet

    def set_phase(self, phase):
        self.phase = phase
        return {'phase': phase}

    def capture(self):
        from robosuite.utils import camera_utils as cu
        sim = self.inner.sim
        before = (float(sim.data.time), np.array(sim.data.qpos, copy=True), np.array(sim.data.qvel, copy=True))
        geoms = [i for i in range(sim.model.ngeom)
                 if (sim.model.body_id2name(int(sim.model.geom_bodyid[i])) or '').startswith(('robot0_', 'gripper0_'))]
        frames = []
        cameras = ('frontview', 'agentview', 'sideview', 'robot0_eye_in_hand')
        for camera in cameras:
            rgb, depth = sim.render(width=256, height=256, camera_name=camera, depth=True)
            seg = np.asarray(sim.render(width=256, height=256, camera_name=camera, segmentation=True))[::-1]
            mask = (seg[:,:,0] == 5) & np.isin(seg[:,:,1], geoms)
            frames.append(dict(camera=camera, rgb=np.asarray(rgb)[::-1].copy(),
                depth=cu.get_real_depth_map(sim, np.asarray(depth)[::-1]).squeeze().astype(np.float32),
                intrinsics=cu.get_camera_intrinsic_matrix(sim, camera, 256, 256),
                t_base_cam=cu.get_camera_extrinsic_matrix(sim, camera), robot_self_mask=mask))
        native = self.inner.robots[0]
        site = native.eef_site_id
        pose = np.eye(4)
        pose[:3,3] = sim.data.site_xpos[site]
        pose[:3,:3] = np.asarray(sim.data.site_xmat[site]).reshape(3,3)
        
        from .frames import Frame
        from .vendor.collision_geometry import observed_cloud
        cloud = observed_cloud([Frame(**f) for f in frames])
        usable = cloud[(cloud[:,2] > pose[2,3]-.55) & (cloud[:,2] < pose[2,3]-.025)]
        if len(usable) < 100:
            raise RuntimeError('support plane is not observable')
        bins = np.round(usable[:,2]/.005).astype(int)
        values, counts = np.unique(bins, return_counts=True)
        table = float(values[np.argmax(counts)]*.005)
        if (float(sim.data.time) != before[0] or not np.array_equal(sim.data.qpos,before[1])
                or not np.array_equal(sim.data.qvel,before[2])):
            raise RuntimeError('sensor capture changed physics state')
        return dict(frames=frames, tool_pose=pose, table_z=table,
                    workspace=[[-.65,-.75,table-.02],[.65,.75,table+.80]],
                    provenance='four native RGB-D cameras; robot-only pixel mask; no object identities')

    def close(self):
        if self.tap:
            self.tap.close()
        if self.raw:
            self.raw.close()


def install_worker(env):
    old = getattr(env, '_avoidance_monitor', None)
    if old is not None:
        old.close()
    monitor = WorkerMonitor(env)
    env._avoidance_monitor = monitor
    return monitor
