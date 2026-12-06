
from __future__ import annotations
from collections import deque
from contextlib import contextmanager
import json
import os
from pathlib import Path
import time
import urllib.request
import urllib.error
import numpy as np
from .common import HORIZON, RESERVE, RECOVERY_CAP, write_json
from .tape import ProgramTape
from .vendor.bridge_collision import (GMOv2Monitor, CollisionActions, BridgeDetour,
                                       CollisionInterrupted, PhysicalLimit)
from .vendor.bridge.collision_geometry import RouteRejected


class ControlTransferred(BaseException):
    pass


class RecoveryFailed(RuntimeError):
    pass


def calibration_provenance(profile, *, fixture=False, allow_foreign=False):
    if profile.get('backend') != 'pyrua-rpent':
        if allow_foreign:
            return 'BORROWED_FOREIGN_OVERRIDE'
        raise ValueError('PYRUA_GMO_CALIBRATION_REQUIRED')
    if not fixture and (profile.get('fixture_only') or profile.get('calibration_cases') != 20 or
            len(profile.get('training_input_sha256',{})) != 40 or
            len(profile.get('calibration_input_sha256',{})) != 20 or
            len(profile.get('episode_groups',[])) != 60):
        raise ValueError('FORMAL_PYRUA_40_20_CALIBRATION_REQUIRED')
    return 'PYRUA_40_20' if not fixture else 'PYRUA_FIXTURE'


def adapt_borrowed_calibration(profile, robot, out):
    from .vendor.bridge.guardian_gmo import NominalDynamics
    native = robot.env.env.robots[0]
    nominal_sha256 = NominalDynamics(
        native.robot_model.get_xml(), native.robot_joints).sha256
    adapted = dict(profile, nominal_sha256=nominal_sha256)
    path = Path(out)/'borrowed_calibration_profile.json'
    write_json(path, adapted, exclusive=True)
    return path, nominal_sha256


class StructuredWorker:
    
    def query(self, prompt, images, out):
        if images:
            raise ValueError('three-mode requests are structured text only')
        out = Path(out)
        out.mkdir(parents=True, exist_ok=False)
        model=os.environ.get('COLLISION_PLANNER_MODEL') or 'deepseek-flash'
        write_json(out/'request.json',dict(prompt=prompt,images=[],model=model,max_tokens=2048,temperature=0,thinking={'type':'disabled'}))
        base = (os.environ.get('COLLISION_API_BASE') or os.environ.get('OPENAI_BASE_URL','')).rstrip('/')
        key = os.environ.get('COLLISION_API_KEY') or os.environ.get('OPENAI_API_KEY','')
        if not base or not key:
            raise RouteRejected('PLANNER_CREDENTIALS_UNAVAILABLE')
        body = dict(model=model,
                    messages=[dict(role='user', content=prompt)], temperature=0,
                    max_tokens=2048, thinking={'type': 'disabled'},
                    response_format={'type': 'json_object'})
        request = urllib.request.Request(base+'/chat/completions', data=json.dumps(body).encode(),
            headers={'Content-Type':'application/json','Authorization':'Bearer '+key})
        start = time.monotonic()
        usage = None
        try:
            with urllib.request.urlopen(request, timeout=50) as response:
                payload = json.load(response)
            write_json(out/'response.json', payload)
            usage = payload.get('usage')
            write_json(out/'usage.json', dict(known=usage is not None, provider_usage=usage))
            answer = payload['choices'][0]['message']['content']
            return json.loads(answer) if isinstance(answer, str) else answer
        except Exception as exc:
            if isinstance(exc,urllib.error.HTTPError):
                try:
                    failure=json.loads(exc.read(4*1024*1024))
                    usage=failure.get('usage')
                except (ValueError,AttributeError):
                    pass
            
            write_json(out/'error.json', dict(error_type=type(exc).__name__, provider_usage=usage))
            write_json(out/'usage.json', dict(known=usage is not None, provider_usage=usage))
            raise RouteRejected('PLANNER_REQUEST_FAILED', error_type=type(exc).__name__) from exc
        finally:
            write_json(out/'timing.json', dict(started_monotonic_s=start,
                finished_monotonic_s=time.monotonic(), request_to_worker_return_s=time.monotonic()-start))


class PyruaDetour(BridgeDetour):
    def vla_takeover(self):
        robot = self.robot
        monitor = self.owner.monitor
        limit = min(600, max(0, monitor.ceiling-robot.sim_steps))
        if not limit:
            return dict(reason='budget', steps=0)
        self.event('VLA_TAKEOVER_START')
        queue = deque()
        with ProgramTape.recovery():
            for step in range(limit):
                self.budget()
                if not queue:
                    self.event('VLA_INFERENCE_START', control_step=step)
                    actions, _ = robot.prim.model.predict_action_batch(robot.client.observation(), mode='eval')
                    actions = np.asarray(actions)
                    if actions.ndim != 2 or actions.shape[1] != 7 or not len(actions) or not np.isfinite(actions).all():
                        raise RouteRejected('INVALID_VLA_ACTION')
                    queue.extend(actions[:5])
                    self.event('VLA_INFERENCE_FINISH', control_step=step, action_count=len(actions))
                try:
                    robot.step_raw(queue.popleft())
                except CollisionInterrupted:
                    self.event('VLA_TAKEOVER_FINISH', reason='GMO_COLLISION', steps=step+1)
                    return dict(reason='GMO_COLLISION', steps=step+1)
                robot.prim.set_obs(robot.client.observation())
                self.event('VLA_STEP', eef=robot.get_cartesian('arm'))
                if robot.terminated:
                    self.event('VLA_TAKEOVER_FINISH', reason='episode_terminated', steps=step+1)
                    return dict(reason='episode_terminated', steps=step+1)
        self.event('VLA_TAKEOVER_FINISH', reason='budget', steps=limit)
        return dict(reason='budget', steps=limit)


class Runtime:
    
    def __init__(self, robot, out, calibration, *, legacy=None, passive=False,
                 worker=None, monitor_factory=GMOv2Monitor, actions_factory=CollisionActions, fixture=False):
        self.robot, self.prim, self.legacy = robot, robot.prim, legacy
        self.out = Path(out)
        self.active = False
        self.transferred = False
        self.diagnoser = legacy.diagnoser if legacy is not None else None
        if self.diagnoser is None:
            from avoidance.diagnostic_core import GenericDiagnoser
            self.diagnoser = GenericDiagnoser()
        from .common import read_json
        calibration = Path(calibration)
        if calibration.is_dir():
            native = robot.env.env.robots[0]
            from .vendor.bridge.guardian_gmo import NominalDynamics
            nominal = NominalDynamics(native.robot_model.get_xml(), native.robot_joints)
            matches = [p for p in calibration.glob('*.json')
                       if read_json(p).get('nominal_sha256') == nominal.sha256]
            if len(matches) != 1:
                raise ValueError('ONE_PYRUA_PROFILE_PER_NOMINAL_MODEL_REQUIRED')
            calibration = matches[0]
        source_calibration = calibration
        profile=read_json(source_calibration)
        allow_foreign = os.environ.get('PYRUA_COLLISION_ALLOW_FOREIGN_CALIBRATION') == '1'
        calibration_mode = calibration_provenance(
            profile, fixture=fixture, allow_foreign=allow_foreign)
        if calibration_mode == 'BORROWED_FOREIGN_OVERRIDE':
            calibration, target_nominal_sha256 = adapt_borrowed_calibration(
                profile, robot, self.out)
            write_json(self.out/'calibration_provenance.json', dict(
                mode=calibration_mode,
                source=os.environ.get('PYRUA_COLLISION_CALIBRATION_SOURCE','unspecified'),
                calibration_path=str(source_calibration.resolve()),
                nominal_model_identity_overridden=True,
                target_nominal_sha256=target_nominal_sha256,
                formal_pyrua_40_20=False))
        self.monitor = monitor_factory(robot, self.out/'detector', calibration, passive=passive,
                                        deadline=time.time()+1200)
        self.actions = actions_factory(self.monitor, self.out/'recovery', None, None,
                                        worker=worker or StructuredWorker(), factory=PyruaDetour)
        self.passive = passive
        self.robot.collision_runtime = self
        self._payload_cache = None
        self._install()

    def _install(self):
        prim = self.prim
        for name in ('move_to', 'move_pose'):
            native = getattr(prim, name)
            def motion(xyz, _native=native, _name=name, **kwargs):
                if self.transferred:
                    raise ControlTransferred('bounded VLA already owns control')
                rotation = self._rotation(kwargs)
                self.robot._grip_cmd = float(kwargs.get('gripper', -1.))
                try:
                    with self.monitor.motion('arm', xyz, rotation,
                        kwargs.get('max_steps', 150 if _name == 'move_pose' else 80)/self.robot.env.env.control_freq,
                        _name):
                        result = _native(xyz, **kwargs)
                    self.robot._report(self.monitor.current['start'] if self.monitor.current else
                        self.robot.get_cartesian(), np.asarray(xyz), result)
                    return result
                except CollisionInterrupted as exc:
                    prim.set_obs(self.robot.client.observation())
                    outcome = self.recover(exc.evidence, finalize=lambda: self._finish_native(_native, xyz, kwargs))
                    result = dict(name=_name, target_xyz=list(xyz), avoidance=outcome,
                        final_eef_pos=self.robot.get_cartesian().tolist(),
                        final_dist_m=float(np.linalg.norm(np.asarray(xyz)-self.robot.get_cartesian())),
                        libero_terminated=self.robot.client.episode_terminated)
                    if self.legacy is not None:
                        self.legacy.last_move = result
                    return result
            setattr(prim, name, motion)
        native_grip = prim.set_gripper
        def grip(*args, **kwargs):
            old = self.monitor.closing_gripper
            self.monitor.closing_gripper = old or float(kwargs.get('gripper', args[0] if args else -1.)) > 0
            try:
                return native_grip(*args, **kwargs)
            finally:
                self.monitor.closing_gripper = old
        prim.set_gripper = grip

    def _rotation(self, kwargs):
        from scipy.spatial.transform import Rotation
        from scipy.optimize import least_squares
        current = self.robot.get_tool_rotation()
        if all(kwargs.get(k) is None for k in ('target_pitch','target_yaw')):
            return None
        def angles(matrix):
            return np.array([np.arctan2(matrix[1,2],-matrix[2,2]),
                             np.arctan2(matrix[1,0],matrix[0,0])])
        desired = angles(current)
        for i,key in enumerate(('target_pitch','target_yaw')):
            if kwargs.get(key) is not None:desired[i]=float(kwargs[key])
        def residual(vector):
            measured=angles(Rotation.from_rotvec(vector).as_matrix()@current)
            error=(measured-desired+np.pi)%(2*np.pi)-np.pi
            return np.r_[error,1e-6*np.asarray(vector)]
        answer=least_squares(residual,np.zeros(3),max_nfev=80,ftol=1e-10,xtol=1e-10,gtol=1e-10)
        
        
        return Rotation.from_rotvec(answer.x).as_matrix()@current

    def _finish_native(self, native, xyz, kwargs):
        with self.monitor.motion('arm',xyz,self._rotation(kwargs),
                kwargs.get('max_steps',80)/self.robot.env.env.control_freq,'native-final'):
            result=native(xyz,**kwargs)
        if np.linalg.norm(np.asarray(xyz)-self.robot.get_cartesian()) >= float(kwargs.get('tol',.012)):
            raise RecoveryFailed('NATIVE_FINAL_TARGET_UNREACHED')
        rotation=self.robot.get_tool_rotation()
        measured=dict(target_pitch=float(np.arctan2(rotation[1,2],-rotation[2,2])),
                      target_yaw=float(np.arctan2(rotation[1,0],rotation[0,0])))
        for key,value in measured.items():
            if kwargs.get(key) is not None and abs((float(kwargs[key])-value+np.pi)%(2*np.pi)-np.pi)>float(kwargs.get('ori_tol',.05)):
                raise RecoveryFailed('NATIVE_FINAL_ORIENTATION_UNREACHED')
        return result

    def holding(self, verify=False):
        if self.legacy is None or not self.legacy.hold_verified:
            return False
        if not .003 < float(self.prim._last_obs_gripper) < .070:
            return False
        if getattr(self,'_hold_lost',False):return False
        if verify:
            from contextlib import nullcontext
            scope=getattr(self.robot,'sensor_evidence_scope',nullcontext)
            with scope():
                now=self.legacy._seg_target()
                if now is not None and now.follows_tool is False:
                    confirm=self.legacy._seg_target()
                    if confirm is None or confirm.follows_tool is not False:
                        now=confirm
            from avoidance.diagnostic_core import Context
            diagnosis=self.diagnoser.diagnose(Context(self.robot.sim_steps,HORIZON,'TRANSPORT',
                gripper_closed_command=True,finger_gap=float(self.prim._last_obs_gripper),
                previous_hold_verified=True,target_now=now,
                identity_consistent=now.follows_tool if now is not None else None))
            self.monitor.event('COLLISION_HOLD_DIAGNOSIS',diagnosis=diagnosis.as_dict())
            if diagnosis.code in ('TARGET_IDENTITY_DRIFT','HOLD_LOST_AFTER_VERIFIED','OBJECT_SLIPPED','GRASP_CONTACT_LOST'):
                self._hold_lost=True
                return False
        return True

    def payload_version(self):
        return (getattr(self.legacy,'regrasps',0),getattr(self.legacy,'pick_prompt',None))

    def cache_verified_payload(self):
        if self.legacy is None or not self.holding():
            self._payload_cache=None
            return
        if getattr(self,'_payload_cache',None) and self._payload_cache[0]==self.payload_version():
            return
        from .payload import observe
        try:
            measured=observe(self.robot,self.legacy,self.out/f'payload_{self.robot.sim_steps:05d}')
            if measured is not None:self._payload_cache=(self.payload_version(),measured)
        except Exception as exc:
            self.monitor.event('PAYLOAD_OBSERVATION_UNAVAILABLE',error_type=type(exc).__name__)

    def signature(self):
        held=self.holding()
        result=dict(holding=held,foot=.04,h=.02,
            envelope=dict(radius=.05,xy_padding=.082,down=.02,up=.07),source='known tool geometry')
        if held:
            self.cache_verified_payload()
            cached=getattr(self,'_payload_cache',None)
            if cached is not None and cached[0]==self.payload_version():
                return dict(cached[1])
            
            
            result.update(foot=.20,h=.30,source='declared conservative unknown payload bounds',
                envelope=dict(radius=.10,xy_padding=.132,down=.32,up=.07))
        return result

    def recover(self, evidence, finalize=None):
        if self.active:
            return dict(status='failed', reason='RECONTACT_OR_STALL')
        from avoidance.diagnostic_core import Context, CollisionEvidence
        diagnosis = self.diagnoser.diagnose(Context(self.robot.sim_steps, HORIZON,
            'TRANSPORT', collision=CollisionEvidence(**evidence)))
        self.monitor.event('DIAGNOSIS', diagnosis=diagnosis.as_dict())
        if diagnosis.action != 'RECOVER_COLLISION':
            raise RecoveryFailed(diagnosis.code)
        self.active = True
        self._hold_lost = False
        outcome = None
        try:
            self.monitor.push_budget(HORIZON, RESERVE, RECOVERY_CAP)
            with ProgramTape.recovery():
                outcome = self.actions.start(evidence, self.signature())
                while outcome.get('status') == 'move_required':
                    try:
                        self.robot.move_pose('arm', outcome['xyz'], rotation=outcome.get('rotation'),
                                             seconds=float(outcome['seconds']))
                    except CollisionInterrupted:
                        
                        
                        pass
                    self.prim.set_obs(self.robot.client.observation())
                    outcome = self.actions.next(holding_verified=self.holding(verify=True))
                if outcome.get('status') == 'recovered' and finalize is not None:
                    finalize()
            if outcome['status'] in ('vla_taken_over', 'episode_ended', 'task_complete'):
                self.transferred = True
                raise ControlTransferred(outcome['status'])
            if outcome['status'] != 'recovered' and outcome.get('reason') not in ('HOLD_LOST', 'HOLD_UNCONFIRMED'):
                raise RecoveryFailed(str(outcome.get('reason')))
            return outcome
        except PhysicalLimit as exc:
            raise RecoveryFailed(str(exc)) from exc
        finally:
            self.actions.cancel('CALLER_FINISHED')
            if self.monitor.budget_stack:
                self.monitor.pop_budget()
            self.active = False

    def close(self):
        self.monitor.close()
