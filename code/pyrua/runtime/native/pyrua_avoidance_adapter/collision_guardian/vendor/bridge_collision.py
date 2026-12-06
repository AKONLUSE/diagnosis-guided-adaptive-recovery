




from __future__ import annotations

from collections import deque
from contextlib import contextmanager
from datetime import datetime
from zoneinfo import ZoneInfo
import json
from pathlib import Path
import time

import numpy as np

from collision_guardian.vendor.bridge.guardian_gmo_stream import GMOStream


class CollisionInterrupted(Exception):
    def __init__(self, evidence):
        super().__init__('GMO_V2_ALARM')
        self.evidence = evidence


class PhysicalLimit(Exception):
    pass


class GMOv2Monitor:
    GOAL_PROXIMITY_M = 0.05

    def __init__(self, robot, out, calibration, *, passive=False, deadline=None,
                 stream_factory=GMOStream):
        self.robot, self.out = robot, Path(out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.passive, self.deadline = passive, deadline
        self.current = None
        self.closing_gripper = False
        self.path_goal = None
        self.path_rotation = None
        self.phase = 'PROGRAM'
        self.before_step = None
        self.after_step = None
        self.private_substep = None
        self.private_close = None
        self.command_id = self.event_id = 0
        self.last_event = None
        self.last_alarm = None
        self.budget_stack = []
        self.closed = False
        robot._collision_detector = 'gmo-v2'
        robot._collision_history = deque(maxlen=2000)
        self.stream = stream_factory(robot, self.out, calibration=calibration,
            enabled=self.detector_enabled, context=lambda: self.current,
            expected_version='gmo-v2',
            private_callback=lambda: self.private_substep() if self.private_substep else None)
        self.install()

    def goal_distance_m(self):
        if self.current is None:
            return None
        goal = np.asarray(self.current['goal'], dtype=float)
        eef = np.asarray(self.robot.get_cartesian('arm'), dtype=float)
        if (goal.shape != (3,) or eef.shape != (3,)
                or not np.isfinite(goal).all() or not np.isfinite(eef).all()):
            return None
        return float(np.linalg.norm(goal-eef))

    def near_goal(self):
        distance = self.goal_distance_m()
        return distance is not None and distance <= self.GOAL_PROXIMITY_M + 1e-9

    def detector_enabled(self):
        return (self.phase != 'RETREAT' and
                (self.passive or not self.closing_gripper and not self.near_goal()))

    @property
    def ceiling(self):
        return self.budget_stack[-1] if self.budget_stack else None

    def event(self, name, **fields):
        row = dict(event=name, timestamp=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
                   sim_steps=int(self.robot.sim_steps),sim_time_s=float(self.robot.env.env.sim.data.time),
                   monotonic_s=time.monotonic(), wall_time_s=time.time(), **fields)
        with (self.out / 'events.jsonl').open('a') as f:
            f.write(json.dumps(row) + '\n')
        return row

    def push_budget(self, horizon, reserve, cap):
        if not all(type(v) is int for v in (horizon, reserve, cap)) or reserve < 150 or cap <= 0:
            raise ValueError('invalid Bridge recovery budget')
        physical_horizon = int(self.robot.cfg.libero.horizon)
        if horizon != physical_horizon:
            raise ValueError('client and physical horizons differ')
        end = min(horizon-reserve, int(self.robot.sim_steps)+cap)
        if self.ceiling is not None:
            end = min(end, self.ceiling)
        self.budget_stack.append(end)
        self.event('RECOVERY_BUDGET_PUSH', ceiling=end, reserve=reserve, cap=cap)
        return end

    def pop_budget(self):
        if not self.budget_stack:
            raise ValueError('unbalanced recovery budget')
        self.budget_stack.pop()
        self.event('RECOVERY_BUDGET_POP', ceiling=self.ceiling)

    def check_budget(self):
        if self.robot.terminated:
            raise PhysicalLimit('ENVIRONMENT_TERMINATED')
        if self.ceiling is not None and self.robot.sim_steps >= self.ceiling:
            raise PhysicalLimit('RECOVERY_BUDGET_EXHAUSTED')
        if self.deadline is not None and time.time() >= self.deadline:
            raise PhysicalLimit('WALL_TIMEOUT')

    @contextmanager
    def motion(self, arm, goal, rotation, seconds, source):
        old = self.current
        self.command_id += 1
        start = np.asarray(self.robot.get_cartesian(arm), float)
        goal = np.asarray(goal, float)
        self.current = dict(command_id=self.command_id, start=start.tolist(),
            goal=goal.tolist(), original_goal=(goal.tolist() if self.path_goal is None
                                              else self.path_goal.tolist()),
            rotation=None if rotation is None else np.asarray(rotation).tolist(),
            original_rotation=(None if (rotation if self.path_goal is None else self.path_rotation) is None
                else np.asarray(rotation if self.path_goal is None else self.path_rotation).tolist()),
            source=source, seconds=float(seconds),step_start=int(self.robot.sim_steps),
            gripper_command=float(self.robot._grip_cmd))
        context = dict(self.current)
        self.event('COMMAND_START', **context)
        try:
            yield
        except CollisionInterrupted:
            residual = float(np.linalg.norm(goal-self.robot.get_cartesian(arm)))
            self.robot.last_move_residual = residual
            self.robot.last_motion_report = dict(status='stalled', start=start.tolist(),
                goal=goal.tolist(), residual=residual)
            raise
        finally:
            self.event('COMMAND_END', command_id=context['command_id'],
                eef=np.asarray(self.robot.get_cartesian(arm)).tolist())
            self.current = old

    def install(self):
        robot = self.robot
        native_move, native_pose = robot.move_cartesian, robot.move_pose
        native_grip = robot.set_gripper
        def grip(arm, width_m, *args, **kw):
            previous = self.closing_gripper
            self.closing_gripper = previous or float(width_m) < .025
            try:
                return native_grip(arm, width_m, *args, **kw)
            finally:
                self.closing_gripper = previous
        def move(arm, xyz, seconds=2., **kw):
            kw.pop('stall_monitor', None)
            with self.motion(arm, xyz, None, seconds, 'move'):
                return native_move(arm, xyz, seconds=seconds, **kw)
        def pose(arm, xyz, rotation=None, seconds=3., **kw):
            kw.pop('stall_monitor', None)
            with self.motion(arm, xyz, rotation, seconds, 'move_pose'):
                return native_pose(arm, xyz, rotation=rotation, seconds=seconds, **kw)
        robot.move_cartesian, robot.move_pose, robot.set_gripper = move, pose, grip
        native_step = robot._step_env
        def step(*args, **kw):
            if robot.terminated:return None
            self.check_budget()
            if self.before_step is not None:self.before_step()
            before = robot.sim_steps
            result = native_step(*args, **kw)
            if robot.sim_steps > before:
                if self.after_step is not None:self.after_step()
                alerts = self.stream.pop()
                for alert in alerts:
                    self.event_id += 1
                    ctx = self.current or {}
                    distance = self.goal_distance_m()
                    evidence = dict(event_id=self.event_id, detector='gmo-v2',
                        native_step=int(robot.sim_steps), score=float(alert['score']),
                        threshold=float(self.stream.alarm.threshold), phase=alert['phase'],
                        internal_time_s=alert['internal_time_s'],
                        command_id=ctx.get('command_id'), start=ctx.get('start'),
                        goal=ctx.get('goal'), original_goal=ctx.get('original_goal'),
                        source=ctx.get('source'), rotation=ctx.get('original_rotation'),
                        eef=np.asarray(robot.get_cartesian('arm')).tolist())
                    grip_suppressed = not self.passive and self.closing_gripper
                    goal_suppressed = (not self.passive and distance is not None
                                       and distance <= self.GOAL_PROXIMITY_M + 1e-9)
                    self.event('GMO_GRIPPER_CLOSE_SUPPRESSED' if grip_suppressed else
                               'GMO_GOAL_PROXIMITY_SUPPRESSED' if goal_suppressed else 'GMO_ALARM',
                               evidence=evidence, passive=self.passive,
                               goal_distance_m=distance)
                    if grip_suppressed or goal_suppressed:
                        continue
                    if not self.passive and self.phase != 'RETREAT' and not robot.terminated:
                        self.last_alarm = dict(evidence)
                        self.last_event = evidence
                        raise CollisionInterrupted(evidence)
            return result
        robot._step_env = step

    def move_path(self, arm, points, rotation=None, seconds=4.):
        points = list(points)
        if not points:
            raise ValueError('move_path requires points')
        old, old_rotation = self.path_goal, self.path_rotation
        self.path_goal = np.asarray(points[-1], float)
        rotations = None if rotation is None else np.asarray(rotation, float)
        self.path_rotation = None if rotations is None else rotations if rotations.ndim == 2 else rotations[-1]
        try:
            for i, point in enumerate(points):
                r = None if rotations is None else rotations if rotations.ndim == 2 else rotations[i]
                if r is None:
                    self.robot.move_cartesian(arm, point, seconds=seconds/len(points))
                else:
                    self.robot.move_pose(arm, point, rotation=r, seconds=seconds/len(points))
        finally:
            self.path_goal, self.path_rotation = old, old_rotation

    def metadata(self):
        event, self.last_event = self.last_event, None
        return dict(motion_report=dict(getattr(self.robot, 'last_motion_report', {})),
                    collision_event=event)

    def close(self):
        if not self.closed:
            self.closed = True
            if self.private_close is not None:self.private_close()
            result = self.stream.close()
            (self.out/'SUMMARY.json').write_text(json.dumps(result, indent=2)+'\n')


class CollisionActions:
    
    def __init__(self, monitor, out, config, vla_endpoint, *, worker=None, factory=None):
        self.monitor, self.robot = monitor, monitor.robot
        self.out, self.config = Path(out), config
        self.vla_endpoint, self.worker = vla_endpoint, worker
        self.factory = factory
        self.current = None
        self.current_event = None
        self.holding_verified = False

    def start(self, evidence, signature):
        if self.current is not None:
            raise ValueError('collision action transaction already active')
        
        if (evidence.get('event_id') != self.monitor.event_id
                or evidence != self.monitor.last_alarm):
            raise ValueError('stale or modified collision event')
        evidence = dict(self.monitor.last_alarm)
        if self.monitor.ceiling is None:
            raise ValueError('collision actions require a shared Bridge budget')
        self.current_event = evidence
        self.holding_verified = bool(signature.get('holding'))
        cls = self.factory or BridgeDetour
        self.current = cls(self, self.out/f"event_{evidence['event_id']:04d}", signature)
        return self.next()

    def next(self, holding_verified=None):
        if self.current is None:
            raise ValueError('no active collision transaction')
        if holding_verified is not None:
            self.holding_verified = bool(holding_verified)
        e = self.current_event
        reply = self.current.recover(e['original_goal'], e.get('rotation'), self.current.signature)
        if reply.get('reason')=='ENVIRONMENT_TERMINATED':
            reply=dict(reply,status='episode_ended')
            self.current.result.update(status='episode_ended',reason='ENVIRONMENT_TERMINATED')
            self.current.event('RECOVERY_FINISH',status='episode_ended',reason='ENVIRONMENT_TERMINATED')
            self.current.save()
        if reply.get('status') != 'move_required':
            self.current = self.current_event = None
            self.monitor.phase = 'PROGRAM'
        return reply

    def cancel(self,reason='CALLER_ABORTED'):
        if self.current is not None:
            if self.current._sequence is not None:self.current._sequence.close()
            self.current.result.update(status='failed',reason=reason)
            self.current.event('RECOVERY_FINISH',status='failed',reason=reason)
            self.current.save()
        self.current = self.current_event = None
        self.monitor.phase = 'PROGRAM'



from collision_guardian.vendor.bridge.collision_runtime import CollisionRecovery
from collision_guardian.vendor.bridge.collision_geometry import RouteRejected


class BridgeDetour(CollisionRecovery):
    def __init__(self, owner, out, signature):
        self.owner, self.signature = owner, signature
        e = owner.current_event
        super().__init__(owner.robot, out, config=owner.config,
            worker=owner.worker, trigger='force-on-stall', start_mode='waypoint',
            vla_endpoint=owner.vla_endpoint, deadline=owner.monitor.deadline,
            verification='off', planner='three-mode', geometry='instances-v2',
            blocked_motion=dict(start=e['start'], goal=e['goal'],
                                command_id=e['command_id'], source=e['source']))
        self.generalized = True
        self.phase = 'HELD_TRANSPORT' if signature.get('holding') else 'FREE_APPROACH'
        self.recovery_enabled = True
        local = signature.get('payload_local_points')
        if signature.get('holding') and local is not None:
            from collision_guardian.vendor.bridge.collision_sensor_rig import tool_pose
            pose = tool_pose(self.robot)
            points = np.asarray(local, float) @ pose[:3, :3].T + pose[:3, 3]
            self.scene_state.payload.bind(points, pose)

    def budget(self):
        try:
            self.owner.monitor.check_budget()
        except PhysicalLimit as exc:
            reason='ENVIRONMENT_TERMINATED' if str(exc)=='ENVIRONMENT_TERMINATED' else 'EXEC_BUDGET'
            raise RouteRejected(reason, source=str(exc)) from exc

    def held(self):
        return self.phase == 'FREE_APPROACH' or self.owner.holding_verified

    def event(self, event, **fields):
        if event == 'RETREAT_START':
            self.owner.monitor.phase = 'RETREAT'
        elif event == 'RETREAT_FINISH':
            self.owner.monitor.phase = 'AFTER_RETREAT'
        elif event == 'CONTROL_MOVE_REQUEST':
            self.owner.monitor.phase = 'RETREAT' if fields.get('retreat') else 'COLLISION_ROUTE'
        elif event.startswith('VLA_'):
            self.owner.monitor.phase = 'VLA_FALLBACK'
        return super().event(event, **fields)

    def pi05_components(self):
        from rpent.utils.rpc.client_utils import make_rpc_client
        from rpent.robots.components.pi05_vla_client import Pi05VLAClient
        from heron.skills.openpi_backend import quat_to_axisangle
        from openpi_client import image_tools
        return (Pi05VLAClient(make_rpc_client(self.vla_endpoint), embodiment='libero'),
                image_tools,quat_to_axisangle)

    def vla_takeover(self):
        
        limit = min(600, max(0, self.owner.monitor.ceiling-self.robot.sim_steps))
        if not limit:
            return dict(reason='budget', steps=0)
        self.budget()
        self.event('VLA_TAKEOVER_START')
        from pi05_service import request_service
        try:
            service = request_service(self.owner.monitor.deadline)
            self.event('VLA_SERVICE_READY', **service)
        except (RuntimeError, OSError, TimeoutError) as exc:
            self.event('VLA_SERVICE_FAILED', reason=str(exc))
            raise RouteRejected('PI05_SERVICE_UNAVAILABLE', source=str(exc)) from exc
        self.budget()
        client,image_tools,quat_to_axisangle=self.pi05_components()
        queue = deque()
        for step in range(limit):
            self.budget()
            if not queue:
                obs = self.robot.obs
                def image(key):
                    return image_tools.convert_to_uint8(image_tools.resize_with_pad(
                        np.ascontiguousarray(obs[key][::-1, ::-1]), 224, 224))
                wire = dict(main_images=image('agentview_image'),
                    wrist_images=image('robot0_eye_in_hand_image'),
                    states=np.concatenate([obs['robot0_eef_pos'],
                        quat_to_axisangle(obs['robot0_eef_quat']), obs['robot0_gripper_qpos']]),
                    task_descriptions=self.robot.task_language)
                self.event('VLA_INFERENCE_START', control_step=step)
                actions = np.asarray(client.predict(wire))
                self.event('VLA_INFERENCE_FINISH', control_step=step, action_count=len(actions))
                if actions.ndim != 2 or actions.shape[1] != 7 or not np.isfinite(actions).all():
                    raise RouteRejected('INVALID_VLA_ACTION')
                queue.extend(actions[:5])
            try:
                self.robot.step_raw(queue.popleft())
            except CollisionInterrupted:
                self.event('VLA_TAKEOVER_FINISH', reason='GMO_COLLISION', steps=step+1)
                return dict(reason='GMO_COLLISION', steps=step+1)
            self.event('VLA_STEP', eef=self.robot.get_cartesian('arm'))
            if self.robot.terminated:
                self.event('VLA_TAKEOVER_FINISH', reason='episode_terminated', steps=step+1)
                return dict(reason='episode_terminated', steps=step+1)
        self.event('VLA_TAKEOVER_FINISH', reason='budget', steps=limit)
        return dict(reason='budget', steps=limit)
