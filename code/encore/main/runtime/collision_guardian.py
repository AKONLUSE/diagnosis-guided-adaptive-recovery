from __future__ import annotations

from collections import deque
from contextlib import contextmanager
from datetime import datetime
from zoneinfo import ZoneInfo
import json
import os
from pathlib import Path
import time

import numpy as np

from vendor.guardian_gmo_stream import GMOStream


class CollisionInterrupted(Exception):
    def __init__(self, evidence):
        super().__init__('GMO_V2_ALARM')
        self.evidence = evidence


class PhysicalLimit(Exception):
    pass


class GMOv2Monitor:
    GOAL_PROXIMITY_M = 0.05

    def __init__(self, robot, out, calibration, *, passive=False, deadline=None,
                 stream_factory=GMOStream, interrupt_enabled=True):
        self.robot, self.out = robot, Path(out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.passive, self.deadline = passive, deadline
        self.interrupt_enabled = interrupt_enabled
        self.observed_events = []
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
        self.route_rotation_reference = None
        self.route_rotation_max_deg = 0.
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

    def has_motion_target(self):
        return self.current is not None and all(
            self.current.get(key) is not None for key in ('start', 'goal', 'original_goal'))

    def detector_enabled(self):
        return (not getattr(self,'agent_owns_control',False) and self.phase != 'RETREAT' and
                (self.passive or self.has_motion_target() and
                 not self.closing_gripper and not self.near_goal()))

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
        physical_horizon = int(self.robot._episode_step_budget.native_horizon)
        if getattr(self, 'agent_owns_control', False) or horizon != physical_horizon:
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
            residual = float(np.linalg.norm(goal-self.robot.get_cartesian(arm)))
            self.robot.last_motion_report = dict(status='reached' if residual < .012 else 'not_converged',
                start=start.tolist(), goal=goal.tolist(), residual=residual)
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
            unlocked = self.phase in ('RETREAT', 'COLLISION_ROUTE') and not getattr(self,'agent_owns_control',False)
            controller = robot.env.env.robots[0].controller if unlocked else None
            if unlocked:
                if self.route_rotation_reference is None:
                    self.route_rotation_reference=np.asarray(robot.get_tool_rotation('arm'),float).copy()
                    self.route_rotation_max_deg=0.
                prior_kp,prior_kd=controller.kp[3:6].copy(),controller.kd[3:6].copy()
                controller.kp[3:6]=0.
                controller.kd[3:6]=0.
            try:
                result = native_step(*args, **kw)
            finally:
                if unlocked:
                    controller.kp[3:6]=prior_kp
                    controller.kd[3:6]=prior_kd
            if unlocked and robot.sim_steps > before:
                rotation=np.asarray(robot.get_tool_rotation('arm'),float)
                relative=self.route_rotation_reference.T @ rotation
                angle=float(np.degrees(np.arccos(np.clip((np.trace(relative)-1.)/2.,-1.,1.))))
                self.route_rotation_max_deg=max(self.route_rotation_max_deg,angle)
            if robot.sim_steps > before:
                robot._collision_history.append(np.asarray(robot.get_cartesian('arm')).copy())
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
                    no_target_suppressed = not self.passive and not self.has_motion_target()
                    self.event('GMO_NO_MOTION_TARGET_SUPPRESSED' if no_target_suppressed else
                               'GMO_GRIPPER_CLOSE_SUPPRESSED' if grip_suppressed else
                               'GMO_GOAL_PROXIMITY_SUPPRESSED' if goal_suppressed else 'GMO_ALARM',
                               evidence=evidence, passive=self.passive,
                               goal_distance_m=distance)
                    if no_target_suppressed or grip_suppressed or goal_suppressed:
                        continue
                    if not getattr(self,'agent_owns_control',False) and not self.passive and self.phase != 'RETREAT':
                        self.last_alarm = dict(evidence)
                        if not self.interrupt_enabled:
                            self.observed_events.append(evidence)
                            self.event('GMO_OBSERVED_WITHOUT_INTERRUPT', event_id=evidence['event_id'])
                            continue
                        if robot.terminated:continue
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
        observed, self.observed_events = self.observed_events, []
        return dict(motion_report=dict(getattr(self.robot, 'last_motion_report', {})),
                    collision_event=event, collision_events=observed)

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
        self.geometry_valid = False
        self.awaiting_decision = False
        self.l3_started = False

    def start(self, evidence, signature):
        if getattr(self.monitor, 'agent_owns_control', False):
            raise ValueError('L3 owns control')
        mode = signature.get('payload_mode')
        if mode not in ('ATTACHED_ASSUMED', 'NEAR_EEF', 'TOOL_ONLY', 'FIXED_TOOL') or signature.get('geometry_valid') is not True:
            raise ValueError('valid collision geometry and explicit payload mode required')
        if mode == 'ATTACHED_ASSUMED' and not signature.get('payload_local_points'):
            raise ValueError('assumed payload geometry required')
        signature = dict(signature, holding=(bool(signature.get('holding')) if mode in ('NEAR_EEF', 'FIXED_TOOL')
                                              else mode == 'ATTACHED_ASSUMED'))
        if self.current is not None:
            raise ValueError('collision action transaction already active')
        if (evidence.get('event_id') != self.monitor.event_id
                or evidence != self.monitor.last_alarm):
            raise ValueError('stale or modified collision event')
        evidence = dict(self.monitor.last_alarm)
        if self.monitor.ceiling is None:
            raise ValueError('collision actions require a shared Bridge budget')
        self.current_event = evidence
        self.geometry_valid = True
        self.awaiting_decision = self.l3_started = False
        cls = self.factory or BridgeDetour
        self.current = cls(self, self.out/f"event_{evidence['event_id']:04d}", signature)
        return self.next()

    def next(self, geometry_valid=None, decision=None):
        if getattr(self.monitor, 'agent_owns_control', False):
            raise ValueError('L3 owns control')
        if self.current is None:
            raise ValueError('no active collision transaction')
        if self.awaiting_decision:
            if decision not in ('plan','resume_native'):
                raise ValueError('retreat_finished requires plan or resume_native')
            if decision=='plan' and os.environ.get('GD_LLM_FINAL_ENABLED','0')!='1':
                raise ValueError('collision planning requires L3 enabled')
        elif decision is not None:
            raise ValueError('collision decision is only valid after retreat_finished')
        if geometry_valid is not None:
            self.geometry_valid = self.geometry_valid and geometry_valid is True
        if not self.geometry_valid:
            self.cancel('PAYLOAD_GEOMETRY_INVALIDATED')
            return dict(status='failed', reason='PAYLOAD_GEOMETRY_INVALIDATED')
        if self.awaiting_decision:
            self.awaiting_decision=False
            if decision=='resume_native':
                reply=dict(status='resume_native',reason='L3_DISABLED',retreat=self.current.result['retreat'])
                self.current._sequence.close()
                self.current._sequence=None
                self.current.result.update(reply)
                self.current.event('RECOVERY_FINISH',status='resume_native',reason='L3_DISABLED')
                self.current.save()
                self.current=self.current_event=None
                self.geometry_valid=False
                self.monitor.phase='PROGRAM'
                return reply
            self.l3_started=True
            self.current.result['decision_layer']='L3_COLLISION'
            self.current.event('L3_COLLISION_AUTHORIZED',ceiling=self.monitor.ceiling)
        e = self.current_event
        reply = self.current.recover(e['original_goal'], e.get('rotation'), self.current.signature)
        if reply.get('reason')=='ENVIRONMENT_TERMINATED':
            reply=dict(reply,status='episode_ended')
            self.current.result.update(status='episode_ended',reason='ENVIRONMENT_TERMINATED')
            self.current.event('RECOVERY_FINISH',status='episode_ended',reason='ENVIRONMENT_TERMINATED')
            self.current.save()
        reply=dict(reply,collision_summary=dict(
            event_id=e['event_id'],original_goal=e['original_goal'],
            retreat=self.current.result.get('retreat'),
            attempts=[{k:a.get(k) for k in ('mode','attempt','status','reason','failure_stage','executed')}
                      for a in self.current.result.get('attempts',[])]))
        if reply.get('status')=='retreat_finished':
            self.awaiting_decision=True
        elif reply.get('status') != 'move_required':
            self.current = self.current_event = None
            self.geometry_valid = False
            self.monitor.phase = 'PROGRAM'
        return reply

    def cancel(self,reason='CALLER_ABORTED'):
        if self.current is not None:
            if self.current._sequence is not None:self.current._sequence.close()
            self.current.result.update(status='failed',reason=reason)
            self.current.event('RECOVERY_FINISH',status='failed',reason=reason)
            self.current.save()
        self.current = self.current_event = None
        self.geometry_valid = False
        self.awaiting_decision = self.l3_started = False
        if self.monitor.route_rotation_reference is not None:
            self.monitor.event('COLLISION_ROUTE_ROTATION',max_deviation_deg=self.monitor.route_rotation_max_deg,
                               scope='retreat_and_route')
            self.monitor.route_rotation_reference=None
        self.monitor.phase = 'PROGRAM'


from vendor.collision_runtime import CollisionRecovery
from vendor.collision_geometry import RouteRejected


class BridgeDetour(CollisionRecovery):
    def __init__(self, owner, out, signature):
        self.owner, self.signature = owner, signature
        e = owner.current_event
        super().__init__(owner.robot, out, config=owner.config,
            worker=owner.worker, trigger='force-on-stall', start_mode='waypoint',
            vla_endpoint=owner.vla_endpoint, deadline=owner.monitor.deadline,
            verification='off', planner='three-mode', geometry='instances-v2', staged=True,
            blocked_motion=dict(start=e['start'], goal=e['goal'],
                                command_id=e['command_id'], source=e['source']))
        from vendor.collision_scene_3d import SceneState
        self.scene_state = SceneState()
        self.generalized = True
        self.phase = 'HELD_TRANSPORT' if signature.get('holding') else 'FREE_APPROACH'
        self.recovery_enabled = True
        local = signature.get('payload_local_points')
        if signature.get('payload_mode') != 'FIXED_TOOL' and signature.get('holding') and local is not None:
            from vendor.collision_sensor_rig import tool_pose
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
        return self.owner.geometry_valid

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

    def terminal_fallback(self):
        self.result.update(status='agent_required', reason='COLLISION_MODES_EXHAUSTED', vla_triggered=False)
        self.event('AGENT_REQUESTED', reason='COLLISION_MODES_EXHAUSTED')
        self.save()
        return dict(status='agent_required', reason='COLLISION_MODES_EXHAUSTED')
