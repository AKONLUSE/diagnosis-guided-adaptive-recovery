
import base64
import io
import json
from pathlib import Path
import time
from types import SimpleNamespace
import numpy as np
from .configuration import deadline_scope
from .errors import AgentPhysicalStop


class Coordinator:
    def __init__(self, robot, horizon, folder, deadline):
        self.robot = robot
        self.horizon = int(horizon)
        self.folder = Path(folder)
        self.deadline = deadline
        self.owner = 'BRIDGE'
        self.start = None
        self.calls = 0
        self.segments = 0
        self.state = {}
        self.service_errors = []
        self._original_step = None

    def service_error(self, service, error_type):
        entry = dict(service=service, error_type=error_type, physical_steps=int(self.robot.sim_steps))
        self.service_errors.append(entry)
        self.event('AGENT_SERVICE_ERROR', service=service, error_type=error_type)

    def unavailable(self):
        if self.owner == 'DONE':
            return 'AGENT_FINISHED'
        if self.robot.terminated:
            return 'ENVIRONMENT_TERMINATED'
        if int(self.robot.sim_steps) >= self.horizon:
            return 'SHARED_BUDGET_EXHAUSTED'
        if time.time() >= self.deadline:
            return 'WALL_TIMEOUT'
        if self.owner == 'BRIDGE' and self.horizon-int(self.robot.sim_steps)<80:
            return 'INSUFFICIENT_AGENT_BUDGET'
        return None

    def snapshot(self):
        now = int(self.robot.sim_steps)
        return dict(owner=self.owner, total_horizon=self.horizon, physical_steps=now,
                    total_remaining_steps=max(0, self.horizon-now), llm_budget=0,
                    llm_start_step=self.start, llm_steps_used=0 if self.start is None else now-self.start)

    def event(self, name, **values):
        self.folder.mkdir(parents=True, exist_ok=True)
        with (self.folder/'agent_lifecycle.jsonl').open('a') as f:
            f.write(json.dumps(dict(event=name, wall_time_s=time.time(), monotonic_s=time.monotonic(),
                                   **self.snapshot(), **values), allow_nan=False)+'\n')

    def enter(self):
        if self.owner == 'AGENT':
            return dict(physical_budget=self.snapshot(), deadline=self.deadline)
        reason = self.unavailable()
        if reason:
            raise AgentPhysicalStop(reason)
        monitors = []
        for name in ('_bridge_collision', '_bridge_motion'):
            monitor = getattr(self.robot, name, None)
            if monitor is not None and monitor not in monitors:
                monitors.append(monitor)
        if any(m.budget_stack for m in monitors):
            raise ValueError('old recovery transaction is still active')
        actions = getattr(self.robot, '_bridge_collision_actions', None)
        if actions is not None:
            actions.cancel('AGENT_HANDOFF')
        for monitor in monitors:
            monitor.agent_owns_control = True
            monitor.last_alarm = monitor.last_event = None
            monitor.stream.pop()
            monitor.phase = 'AGENT'
        self.start = int(self.robot.sim_steps)
        self.owner = 'AGENT'
        
        self._original_step = self.robot._step_env
        def step(*args, **kwargs):
            reason = self.unavailable()
            if reason:
                raise AgentPhysicalStop(reason)
            return self._original_step(*args, **kwargs)
        self.robot._step_env = step
        self.event('AGENT_ENTER')
        return dict(physical_budget=self.snapshot(), deadline=self.deadline)

    def dispatch(self, req):
        op = req['op']
        if op == 'agent_status':
            reason = self.unavailable()
            return dict(can_enter=self.owner=='BRIDGE' and reason is None, reason=reason or self.owner), []
        if op == 'agent_enter_llm':
            return self.enter(), []
        if op == 'agent_finish':
            if self.owner == 'AGENT':
                self.owner = 'DONE'
                from .skill_runtime import json_record
                result = json_record(req.get('result', {}))
                result['service_errors'] = self.service_errors
                reason = result.get('reason')
                result['execution_status'] = ('infrastructure_error' if self.service_errors and reason not in
                    ('GEOMETRY_CONSISTENT_STOP',) else 'agent_error' if reason in
                    ('AGENT_ERROR','AGENT_INITIALIZATION_ERROR') else 'agent_finished')
                self.event('AGENT_END', result=result)
                (self.folder/'agent_result.json').write_text(json.dumps(result, indent=2))
            elif self.owner != 'DONE':
                raise ValueError('Agent has not taken control')
            return dict(physical_budget=self.snapshot()), []
        if self.owner != 'AGENT':
            raise ValueError('Agent does not own this episode')
        with deadline_scope(self.deadline):
            if op == 'agent_feedback':
                from .skill_runtime import json_record
                if self.calls < 1:
                    raise ValueError('no active model round')
                (self.folder/('agent_round_%02d'%self.calls)/'execution.json').write_text(
                    json.dumps(json_record(req['feedback']), indent=2, allow_nan=False))
                return dict(recorded=True), []
            reason = self.unavailable()
            if reason:
                if op == 'agent_plan':
                    return dict(planning=dict(call_attempted=False, native_stream_stopped=True)), []
                raise AgentPhysicalStop(reason)
            if op == 'agent_plan':
                from .agent_contract import MAX_ROUNDS
                from .agent_rpc import request_agent
                if self.calls >= MAX_ROUNDS:
                    raise ValueError('Agent model round limit reached')
                self.calls += 1
                result = request_agent(self.robot, req, self.state, self.folder/('agent_round_%02d'%self.calls))
                if not result.get('http_ok'):
                    self.service_error('model', result.get('error_type','MODEL_UNAVAILABLE'))
                return dict(planning=result), []
            if op in ('agent_segment', 'agent_segment_reference'):
                from .agent_perception import segment, segment_frame
                if self.segments >= 160:
                    raise ValueError('Agent segmentation limit reached')
                self.segments += 1
                out = self.folder/('segment_call_%03d'%self.segments)
                try:
                    if op == 'agent_segment':
                        data, arrays = segment(self.robot, req['query'], req.get('camera','cam_high'), out, point_uv=req.get('point_uv'))
                    else:
                        with np.load(io.BytesIO(base64.b64decode(req['frame_npz_b64'])), allow_pickle=False) as stored:
                            frame = SimpleNamespace(**{k:stored[k] for k in ('rgb','depth','intrinsics','t_base_cam')})
                        data, arrays = segment_frame(frame, req['query'], 'cam_high', req['reference_step'], out, point_uv=req.get('point_uv'))
                except Exception as exc:
                    self.service_error('segmentation',type(exc).__name__)
                    raise
                return dict(segmentation=data), arrays
            if op == 'agent_checked_move':
                from .checked_motion import checked_move
                report = checked_move(self.robot, req['xyz'], req.get('rotation'), req.get('seconds',.6),
                                      req.get('arm','arm'), req.get('control'))
                return dict(motion=report), []
            raise ValueError('unknown Agent operation')
