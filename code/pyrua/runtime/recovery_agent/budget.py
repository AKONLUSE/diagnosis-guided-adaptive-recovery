
from contextlib import contextmanager
import time
import numpy as np
from .errors import RecoveryFailed, RecoveryBudgetExceeded
from .target_matching import primitive_upper_steps


class AgentBudget:
    def __init__(self, legacy):
        self.legacy = legacy
        self.api = legacy.api
        self.horizon = legacy.horizon
        self.ceiling = None
        self.phase = 'native'
        self.start = None
        self.deadline = None

    def __getattr__(self, name):
        return getattr(self.api, name)

    @property
    def physical_stopped(self):
        return self.legacy.physical_stopped

    @physical_stopped.setter
    def physical_stopped(self, value):
        self.legacy.physical_stopped = bool(value)

    @property
    def closed_command(self):
        return self.legacy.closed_command

    @closed_command.setter
    def closed_command(self, value):
        self.legacy.closed_command = bool(value)

    def remaining(self):
        return self.legacy.remaining()

    def available_steps(self):
        end = self.horizon if self.ceiling is None else min(self.horizon, self.ceiling)
        return max(0, end-int(self.api.steps()))

    def budget_snapshot(self):
        now = int(self.api.steps())
        return dict(budget_phase=self.phase, native_horizon=self.horizon,
                    total_horizon=self.horizon, llm_budget=0, llm_extra_steps_used=0,
                    native_steps_used=now if self.start is None else self.start,
                    native_remaining_steps=self.remaining(), llm_start_step=self.start,
                    llm_phase_budget=0 if self.start is None else self.horizon-self.start,
                    llm_steps_used=0 if self.start is None else now-self.start,
                    llm_remaining_steps=0 if self.start is None else self.remaining(),
                    total_remaining_steps=self.remaining(), physical_steps=now)

    def enter_llm_phase(self):
        if self.phase == 'llm':
            return self.budget_snapshot()
        if self.physical_stopped or self.legacy.ceiling is not None:
            raise RecoveryFailed('Agent entry requires a live stream and unwound recovery contexts')
        if self.remaining() < 80:
            raise RecoveryBudgetExceeded('fewer than 80 shared steps remain')
        reply, _ = self.api._call('agent_enter_llm')
        snapshot = reply['physical_budget']
        if snapshot['physical_steps'] != int(self.api.steps()) or snapshot['total_horizon'] != self.horizon:
            raise RecoveryFailed('Agent client/coordinator budget mismatch')
        self.start = snapshot['physical_steps']
        self.deadline = reply['deadline']
        self.phase = 'llm'
        return self.budget_snapshot()

    def _check(self, op, seconds=0., reserve=0):
        if self.phase != 'llm' or self.physical_stopped or self.remaining() == 0:
            raise RecoveryFailed('Agent does not own a live physical stream')
        if self.deadline is not None and time.time() >= self.deadline:
            raise RecoveryFailed('Agent wall-clock limit reached')
        if primitive_upper_steps(op, seconds)+max(0, int(reserve)) > self.available_steps():
            raise RecoveryBudgetExceeded('action plus dynamic completion reserve exceeds shared remaining steps')

    @contextmanager
    def recovery(self, reserve=150, cap=400):
        old = self.ceiling
        end = min(self.horizon-int(reserve), int(self.api.steps())+int(cap))
        self.ceiling = end if old is None else min(end, old)
        try:
            yield
        finally:
            self.ceiling = old

    def move_checked(self, xyz, rotation=None, seconds=.6, arm=None, control=None):
        self._check('move', seconds)
        reply, _ = self.api._call('agent_checked_move', xyz=np.asarray(xyz).tolist(),
            rotation=None if rotation is None else np.asarray(rotation).tolist(),
            seconds=float(seconds), arm=arm or 'arm', control=control or {})
        report = reply['motion']
        if report['status'] in ('STREAM_NOT_ADVANCING', 'ENVIRONMENT_TERMINATED',
                                'SHARED_BUDGET_EXHAUSTED', 'WALL_TIMEOUT', 'AGENT_FINISHED'):
            self.physical_stopped = True
            raise RecoveryFailed(report['status'])
        return report

    def move(self, xyz, rotation=None, seconds=.6, arm=None):
        return float(self.move_checked(xyz, rotation, seconds, arm)['residual'])

    def grip(self, width_m, arm=None):
        self._check('grip')
        self.closed_command = width_m < .025
        return self._primitive(self.api.grip, width_m, arm=arm)

    def settle(self, seconds=.5):
        self._check('settle', seconds)
        return self._primitive(self.api.settle, seconds)

    def _primitive(self, function, *args, **kw):
        try:
            return function(*args, **kw)
        except RuntimeError as exc:
            if any(reason in str(exc) for reason in ('ENVIRONMENT_TERMINATED', 'SHARED_BUDGET_EXHAUSTED',
                                                     'WALL_TIMEOUT', 'AGENT_FINISHED')):
                self.physical_stopped = True
                raise RecoveryFailed(str(exc)) from exc
            raise

    def graspvla_bounded(self, text, hint_xyz=None, max_native_steps=260):
        limit = min(int(max_native_steps), self.available_steps()-150)
        if limit < 120:
            raise RecoveryBudgetExceeded('insufficient bounded grasp budget')
        reply, _ = self._primitive(self.api._call, 'graspvla', text=text, hint_xyz=hint_xyz, max_native_steps=limit)
        self.closed_command = bool(reply.get('gripper_command_closed', False))
        return reply
