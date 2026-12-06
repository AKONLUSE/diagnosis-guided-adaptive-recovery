from contextlib import contextmanager
from types import SimpleNamespace as NS

import numpy as np
import pytest

from collision_recovery import CollisionSkill, PLACEMENT_CONTACT
from diagnostic_core import Diagnosis, Region
from recovery_budget import BudgetApi
from recovery_handoff import OnlineRecoveryHandoff


class Api:
    _collision_enabled = True

    def __init__(self, *, remaining_motion=12, repeat=False, end=False, error=False):
        self.n = 100
        self.xyz = np.array([0., 0., .3])
        self.done = False
        self._last_collision_event = None
        self.calls = []
        self.moves = 0
        self.remaining_motion, self.repeat, self.end, self.error = remaining_motion, repeat, end, error

    def steps(self):return self.n
    def eef(self):return self.xyz.copy()

    def move(self, xyz, rotation=None, seconds=2., arm=None):
        self.moves += 1
        self.calls.append(('move', np.asarray(xyz).copy(), rotation, seconds, arm))
        if self.moves == 1:
            self.n += 6
            self._last_collision_event = event(self.n)
            return .08
        if self.error:raise RuntimeError('test service unavailable')
        self.n += self.remaining_motion
        self.xyz = np.asarray(xyz).copy()+[.03, 0, 0]
        self.done = self.end
        self._last_collision_event = event(self.n, 2) if self.repeat else None
        return .03

    def _call(self, op, **kw):
        self.calls.append((op, kw))
        if op == 'collision_budget':
            return dict(ceiling=min(850, self.n+kw.get('cap', 450))), []
        if op == 'collision_start':
            return dict(status='move_required', xyz=[.1, 0, .4], seconds=.5), []
        return {}, []


def event(step=106, number=1):
    return dict(event_id=number, detector='gmo-v2', native_step=step, score=2., threshold=1.,
                phase='closed', command_id=number, source='move', start=[0, 0, .3],
                goal=[.2, 0, .2], original_goal=[.2, 0, .2])


def setup(monkeypatch, codes=(PLACEMENT_CONTACT, PLACEMENT_CONTACT), **options):
    monkeypatch.setenv('GD_LLM_FINAL_ENABLED', '1')
    raw = Api(**options)
    g = NS(api=BudgetApi(raw, 1000, extra_horizon=400), _pose_open=False, _holding_evidence=True,
           _transport_phase=True, _goal=NS(current=Region([.2, 0], [.2, .2], .1, 'IN')),
           _last_hold=None, _pose_fit_at_close=object(), _actions_enabled=True,
           _online_handoff_reason=None, _llm_final_called=False)
    codes = iter(codes)
    g._measure_hold = lambda: NS(code=next(codes))
    g._diagnose = lambda *a, **kw: Diagnosis('GMO_COLLISION_ALARM', 1., 'RECOVER_COLLISION')
    events = []
    @contextmanager
    def transaction(*a, **kw):
        with g.api.recovery(cap=450):yield
    g._recovery = NS(FAULTS={'HOLD_LOST_AFTER_VERIFIED'}, transaction=transaction,
                     emit=lambda code, **kw: events.append(dict(code=code, **kw)))
    skill = CollisionSkill(g)
    g.api.collision_handler = skill.handle
    return g, skill, raw, events


def motion(**kw):
    return dict(operation='move', goal=np.array([.2, 0, .2]), rotation=None,
                arm='arm', remaining_steps=174, **kw)


def test_contact_preserves_evidence(monkeypatch):
    g, skill, raw, events = setup(monkeypatch, codes=[PLACEMENT_CONTACT])
    fit = g._pose_fit_at_close
    assert skill.geometry.placement_contact()
    assert g._holding_evidence and g._pose_fit_at_close is fit
    assert not events and not raw.calls


@pytest.mark.parametrize('rotation', [None, np.diag([-1., -1., 1.])])
def test_resume_returns_real_residual_and_preserves_executed_command(monkeypatch, rotation):
    g, skill, raw, events = setup(monkeypatch)
    fit = g._pose_fit_at_close
    assert g.api.move([.2, 0, .2], rotation=rotation, seconds=1.5, arm='right') == .03
    commands = [c for c in raw.calls if c[0] == 'move']
    assert len(commands) == 2 and commands[1][3:] == (.5, 'right')
    assert np.array_equal(commands[0][1], commands[1][1])
    assert (commands[1][2] is None if rotation is None else np.array_equal(commands[1][2], rotation))
    assert not any(c[0] in ('collision_start', 'collision_next', 'collision_clear_payload', 'grip') for c in raw.calls)
    assert g._holding_evidence and g._pose_fit_at_close is fit and g._online_handoff_reason is None
    assert not skill.active and g.api.ceiling is None
    resume = next(e for e in events if e['code'] == 'PLACEMENT_CONTACT_RESUME')
    assert resume['original_remaining_steps'] == (174 if rotation is None else 84)
    result = next(e for e in events if e['code'] == 'PLACEMENT_CONTACT_RESULT')
    assert result['status'] == 'placement_contact_continued' and result['consumed_native_steps'] == 12
    assert result['residual'] == .03


@pytest.mark.parametrize('options,reason', [({'repeat': True}, 'PLACEMENT_CONTACT_REPEATED_ALARM'),
                                         ({'error': True}, 'PLACEMENT_CONTACT_SERVICE_ERROR')])
def test_resume_failure_unwinds_before_handoff(monkeypatch, options, reason):
    g, skill, raw, events = setup(monkeypatch, **options)
    with pytest.raises(OnlineRecoveryHandoff):g.api.move([.2, 0, .2])
    assert raw.moves == 2 and g._online_handoff_reason == 'COLLISION_'+reason
    assert g.api.ceiling is None and not skill.active and not skill._placement_resuming
    assert not any(c[0] == 'collision_clear_payload' for c in raw.calls)


def test_one_attempt_per_original_command(monkeypatch):
    g, skill, raw, events = setup(monkeypatch, codes=[PLACEMENT_CONTACT, PLACEMENT_CONTACT, PLACEMENT_CONTACT])
    raw.moves = 1
    command = motion()
    assert skill.recover(event(), command)['status'] == 'placement_contact_continued'
    assert skill.recover(event(), command)['reason'] == 'PLACEMENT_CONTACT_RESUME_ALREADY_USED'
    assert raw.moves == 2


@pytest.mark.parametrize('kind', ['path', 'drag', 'missing', 'command_budget', 'transaction_budget',
                                 'never_held', 'not_transport', 'missing_region', 'bad_region'])
def test_ineligible_contact_does_not_move_or_clear_template(monkeypatch, kind):
    g, skill, raw, events = setup(monkeypatch, codes=[PLACEMENT_CONTACT])
    command = motion()
    if kind in ('path', 'drag'):command['operation'] = 'move_path' if kind == 'path' else 'drag'
    if kind == 'missing':command = None
    if kind == 'command_budget':command['remaining_steps'] = 59
    if kind == 'transaction_budget':raw.n = 800
    if kind == 'never_held':g._holding_evidence = False
    if kind == 'not_transport':g._transport_phase = False
    if kind == 'missing_region':g._goal.current = None
    if kind == 'bad_region':g._goal.current = Region([.2, 0], [.2, .2], float('nan'), 'IN')
    result = skill.recover(event(), command)
    assert result['status'] == 'failed' and result['reason'].startswith('PLACEMENT_CONTACT_')
    assert raw.moves == 0 and not any(c[0] == 'collision_clear_payload' for c in raw.calls)
    assert not skill.active and g.api.ceiling is None


@pytest.mark.parametrize('after', ['HOLD_LOST_AFTER_VERIFIED', 'HOLD_UNOBSERVABLE'])
def test_resume_leaves_next_hold_check_to_original_guardian(monkeypatch, after):
    codes = [PLACEMENT_CONTACT, after, after]
    g, skill, raw, events = setup(monkeypatch, codes=codes)
    regrasp = []
    def recover(verdict, **kw):
        assert not skill.active and g.api.ceiling is None
        regrasp.append(verdict.code)
        return False
    g._recovery.recover = recover
    assert g.api.move([.2, 0, .2]) == .03
    assert not regrasp and g._online_handoff_reason is None
    assert not skill.active and g.api.ceiling is None and g._holding_evidence
    assert g._measure_hold().code == after
    assert not any(c[0] == 'collision_clear_payload' for c in raw.calls)


def test_episode_end_during_resume_does_not_observe_or_handoff(monkeypatch):
    g, skill, raw, events = setup(monkeypatch, codes=[PLACEMENT_CONTACT], end=True)
    assert g.api.move([.2, 0, .2]) == .03
    assert raw.done and g._online_handoff_reason is None and g.api.ceiling is None


def test_contact_during_detour_cancels_iterator_before_resume(monkeypatch):
    g, skill, raw, events = setup(monkeypatch, codes=['HOLD_VERIFIED', PLACEMENT_CONTACT, PLACEMENT_CONTACT])
    skill.geometry.signature = lambda: dict(payload_mode='ATTACHED_ASSUMED')
    assert g.api.move([.2, 0, .2]) == .03
    ops = [c[0] for c in raw.calls]
    assert raw.moves == 3
    assert ops.index('collision_start') < ops.index('collision_cancel') < max(i for i, op in enumerate(ops) if op == 'move')
    assert 'collision_next' not in ops and 'collision_clear_payload' not in ops


def test_collision_off_never_enters_contact_adapter(monkeypatch):
    g, skill, raw, events = setup(monkeypatch, codes=[])
    g.api.collision_enabled = False
    assert g.api.move([.2, 0, .2]) == .08
    assert raw.moves == 1 and not events
