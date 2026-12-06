
import functools
import json
import sys
import numpy as np
from .errors import RecoveryFailed, ControlTransferred
from .recovery_handoff import handoff_required


class AgentHandoff(ControlTransferred):
    pass


def request(g, reason):
    if (getattr(g, '_agent_started', False) or g.api.physical_stopped or g._budget_left() < 80):
        return False
    g._agent_reason = reason
    raise AgentHandoff(reason)


def collision_boundary(g, result):
    reason = result.get('reason')
    if result.get('status') == 'agent_required' or reason in ('HOLD_LOST', 'HOLD_UNCONFIRMED'):
        request(g, reason or 'COLLISION_MODES_EXHAUSTED')


def maybe_handoff(g, boundary):
    if handoff_required(enabled=True, already_called=getattr(g, '_agent_started', False),
        physical_stopped=g.api.physical_stopped, remaining=g._budget_left(),
        verified_hold=g._holding_evidence, fault_code=getattr(g._last_hold, 'code', None),
        release_code=getattr(g._last_release, 'code', None), attempts=g._recovery.attempts,
        stalled_moves=g._agent_stalls, recovery_boundary=boundary):
        request(g, 'RECOVERY_COMPLETED_WITH_UNRESOLVED_FAULT' if boundary else 'REPEATED_UNREACHED_NATIVE_MOTION')


def install(g):
    g._native_command_history = []
    g._agent_stalls = 0
    g._agent_reason = None
    clean = g._maybe_t0_early
    def recorded_clean():
        if g._t0_early is None:
            g._pose_clean_step = int(g.api.steps())
        return clean()
    g._maybe_t0_early = recorded_clean
    before_motion = None
    def observe_motion(result=None):
        nonlocal before_motion
        if g._origin != 'PROGRAM':
            return
        if result is None:
            before_motion = (int(g.api.steps()), np.asarray(g.api.eef()).copy())
        else:
            start, xyz = before_motion
            stalled = int(g.api.steps())>start and float(result)>.035 and np.linalg.norm(np.asarray(g.api.eef())-xyz)<.01
            g._agent_stalls = g._agent_stalls+1 if stalled else 0
    g._agent_motion_observer = observe_motion
    for name in ('move', 'grip'):
        original = getattr(g, name)
        @functools.wraps(original)
        def recorded(*args, _name=name, _original=original, **kw):
            if getattr(g, '_agent_started', False):
                raise ControlTransferred('Agent owns execution')
            native = g._origin == 'PROGRAM'
            entry = None
            if native:
                entry = dict(op=_name, start_step=int(g.api.steps()), eef_before=np.asarray(g.api.eef()).tolist())
                if _name == 'move':
                    rotation = kw.get('rotation', args[1] if len(args)>1 else None)
                    entry.update(xyz=np.asarray(args[0] if args else kw['xyz']).tolist(),
                        rotation=None if rotation is None else np.asarray(rotation).tolist(),
                        seconds=float(kw.get('seconds', args[2] if len(args)>2 else 2.)))
                else:
                    entry.update(width=float(args[0] if args else kw['width_m']),
                        gripper_before=g.api.gripper(), release_eef=entry['eef_before'],
                        rotation=np.asarray(g.api.tool_rotation()).tolist())
            try:
                result = _original(*args, **kw)
                if entry is not None and _name == 'move':
                    maybe_handoff(g, False)
                return result
            finally:
                if entry is not None:
                    active_error = sys.exc_info()[0] is not None
                    try:
                        entry.update(end_step=int(g.api.steps()), actual_eef=np.asarray(g.api.eef()).tolist(),
                            actual_rotation=np.asarray(g.api.tool_rotation()).tolist(), gripper=g.api.gripper())
                        g._native_command_history.append(entry)
                    except Exception:
                        if not active_error:
                            raise
        setattr(g, name, recorded)
    
    
    from contextlib import contextmanager
    transaction = g._recovery.transaction
    @contextmanager
    def after_transaction(*args, **kwargs):
        with transaction(*args, **kwargs):
            yield
        if not g._recovery.active:
            maybe_handoff(g, True)
    g._recovery.transaction = after_transaction


def run_agent(g):
    from .budget import AgentBudget
    from .encore_agent import run_agent as execute
    if getattr(g, '_agent_started', False) or g.api.physical_stopped or g._budget_left()<80:
        return 'recovery-stop: Agent unavailable physical stream or budget'
    
    ready, _ = g.api._call('agent_status')
    if not ready['can_enter']:
        return 'recovery-stop: '+ready['reason']
    adapter = AgentBudget(g.api)
    adapter.enter_llm_phase()
    g._agent_started = True
    g._control_transferred = True
    g._actions_enabled = False
    g.api = adapter
    g._budget_left = adapter.remaining
    g._log('[AGENT_HANDOFF] '+json.dumps(dict(reason=g._agent_reason or 'NATIVE_PROGRAM_END', **adapter.budget_snapshot())))
    try:
        execute(g)
    finally:
        active_error = sys.exc_info()[0] is not None
        result = getattr(g, '_agent_result', dict(reason='AGENT_INITIALIZATION_ERROR'))
        try:
            adapter.api._call('agent_finish', result=result)
        except Exception:
            if not active_error:
                raise
        g._origin = 'AGENT_DONE'
    return 'agent-finished'


def run_program(g, module):
    install(g)
    reason = None
    try:
        module.run(g)
    except AgentHandoff as exc:
        reason = str(exc)
    except ControlTransferred:
        
        return 'recovery-stop: legacy control transferred'
    except RecoveryFailed as exc:
        reason = str(exc)
        g._log('recovery stopped: '+reason)
    
    if g.api.physical_stopped:
        return 'recovery-stop: '+str(reason or 'physical stream stopped')
    if g._agent_reason is None:
        try:
            g.final_check()
        except AgentHandoff as exc:
            reason = str(exc)
        except RecoveryFailed as exc:
            reason = str(exc)
    return run_agent(g)
