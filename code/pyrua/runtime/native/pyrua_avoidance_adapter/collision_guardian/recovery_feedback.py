
import json
import math
import re

from .holding import HOLDING, UNKNOWN


RECOVERY_RESULTS = {
    'GRASP_REPLAY_RESULT', 'GEOMETRY_GRASP_RESULT', 'REGRASP_RESULT', 'RESUME_MOVE',
    'LOCAL_REGRASP_CHAIN_EXHAUSTED', 'REPLACE_BEGIN', 'REPLACE_RELEASED',
    'REPLACE_BUDGET_EXHAUSTED', 'REPLACE_NO_FRESH_ANCHOR', 'GUARDIAN_ERROR',
}
UNRESOLVED = {'HOLD_UNOBSERVABLE', 'PLACEMENT_UNOBSERVABLE'}
HOLD_INVALIDATED = {
    *UNRESOLVED, 'EMPTY_GRASP', 'HOLD_LOST_AFTER_VERIFIED', 'OBJECT_SLIPPED',
    'GRASP_CONTACT_LOST', 'TARGET_IDENTITY_DRIFT', 'CONTACT_WITHOUT_LIFT',
}
KEEP_GRIP = (
    'Keep the current gripper command while attachment is unresolved. '
    'Regrasp only after verifying the target is free. Release only at a verified placement.'
)


_ATTEMPT_EVENTS = {
    'INITIAL_HOLD_UNCONFIRMED': ('native_hold_check', 'unconfirmed'),
    'INITIAL_HOLD_VERIFIED_BY_POSE': ('native_hold_check', 'verified'),
    'GRASP_REPLAY_SKIPPED': ('L1_grasp_replay', 'skipped'),
    'GRASP_REPLAY_RESULT': ('L1_grasp_replay', None),
    'GEOMETRY_GRASP_RESULT': ('L2_geometry_grasp', None),
    'REGRASP_RESULT': ('native_regrasp', None),
    'RESUME_MOVE': ('resume_original_move', None),
    'LOCAL_GRASP_RESTART_BLOCKED': ('local_regrasp', 'blocked'),
    'REGRASP_BUDGET_EXHAUSTED': ('local_regrasp', 'budget_exhausted'),
    'LOCAL_REGRASP_CHAIN_EXHAUSTED': ('local_recovery_chain', 'exhausted'),
    'REPLACE_RELEASED': ('placement_retry', 'released_for_verification'),
    'REPLACE_BUDGET_EXHAUSTED': ('placement_retry', 'budget_exhausted'),
    'REPLACE_NO_FRESH_ANCHOR': ('placement_retry', 'skipped'),
    'GUARDIAN_ERROR': ('local_recovery', 'error'),
}


def _reason_code(value):
    if isinstance(value, str) and re.fullmatch(r'[A-Z][A-Z0-9_]{0,63}', value):
        return value
    return None


def recovery_record(tool, native_step, events, native_result, *, collision_event=None):
    
    attempts = []

    def append(stage, result, reason=None):
        row = dict(stage=stage, result=result)
        code = _reason_code(reason)
        if code is not None:
            row['reason'] = code
        attempts.append(row)
        return row

    collision = ((native_result.get('bridge_handoff') or {}).get('recovery_outcome')
                 or native_result.get('bridge_recovery') or native_result.get('avoidance'))
    if collision_event is not None and not collision:
        collision = collision_event.get('result', collision_event)
    if collision:
        status = {'recovered': 'succeeded', 'failed': 'failed', 'interrupted': 'interrupted',
                  'stopped': 'stopped', 'episode_ended': 'episode_ended'}.get(
                      collision.get('status'), 'declined')
        row = append('collision_recovery', status, collision.get('reason'))
        method = collision.get('recovered_by')
        if isinstance(method, str) and re.fullmatch(r'[a-z][a-z0-9_]{0,31}', method):
            row['method'] = method

    for event in events:
        code = event.get('code')
        stage, status = _ATTEMPT_EVENTS.get(code, (None, None))
        if stage is None:
            continue
        if status is None:
            success = event.get('success')
            status = 'succeeded' if success is True else 'failed' if success is False else 'unconfirmed'
        reason = event.get('reason') or code
        append(stage, status, reason)

    trigger = 'COLLISION_DETECTED' if collision else next(
        (e['reason'] for e in events if e.get('code') in ('REGRASP_BEGIN', 'REPLACE_BEGIN')
         and _reason_code(e.get('reason'))), None)
    if trigger is None:
        trigger = next((_reason_code(e.get('diag')) for e in events
            if e.get('code') == 'DIAGNOSIS' and _reason_code(e.get('diag'))
            and e['diag'] not in ('HOLD_VERIFIED', 'RELEASE_VERIFIED')), None)
    if trigger is None and tool == 'pi0_pick' and native_result.get('success') is False:
        trigger = 'NATIVE_PICK_REPORTED_FAILURE'
    return dict(tool=tool, native_step=native_step, trigger=trigger,
                historical=True, attempts=attempts[-6:], earlier_entries=max(0, len(attempts)-6))


def xyz(value):
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            return None
    if (isinstance(value, (list, tuple)) and len(value) == 3
            and all(isinstance(v, (int, float)) and math.isfinite(v) for v in value)):
        return list(value)
    return None


def _public_grip(legacy):
    try:
        return legacy.prim.env._client.call('env.terminal_agent',
            kwargs={'op': 'public'}, timeout_s=30)['data']
    except (AttributeError, KeyError, OSError, RuntimeError, ValueError):
        return {}


def _current_hold(legacy, events, public):
    step = public.get('steps')
    if (not legacy.hold_verified or public.get('closed_command') is not True
            or not isinstance(step, int)):
        return None
    for event in reversed(events):
        code = event['code']
        if (event.get('diag') in HOLD_INVALIDATED or code in (
                'LOCAL_REGRASP_CHAIN_EXHAUSTED', 'REPLACE_RELEASED', 'GUARDIAN_ERROR')):
            return None
        if code == 'LOCAL_TARGET_REFERENCE_UPDATED' or (
                event.get('point') == 'after_move_pose_hold' and event.get('diag') == 'HOLD_VERIFIED'):
            close_step = event.get('close_step')
            if (event.get('native_step') == step and isinstance(close_step, int)
                    and 0 <= close_step <= step and xyz(event.get('center')) is not None):
                return event
            return None
    return None


def complete_result(legacy, name, parameters, native_result, events):
    
    result = {k: v for k, v in native_result.items() if k != 'guardian_events'}
    if events:
        result['guardian_events'] = events[-6:]
    if legacy.terminated():
        return result

    ticket = native_result.get('bridge_handoff')
    outcome = next((e for e in reversed(events) if e['code'] in RECOVERY_RESULTS), None)
    diagnosis = next((e for e in reversed(events) if e['code'] == 'DIAGNOSIS'), {})
    failed_pick = name == 'pi0_pick' and native_result.get('success') is False
    unresolved = name != 'pi0_doubled' and diagnosis.get('diag') in UNRESOLVED
    if not (ticket or outcome or failed_pick or unresolved):
        return result

    public = _public_grip(legacy)
    held = _current_hold(legacy, events, public)
    gap = legacy.gap()
    holding = dict(status=HOLDING if held else UNKNOWN, confirmed=bool(held),
                   native_step=public.get('steps'),
                   closed_command=public.get('closed_command'),
                   finger_gap_m=gap if gap is not None and math.isfinite(gap) else None,
                   expected_target_held=True if held else None,
                   reason='HOLD_VERIFIED_BY_LOCAL_OBSERVATION' if held else 'HOLD_REOBSERVATION_REQUIRED')
    if held:
        holding['close_step'] = held['close_step']

    recovered = bool(held and name == 'pi0_pick')
    phase = {'pi0_pick': 'pick', 'move_to': 'transport', 'move_pose': 'transport',
             'release': 'placement', 'set_gripper': 'placement'}.get(name, 'continue')
    if phase == 'transport':
        goal = xyz(parameters.get('xyz'))
        actual = xyz(legacy.eef())
        result['final_eef_pos'] = actual
        result.pop('final_pitch', None)
        result.pop('final_yaw', None)
        residual = math.dist(actual, goal) if actual is not None and goal is not None else None
        result['final_dist_m'] = residual
        
        
        recovered = (bool(held) and outcome is not None and outcome['code'] == 'RESUME_MOVE'
                     and outcome.get('success') is True and residual is not None
                     and name == 'move_to' and parameters.get('target_yaw') is None
                     and residual <= float(parameters.get('tol', .012)))
    if name in ('pi0_pick', 'release'):
        result['final_gripper_opening'] = holding['finger_gap_m']

    result['recovery_record'] = recovery_record(name, public.get('steps'), events, native_result)
    status = 'recovered' if recovered else 'reobserve_required'
    instruction = (
        'The target is verified held. Continue transport or placement from the current '
        'observations. Use gripper=1.0 while carrying. Localize the receiver on the current '
        'step if its pose is unknown, and release at a verified placement.'
        if recovered else
        'Inspect the current driver state and camera views before any further action. '
        'Localize unresolved objects with segment or back_project on this same step. ' + KEEP_GRIP
    )
    result.update(status=status, success=recovered, task_completed=False,
                  physical_holding=holding, requires_main_planner_replan=True)
    result['local_recovery'] = dict(status=status, phase=phase, native_step=public.get('steps'),
        reobserve_required=not recovered, holding=holding, next_step=instruction)
    if held:
        verified_action = next((e['code'] for e in reversed(events)
            if e['code'] == 'INITIAL_HOLD_VERIFIED_BY_POSE' or (
                e['code'] in ('GRASP_REPLAY_RESULT', 'GEOMETRY_GRASP_RESULT')
                and e.get('success') is True)), held['code'])
        result['local_recovery'].update(target_description=legacy._seg_prompt(),
            target_center_world=held['center'], verified_action=verified_action)
    if recovered:
        
        for key in ('diagnostics', 'error', 'reason', 'interruption_reason', 'avoidance',
                    'peak_lift_m', 'min_gripper_opening'):
            result.pop(key, None)
        result['guardian_events'] = [held]
    if ticket:
        result['bridge_handoff'] = {key: ticket[key] for key in (
            'ticket_id', 'destination', 'original_instruction', 'vla_cancelled',
            'old_chunk_discarded') if key in ticket}
        result['bridge_handoff']['next_step'] = instruction
        result.pop('interruption_reason', None)
    if 'bridge_recovery' in result and (recovered or ticket):
        result['bridge_recovery'] = dict(status=status,
            vla_resumed=False if ticket else bool(native_result['bridge_recovery'].get('vla_resumed')),
            returned_to_planner=True, requires_main_planner_replan=True)
    return result
