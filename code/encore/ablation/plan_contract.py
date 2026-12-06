import json
import math


class PlanRejected(ValueError):
    pass


def number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise PlanRejected('finite numeric value required')
    return float(value)


def validate_plan(reply, scene):
    if not isinstance(reply, dict):
        raise PlanRejected('response must be a JSON object')
    decision = reply.get('decision', 'PLAN')
    if decision not in ('PLAN', 'REOBSERVE', 'STOP'):
        raise PlanRejected('unknown decision')
    plan = reply.get('plan', [])
    if not isinstance(plan, list) or len(plan) > 14:
        raise PlanRejected('plan must contain at most 14 actions')
    if decision == 'STOP' and plan:
        raise PlanRejected('STOP must not contain actions')
    if decision != 'STOP' and not plan:
        raise PlanRejected('empty action plan')
    known = scene['target']['status'] == 'OBSERVED'
    receiver = scene['receiver']['status'] == 'OBSERVED'
    previous = [number(v) for v in scene['eef']]
    lower, upper = scene['workspace']['lower'], scene['workspace']['upper']
    safe_height = scene['workspace']['transit_z']
    checked = []
    for item in plan:
        if not isinstance(item, dict):
            raise PlanRejected('action must be an object')
        action = item.get('action')
        if action == 'move':
            xyz = item.get('xyz')
            if not isinstance(xyz, list) or len(xyz) != 3:
                raise PlanRejected('move requires exactly three coordinates')
            xyz = [number(v) for v in xyz]
            if any(v < number(lo) or v > number(hi) for v, lo, hi in zip(xyz, lower, upper)):
                raise PlanRejected('move is outside the measured-scene envelope; no clipping')
            lateral = math.hypot(xyz[0]-previous[0], xyz[1]-previous[1])
            if (not known or not receiver) and lateral > .005:
                raise PlanRejected('unresolved identity/receiver permits vertical observation only')
            if lateral > .025 and min(previous[2], xyz[2]) < safe_height-.005:
                raise PlanRejected('lateral transition below observation-derived transit height')
            previous = xyz
            checked.append(dict(action=action, xyz=xyz))
        elif action == 'grip':
            width = number(item.get('width'))
            if not 0 <= width <= .08:
                raise PlanRejected('gripper width outside native range')
            if not known or not receiver:
                raise PlanRejected('identity/receiver unresolved: gripper changes are forbidden')
            checked.append(dict(action=action, width=width))
        elif action == 'settle':
            seconds = number(item.get('seconds', .2))
            if not 0 < seconds <= .5:
                raise PlanRejected('settle must be in (0,.5] seconds')
            checked.append(dict(action=action, seconds=seconds))
        elif action == 'observe':
            checked.append(dict(action='observe'))
        else:
            raise PlanRejected('unknown action')
    return dict(decision=decision, reason=str(reply.get('reason', ''))[:600], plan=checked)


def make_prompt(scene):
    return (
        'Plan a short continuation for a robot whose original program has returned. '
        'No benchmark success bit is available. Use only the measured scene below. '
        'Infer whether to reobserve, retry grasp, finish transport/release, or stop. '
        'Do not assume every case needs a new pick.\n'
        'All coordinates, including target, receiver, EEF and workspace, use the SAME '
        'world frame in meters. Respect the supplied bounds, not a fixed tabletop z.\n'
        'Return JSON {"decision":"PLAN|REOBSERVE|STOP","reason":"...","plan":[...]}. '
        'Actions: {"action":"move","xyz":[x,y,z]}, {"action":"grip","width":0.0|0.08}, '
        '{"action":"settle","seconds":0.2}, {"action":"observe"}. At most 14 actions. '
        'STOP uses an empty plan. No other tools or object identity guesses.\n'
        'If target or receiver is not OBSERVED, use only observe, short vertical upward '
        'moves at the current XY, or STOP. Never substitute a nearby object. '
        'Do not repeat more than one observe action without an actual state change.\n'
        'For a known target: open if necessary, rise before lateral motion, approach '
        'above it, descend, close, then lift vertically at least .06m before transport. '
        'A native calibrated grasp_hint, if present, preserves the original grasp offset '
        'and is preferable to an invented grasp center. Long horizontal moves must start '
        'and end at or above workspace.transit_z. Receiver height can differ from source '
        'support height. Place using the current measured receiver and verify detachment. '
        'Moves stop on excessive residual or unverified attachment. All physical actions '
        'share the original remaining budget.\n'
        'Scene:\n' + json.dumps(scene, allow_nan=False))
