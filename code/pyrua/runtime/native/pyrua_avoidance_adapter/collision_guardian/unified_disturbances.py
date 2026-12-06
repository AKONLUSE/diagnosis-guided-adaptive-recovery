
from __future__ import annotations

import importlib.util
import os
from pathlib import Path

import numpy as np

from .common import read_json, write_json
from .gt_state import goal_entities
from . import encore_extra


KINDS = ('collision', 'target_xy_offset', 'target_tipover', 'grasp_slip',
         'retrieve', 'receptacle_relocate_12', *encore_extra.KINDS)


def task_binding(parsed, kind, seed=700, *, suite=None, task=None, bddl_file=None):
    if kind in encore_extra.KINDS:
        return encore_extra.task_binding(parsed, kind, seed, suite, task, bddl_file)
    if kind not in KINDS:
        raise ValueError('UNKNOWN_UNIFIED_DISTURBANCE')
    objects = sorted({name for values in parsed.get('objects', {}).values() for name in values})
    goal = parsed.get('goal_state', [])

    def resolve(role):
        refs = goal_entities(goal, role)
        return [name for name in objects if any(ref == name or ref.startswith(name + '_') for ref in refs)]

    targets, receivers = resolve('source'), resolve('destination')
    target = targets[0] if len(targets) == 1 else None
    receiver = receivers[0] if len(receivers) == 1 else None
    reason = None
    if kind != 'collision' and target is None:
        reason = 'NO_UNIQUE_MOVABLE_TASK_TARGET'
    if kind == 'receptacle_relocate_12' and receiver is None:
        reason = 'NO_UNIQUE_MOVABLE_TASK_RECEPTACLE'
    return dict(kind=kind, seed=int(seed), target=target, receiver=receiver,
                applicable=reason is None, reason=reason, trigger='approach',
                target_filter=True, receiver_eef_clearance_m=.06)


def exposure(out, config):
    
    out = Path(out)
    if config['kind'] in encore_extra.KINDS:
        path = out/'encore_extra_summary.json'
        record = read_json(path) if path.exists() else {}
        return dict(record, fired=bool(record.get('applied')))
    if config['kind'] == 'collision':
        summary = read_json(out / 'live_step_summary.json') if (out / 'live_step_summary.json').exists() else {}
        removal = summary.get('removal') or {}
        return dict(fired=bool(summary.get('placed')), realized=summary.get('status') == 'ACTUAL_BLOCK_VERIFIED',
                    removed=bool(summary.get('removed_after_crossing')),
                    removal_step=removal.get('native_step'), passage_kind=removal.get('passage_kind'),
                    reason=summary.get('status'))
    import json
    log = out / 'disturbance.jsonl'
    rows = [json.loads(line) for line in log.open() if line.strip()] if log.exists() else []
    actual = 'ext_trigger' if config['kind'] == 'receptacle_relocate_12' else config['kind']
    fired = [row for row in rows if row.get('event') == actual]
    realized = bool(fired)
    if config['kind'] == 'receptacle_relocate_12':
        realized = any(row.get('event') == 'ext_move_end' and row.get('realized') is True for row in rows)
    skipped = [row for row in rows if 'skipped' in str(row.get('event', '')) or 'error' in str(row.get('event', ''))]
    return dict(fired=bool(fired), realized=realized,
                first_step=fired[0].get('step') if fired else None,
                reason=skipped[-1].get('reason', skipped[-1].get('event')) if skipped else None,
                injected_objects=sorted({row.get('obj', row.get('held', '')) for row in fired}))


def install(robot, config, out):
    if config['kind'] in encore_extra.KINDS:
        return encore_extra.install(robot, config, out)
    if config['kind'] == 'collision':
        return None
    if not config.get('applicable'):
        raise ValueError('UNIFIED_DISTURBANCE_NOT_APPLICABLE')
    out = Path(out)
    
    for key in list(os.environ):
        if key.startswith('DISTURB_'):
            os.environ.pop(key)
    os.environ.update(DISTURB_KIND=config['kind'], DISTURB_SEED=str(config['seed']),
                      DISTURB_TARGET=config['target'], DISTURB_RECEPTACLE=config.get('receiver') or '',
                      DISTURB_TRIGGER=config.get('trigger', 'approach'),
                      DISTURB_REC_EEF_MIN=str(config.get('receiver_eef_clearance_m', .06)),
                      DISTURB_OUT=str(out))
    path = Path(__file__).parents[1] / 'reference/pyrua/disturb_rpent.py'
    spec = importlib.util.spec_from_file_location('_unified_legacy_disturbance', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    injector = module.RpentDisturbance(robot.env)
    if not injector.target_name:
        raise ValueError('UNIFIED_TARGET_NOT_FREE_IN_NATIVE_MODEL')
    if config['kind'] == 'receptacle_relocate_12' and not injector.rec_name:
        raise ValueError('UNIFIED_RECEPTACLE_NOT_FREE_IN_NATIVE_MODEL')
    original_held = injector.held_object
    def task_held(obs):
        held = original_held(obs)
        return held if held and held[0] == injector.target_name else None
    injector.held_object = task_held
    previous = getattr(robot, 'after_physics', None)
    target_adr = injector.objs[injector.target_name]['adr']

    def after_physics(obs):
        if previous is not None:
            previous(obs)
        before = np.asarray(robot.env.env.sim.data.qpos).copy()
        injector.on_step(robot.obs)
        after = np.asarray(robot.env.env.sim.data.qpos)
        if not np.array_equal(before, after):
            if config['kind'] != 'receptacle_relocate_12':
                import json
                q0, q1 = before[target_adr:target_adr + 7], after[target_adr:target_adr + 7]
                if np.array_equal(q0, q1):
                    raise RuntimeError('DISTURBANCE_CHANGED_UNBOUND_POSE')
                with (out / 'disturbance_pose_audit.jsonl').open('a') as log:
                    log.write(json.dumps(dict(step=int(robot.sim_steps), kind=config['kind'],
                        position_delta_m=(q1[:3] - q0[:3]).tolist(),
                        rotation_deg=float(np.degrees(2 * np.arccos(np.clip(abs(np.dot(q0[3:], q1[3:])), 0., 1.)))))) + '\n')
            
            robot.obs = robot.env.env._get_observations(force_update=True)

    robot.after_physics = after_physics
    write_json(out / 'unified_disturbance_binding.json', dict(config, resolved_target=injector.target_name,
                resolved_receptacle=injector.rec_name, boundary='after_native_physics_before_success_check'))
    return injector
