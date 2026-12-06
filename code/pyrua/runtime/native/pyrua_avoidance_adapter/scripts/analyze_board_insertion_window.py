

from collections import Counter
import argparse
import json
from pathlib import Path
import sys
import numpy as np

WORK = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(WORK), str(WORK.parent/'rpent'), str(WORK.parent/'vendor')]
from collision_guardian.common import read_json, write_json
from collision_guardian.native import NativeConfig, NativeRobot
from collision_guardian.board_state_trigger import StateTrigger
from collision_guardian.vendor.encore.tools.floating_board_scenarios import GeometryValidator
from collision_guardian.vendor.encore.tools.floating_board_detours import NativeDetourValidator


def analyze(case, out):
    scene = read_json(case/'scene.json')
    states = {r['step']: r for r in map(json.loads, (case/'evidence/object_steps.jsonl').read_text().splitlines())}
    trace = list(map(json.loads, (case/'evidence/reference_steps.jsonl').read_text().splitlines()))
    gate = StateTrigger(scene)
    decisions = {k: gate.observe(v) for k, v in states.items()}
    robot = NativeRobot(NativeConfig.load(case/'config.json'), headless=True)
    checks = []
    try:
        snapshot = read_json(scene['source']['snapshot'])
        sim = robot.env.env.sim
        sim.model.body_pos[:] = snapshot['body_pos']
        sim.model.body_quat[:] = snapshot['body_quat']
        v = GeometryValidator(robot)
        v.resize(scene['board_size_m'])
        with np.load(case/'evidence/private_reference_states.npz', allow_pickle=False) as arrays:
            native = NativeDetourValidator(robot, v, arrays, trace, {})
            for i, row in enumerate(trace):
                native.prepare(i, scene['center'], scene['quat_wxyz'])
                if np.max(np.abs(sim.data.qpos-arrays['qpos'][row['state_index']])) > 1e-12:
                    raise RuntimeError('QPOS_MISMATCH')
                step = row['sim_steps']
                actual = states[step]
                decision = decisions[step]
                hits = v.overlaps(clearance=.01)
                held = actual['hold_gt'].get('confirmed') and scene['payload'] in actual['hold_gt']['bodies']
                position = np.asarray(actual['object_poses'][scene['payload']])[:3, 3]
                lift = float(position[2]-scene['activation_policy']['initial_payload_z_m'])
                signed = float((position-scene['center'])@np.asarray(scene['rotation'])[:, 1])
                checks.append(dict(step=step, target_held=bool(held), lift_m=lift,
                    signed_board_distance_m=signed, legacy_decision=decision,
                    clear=not hits, overlaps=hits))
    finally:
        robot.shutdown()
    safe = [r for r in checks if r['target_held'] and r['clear'] and -.30 <= r['signed_board_distance_m'] < -.015]
    value = dict(scope='offline exact-qpos geometry, no counterfactual task-success claim',
        scene=str(case/'scene.json'), fixed_center=scene['center'], fixed_size=scene['board_size_m'],
        earliest_safe_held=safe[0] if safe else None,
        safe_held_steps=[r['step'] for r in safe],
        first_held=[r for r in checks if r['target_held']][:12], checks=checks)
    write_json(out, value)
    print(json.dumps(dict(case=case.name, earliest_safe_held=value['earliest_safe_held'],
                          safe_held_steps=value['safe_held_steps']), ensure_ascii=False))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description='Reconstruct all fixed-board clearances from saved native episode states.')
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    for task in (0, 2):
        analyze(a.source/'cases'/f'task{task:02d}', a.out/f'task{task:02d}.json')
