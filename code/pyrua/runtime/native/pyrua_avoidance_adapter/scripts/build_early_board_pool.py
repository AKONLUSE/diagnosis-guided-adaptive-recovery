






import argparse
import copy
import json
from pathlib import Path
import sys
import numpy as np

WORK = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(WORK), str(WORK.parent/'rpent'), str(WORK.parent/'vendor')]
from collision_guardian.common import read_json, write_json, digest
from collision_guardian.board_state_trigger import StateTrigger, early_policy_for
from collision_guardian.board_activation_pool import POOL_POLICY, lateral_candidates, checked_candidates
from collision_guardian.object_trajectory import seal
from collision_guardian.native import NativeConfig, NativeRobot
from collision_guardian.vendor.encore.tools.floating_board_scenarios import GeometryValidator
from collision_guardian.vendor.encore.tools.floating_board_detours import NativeDetourValidator


def rows(path):
    return list(map(json.loads, path.read_text().splitlines()))


def build(case, scene_path, out):
    original = read_json(scene_path)
    if original['sha256'] != seal(original):
        raise ValueError('SOURCE_SCENE_SEAL_MISMATCH')
    ref = read_json(original['derived_reference'])
    source = original['source']
    robot = NativeRobot(NativeConfig.load(case/'config.json'), headless=True)
    try:
        sim = robot.env.env.sim
        snapshot = read_json(source['snapshot'])
        sim.model.body_pos[:] = snapshot['body_pos']
        sim.model.body_quat[:] = snapshot['body_quat']
        validator = GeometryValidator(robot)
        validator.resize(original['board_size_m'])
        accepted, rejected = [], []
        def tool_hits():
            return [h for h in validator.overlaps(clearance=.005)
                    if h['body'].startswith('gripper0') or h['body'] == original['payload']]
        with np.load(Path(source['reference'])/'private_reference_states.npz', allow_pickle=False) as arrays:
            for candidate in lateral_candidates(original):
                validator.restore_step(arrays, original['intercept_index'])
                validator.pin(candidate['center'], original['quat_wxyz'])
                hit = tool_hits()
                validator.restore_step(arrays, len(ref['W'])-1)
                validator.pin(candidate['center'], original['quat_wxyz'])
                placement_hits = tool_hits()
                half = np.asarray(original['board_size_m'])/2
                corners = np.array([[x, y, z] for x in (-half[0], half[0])
                                    for y in (-half[1], half[1]) for z in (-half[2], half[2])])
                corners = corners@np.asarray(original['rotation']).T+candidate['center']
                bounds = np.asarray(ref['W'][0]['workspace'])
                in_bounds = bool(np.all(corners >= bounds[0]) and np.all(corners <= bounds[1]))
                if not hit or placement_hits or not in_bounds:
                    rejected.append(dict(candidate=candidate, intercept_hits=hit,
                                         placement_hits=placement_hits, within_workspace=in_bounds))
                    continue
                accepted.append(dict(candidate, reference_check=dict(
                    intercepts_tool_or_payload=True, placement_clear=True, within_workspace=True,
                    intercept_index=original['intercept_index'], placement_index=len(ref['W'])-1,
                    intercept_hits=hit, geometry_clearance_m=.005)))
        if not accepted:
            raise ValueError('NO_REFERENCE_VALID_ACTIVATION_CANDIDATE')
        scene = copy.deepcopy(original)
        scene.update(status='EXPLORATORY_READY', profile_status='UNCERTIFIED',
            activation_policy=early_policy_for(ref), activation_candidate_policy=POOL_POLICY,
            activation_candidates=accepted, parent_scene=str(scene_path.resolve()),
            parent_scene_sha256=digest(scene_path),
            generation_scope='reference geometry only; requires new physical validation')
        scene['sha256'] = seal(scene)
        checked_candidates(scene)
        out.mkdir(parents=True, exist_ok=False)
        write_json(out/'scene.json', scene)
        gate = StateTrigger(scene)
        states = {s['step']: s for s in rows(case/'evidence/object_steps.jsonl')}
        decisions = {step: gate.observe(s) for step, s in states.items()}
        trace = rows(case/'evidence/reference_steps.jsonl')
        earliest = None
        with np.load(case/'evidence/private_reference_states.npz', allow_pickle=False) as arrays:
            native = NativeDetourValidator(robot, validator, arrays, trace, {})
            for i, row in enumerate(trace):
                decision = decisions[row['sim_steps']]
                if not decision['ready']:
                    continue
                for candidate in accepted:
                    native.prepare(i, candidate['center'], scene['quat_wxyz'])
                    if not validator.overlaps(clearance=.01):
                        earliest = dict(native_step=row['sim_steps'], candidate=candidate, trigger=decision)
                        break
                if earliest:
                    break
        result = dict(case=case.name, candidate_count=len(accepted), rejected=rejected,
                      earliest_safe_on_saved_online_path=earliest,
                      max_normal_shift_m=.01, unchanged_size=True,
                      offline_geometry_only=True, scene_sha256=scene['sha256'])
        write_json(out/'generation.json', result)
        print(json.dumps(dict(case=case.name, candidate_count=len(accepted),
            rejected_count=len(rejected), earliest_safe_step=earliest['native_step'] if earliest else None,
            earliest_candidate_id=earliest['candidate']['id'] if earliest else None,
            earliest_candidate_center=earliest['candidate']['center'] if earliest else None)), flush=True)
    finally:
        robot.shutdown()


if __name__ == '__main__':
    p = argparse.ArgumentParser(description='Prepare sealed early-grasp scenes and check saved online insertion windows.\n\nCandidate poses are fixed before the new rollout, keep the original size,\nand advance at most 1 cm along the transport normal. Geometry evidence is\nnot a task-success witness.\n')
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--scene-root', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    for task in (0, 2):
        key = f'libero_spatial__t{task:02d}__s51'
        build(a.source/'cases'/f'task{task:02d}', a.scene_root/'cases'/key/'scene.json', a.out/'cases'/key)
