

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import replace
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from collision_guardian.board_crossing import FINITE_POLICY, LEGACY_POLICY
from collision_guardian.common import timestamp, write_json
from collision_guardian.live_geometry import ReadonlyBoardGeometry, _geometry_corners_from_context
from collision_guardian.step_injection import StepInjectionConfig, StepInjectionRuntime


def rows(path):
    with Path(path).open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def load_robot_with_board(path, size):
    xml = ET.fromstring(path.read_text())
    
    
    for geom in xml.findall('.//geom'):
        if geom.get('group', '0') == '0':
            geom.set('contype', '1')
            geom.set('conaffinity', '1')
    body = ET.SubElement(xml.find('worldbody'), 'body', name='replay_board', mocap='true')
    ET.SubElement(body, 'geom', name='replay_board_geom', type='box',
                  size=' '.join(str(float(v) / 2) for v in size), contype='1', conaffinity='1')
    model = mujoco.MjModel.from_xml_string(ET.tostring(xml, encoding='unicode'))
    data = mujoco.MjData(model)
    board = ReadonlyBoardGeometry.__new__(ReadonlyBoardGeometry)
    board.model, board.data, board._mujoco = model, data, mujoco
    board.board_geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, 'replay_board_geom')
    board.mocap = int(model.body_mocapid[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'replay_board')])
    board._collision_geoms = [g for g in range(model.ngeom)
                              if g != board.board_geom and model.geom_group[g] == 0]
    board._body_names = [model.body(i).name or 'world' for i in range(model.nbody)]
    board._temp = mujoco.MjData(model)
    board.sim = SimpleNamespace(forward=lambda: mujoco.mj_forward(model, data))
    return model, data, board


def check_case(case, out, config):
    evidence = case / 'evidence'
    original = json.loads((evidence / 'live_step_summary.json').read_text())
    arrays_path = evidence / 'private_reference_states.npz'
    arrays = np.load(arrays_path, allow_pickle=False)
    contacts = rows(evidence / 'private_contacts.jsonl')
    by_step = {int(row['sim_steps']): row for row in contacts}
    first_over = min(case.glob('collision_guardian/*/collision_001/over_*/geometry.json'))
    start = int(json.loads(first_over.read_text())['native_step'])
    finish = next(int(r['native_step']) for r in rows(case / 'collision_guardian/avoidance.jsonl')
                  if r['event'] == 'AVOIDANCE_FINISH')
    insertion = int(original['insertion_step'])
    center = arrays['mocap_pos'][by_step[insertion + 1].get('state_index', insertion + 1), 0]
    candidates = rows(evidence / 'step_candidates.jsonl')
    candidate = min(candidates, key=lambda c: np.linalg.norm(np.asarray(c['center']) - center))
    if np.linalg.norm(np.asarray(candidate['center']) - center) > 1e-8:
        raise ValueError('ARCHIVED_BOARD_CANDIDATE_MISMATCH')
    nominal = next((case / 'collision_guardian').glob('nominal_*.xml'))
    result = dict(task=case.parent.name, first_detour_start=start, first_recovery_end=finish,
                  previous_recorded_removal_step=(original.get('removal') or {}).get('native_step'),
                  model_sha256=hashlib.sha256(nominal.read_bytes()).hexdigest(),
                  states_sha256=hashlib.sha256(arrays_path.read_bytes()).hexdigest(), policies={})
    for policy in (LEGACY_POLICY, FINITE_POLICY):
        folder = out / policy
        folder.mkdir(parents=True, exist_ok=False)
        model, data, board = load_robot_with_board(nominal, config.board_size_m)
        site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, 'gripper0_grip_site')
        tool_geoms = [g for g in board._collision_geoms
                      if board._body_names[int(model.geom_bodyid[g])].startswith('gripper0')]
        runtime = StepInjectionRuntime.__new__(StepInjectionRuntime)
        runtime.config = replace(config, crossing_policy=policy)
        runtime.out, runtime.board = folder, board
        runtime.inserted, runtime.removed, runtime.pending = True, False, None
        runtime.active_board, runtime.counts = candidate, Counter()
        runtime.event = lambda *a, **kw: None
        maximum_error = 0.
        try:
            for n in range(start, finish + 1):
                if by_step[n]['carried_bodies']:
                    raise ValueError('REPLAY_EXPECTS_NO_PAYLOAD_IN_FIRST_RECOVERY')
                data.qpos[:] = arrays['qpos'][n, :model.nq]
                data.qvel[:] = arrays['qvel'][n, :model.nv]
                data.time = arrays['time'][n]
                data.mocap_pos[:] = arrays['mocap_pos'][n]
                data.mocap_quat[:] = arrays['mocap_quat'][n]
                mujoco.mj_forward(model, data)
                error = float(np.linalg.norm(data.site_xpos[site] - by_step[n]['eef']))
                maximum_error = max(maximum_error, error)
                
                
                if error > .002:
                    raise ValueError('ARCHIVED_ROBOT_FK_MISMATCH')
                pose = np.eye(4)
                pose[:3, :3], pose[:3, 3] = data.site_xmat[site].reshape(3, 3), data.site_xpos[site]
                packet = dict(tool_pose_world=pose.tolist(),
                              tool_points_world=np.concatenate([
                                  _geometry_corners_from_context(model, data, g) for g in tool_geoms
                              ]).tolist(), payload_points_world=[], payload_body_names=[],
                              payload_collision_geom_ids=[], hold=dict(bodies=[]))
                runtime._geometry = lambda: packet
                before = (float(data.time), data.qpos.copy(), data.qvel.copy())
                runtime._remove_if_crossed({'native_step': n}, {'sim_time_s': float(data.time)})
                if (float(data.time) != before[0] or not np.array_equal(data.qpos, before[1])
                        or not np.array_equal(data.qvel, before[2])):
                    raise AssertionError('REMOVAL_CHANGED_NATIVE_STATE')
                if runtime.removed:
                    break
            result['policies'][policy] = dict(
                removed=runtime.removed, removal=getattr(runtime, 'removal', None),
                maximum_eef_fk_error_m=maximum_error,
            )
        finally:
            for stream in getattr(runtime, '_jsonl_streams', {}).values():
                stream.close()
    new = result['policies'][FINITE_POLICY]['removal']
    later_contacts = [r for r in contacts if start <= r['sim_steps'] <= finish and r['board_contacts']]
    first_contact = min((r['sim_steps'] for r in later_contacts), default=None)
    result['first_archived_board_contact_in_recovery'] = first_contact
    result['logic_pass'] = bool(new and first_contact is not None and new['native_step'] < first_contact
                                and not result['policies'][LEGACY_POLICY]['removed'])
    write_json(out / 'RESULT.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(description='Check removal on archived native FK states, without rendering or model calls.')
    parser.add_argument('--run-root', type=Path, required=True)
    parser.add_argument('--tasks', type=int, nargs='+', default=[0, 3, 4])
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    config = StepInjectionConfig.load(Path(__file__).parents[1] / 'collision_guardian/configs/live_step_v1.json')
    cases = []
    for task in args.tasks:
        case = args.run_root / 'cases/collision_guardian/libero_object' / f't{task:02d}' / 'case'
        cases.append(check_case(case, args.out / f't{task:02d}', config))
    report = dict(schema='pyrua-board-crossing-fk-replay-v1', at=timestamp(),
                  scope='Archived FK replay of removal logic only; no rendering, model calls, new closed-loop motion or task-success estimate.',
                  config_sha256=config.sha256, cases=cases,
                  status='PASS' if all(c['logic_pass'] for c in cases) else 'FAIL')
    write_json(args.out / 'SUMMARY.json', report)
    print(json.dumps(report, indent=2))
    return 0 if report['status'] == 'PASS' else 2


if __name__ == '__main__':
    raise SystemExit(main())
