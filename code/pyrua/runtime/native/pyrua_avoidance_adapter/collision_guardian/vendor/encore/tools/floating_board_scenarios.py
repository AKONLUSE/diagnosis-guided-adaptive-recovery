







from __future__ import annotations

import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from collision_guardian.vendor.encore.tools.floating_board_detection import read_rows, write_json

BODY = 'encore_floating_board_fixture'
BOARD = 'encore_floating_board_geom'
SIZE_M = [.20, .012, .16]  
PARK = [0., 0., -5.]
MAX_CANDIDATES = 32
REFERENCE_TOL_M = .02
INSERTION_CLEARANCE_M = .002
MAX_MOTION_FRACTION = .5
MIN_BOARD_TILT_DEG = 45.
MIN_FACE_INCIDENCE_DEG = 60.
MAX_MOTION_DEVIATION_DEG = 65.
MAX_ORIENTATIONS_PER_CENTER = 3
POLAR_ANGLES_DEG = (0., 15., 30., 45., 50., 55., 60., 65.)
AZIMUTH_STEP_DEG = 15
SCENARIO_SCHEMA = 'encore-floating-board-v6-angled'
LEGACY_SCENARIO_SCHEMAS = ('encore-floating-board-v4-first-half',)
LEGACY_SAMPLING_POLICY = dict(mode='first-half', goal_space_protection=True,
                       goal_space_margin_m=0., verified_detour_required=False,
                       witness_rollouts=False, max_activation_fraction=MAX_MOTION_FRACTION,
                       max_intercept_fraction=MAX_MOTION_FRACTION,
                       progress_basis='reference-arc-length-through-original-goal',
                       sampling_order='board-position-then-activation',
                       min_board_tilt_deg=MIN_BOARD_TILT_DEG,
                       min_face_incidence_deg=MIN_FACE_INCIDENCE_DEG,
                       max_motion_deviation_deg=MAX_MOTION_DEVIATION_DEG,
                       max_orientations_per_center=MAX_ORIENTATIONS_PER_CENTER)

TASK_SCENARIO_SCHEMA = 'encore-task-preserving-obstacle-v1'
STRICT_SCENARIO_SCHEMA = 'encore-task-preserving-obstacle-v2'
CONSTRUCTIVE_SCENARIO_SCHEMA = 'encore-task-preserving-obstacle-v3'
PRIVATE_CANDIDATE_SCHEMA = 'encore-private-injection-candidate-v2'
V1_SAMPLING_POLICY = dict(mode='task-preserving-v1', goal_space_protection=True,
    verified_detour_required=True, witness_rollouts=True, task_completion_required=True,
    variable_board_size=True, full_arm_physics_audit=True, actual_activation_revalidation=True,
    online_privilege=False)
from collision_guardian.vendor.encore.tools.collision_injection_strict import POLICY as V2_SAMPLING_POLICY
from collision_guardian.vendor.encore.tools.task_preserving_rrt import POLICY as SAMPLING_POLICY


def fixture_xml(xml, size=None):
    root = ET.fromstring(xml)
    world = root.find('worldbody')
    if world is None or root.find(f'.//body[@name="{BODY}"]') is not None:
        raise ValueError('expected one fresh worldbody')
    body = ET.SubElement(world, 'body', name=BODY, mocap='true', pos='0 0 -5')
    ET.SubElement(body, 'geom', name=BOARD, type='box', size=' '.join(str(v/2) for v in (SIZE_M if size is None else size)),
                  rgba='1 .28 .04 1', group='1', contype='1', conaffinity='1')
    return ET.tostring(root, encoding='unicode')


def derived_rng(master, suite, task, episode):
    key = f'{int(master)}|{suite}|{task}|{int(episode)}'
    seed = int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], 'big')
    return np.random.default_rng(seed), seed


def board_rotation(normal):
    
    from scipy.spatial.transform import Rotation
    y = np.asarray(normal, float)
    y /= np.linalg.norm(y)
    x = np.cross(y, [0., 0., 1.])
    if np.linalg.norm(x) < 1e-8:
        x = np.array([1., 0., 0.])
    x /= np.linalg.norm(x)
    z = np.cross(x, y)
    matrix = np.column_stack([x, y, z])
    q = Rotation.from_matrix(matrix).as_quat()
    return matrix, np.r_[q[3], q[:3]]


def bounds(robot):
    safety = robot.cfg.safety
    return np.array([safety.workspace_x, safety.workspace_y, safety.workspace_z], float).T


def moving_robot(name):
    return bool(name and name.startswith(('robot0', 'gripper0')))


class PrivateEvidence:
    def __init__(self, robot, out, record_states):
        self.robot, self.sim, self.out = robot, robot.env.env.sim, Path(out)
        self.record_states = record_states
        self.audit = (self.out / 'private_contacts.jsonl').open('w')
        self.reference = (self.out / 'reference_steps.jsonl').open('w') if record_states else None
        self.states = {name: [] for name in ('qpos', 'qvel', 'act', 'ctrl', 'mocap_pos', 'mocap_quat',
                                             'qacc_warmstart', 'time', 'integration_state')}
        m = self.sim.model
        self.board = int(m.geom_name2id(BOARD))
        self.names = [m.body(i).name or 'world' for i in range(m.nbody)]
        self.free_bodies = {int(m.jnt_bodyid[j]) for j in range(m.njnt) if int(m.jnt_type[j]) == 0}
        self.held_bodies = set()
        if record_states:
            write_json(self.out / 'reference_metadata.json', dict(
                schema='encore-all-translation-reference-v1', bounds=bounds(robot).tolist(),
                state_columns=list(self.states), start_sim_steps=robot.sim_steps,
                control_freq=float(robot.env.env.control_freq)))

    def observe(self, row):
        import mujoco
        m, d = self.sim.model, self.sim.data
        contacts, grip_contacts = [], set()
        for index in range(int(d.ncon)):
            c = d.contact[index]
            g1, g2 = int(c.geom1), int(c.geom2)
            b1, b2 = int(m.geom_bodyid[g1]), int(m.geom_bodyid[g2])
            names = [self.names[b1], self.names[b2]]
            force = np.zeros(6)
            if int(c.efc_address) >= 0:
                mujoco.mj_contactForce(m._model, d._data, index, force)
            physical = bool(int(c.efc_address) >= 0 and abs(force[0]) >= .1)
            if physical:
                if names[0].startswith('gripper0') and b2 in self.free_bodies:
                    grip_contacts.add(b2)
                if names[1].startswith('gripper0') and b1 in self.free_bodies:
                    grip_contacts.add(b1)
            if self.board not in (g1, g2):
                continue
            other = b1 if g2 == self.board else b2
            contacts.append(dict(geoms=[g1, g2], bodies=names, other_body_id=other,
                                 other_body=self.names[other], distance_m=float(c.dist),
                                 force_n=abs(float(force[0])), active_constraint=int(c.efc_address) >= 0,
                                 physical=physical, robot=moving_robot(self.names[other])))
        eef = np.asarray(row['eef'])
        if self.robot._grip_cmd <= 0:
            self.held_bodies.clear()
        else:
            self.held_bodies.update(grip_contacts)
            self.held_bodies = {body for body in self.held_bodies
                                if np.linalg.norm(d.body_xpos[body] - eef) < .25}
        moving = [c for c in contacts if c['physical'] and
                  (c['robot'] or c['other_body_id'] in self.held_bodies)]
        record = {k: row[k] for k in ('sim_steps', 'sim_time_s', 'wall_time_s', 'monotonic_s', 'timestamp',
                                      'command_id', 'command_step', 'goal', 'direction', 'eef')}
        record.update(native_action=getattr(self.robot, '_injection_native_action', None),
                      board_contacts=contacts, moving_board_contacts=moving,
                      gripper_command=float(self.robot._grip_cmd),
                      current_gripper_contacts=[self.names[b] for b in sorted(grip_contacts)],
                      carried_bodies=[self.names[b] for b in sorted(self.held_bodies)],
                      dynamic_objects={self.names[b]: d.body_xpos[b].tolist() for b in sorted(self.free_bodies)})
        from collision_guardian.vendor.encore.tools.floating_board_detours import scene_contacts, controller_snapshot
        record['scene_contacts'] = scene_contacts(self.robot,record['carried_bodies'])
        if self.record_states:
            record['native_controller_state'] = controller_snapshot(self.robot)
        self.audit.write(json.dumps(record) + '\n')
        self.audit.flush()
        if self.record_states:
            reference = dict(record)
            reference.pop('board_contacts')
            reference.pop('moving_board_contacts')
            reference['state_index'] = len(self.states['time'])
            self.reference.write(json.dumps(reference) + '\n')
            self.reference.flush()
            from collision_guardian.vendor.encore.tools.private_sim_state import capture_integration_state
            for name in self.states:
                value=capture_integration_state(self.sim) if name=='integration_state' else getattr(d,name)
                self.states[name].append(np.asarray(value).copy())
        return record

    def close(self):
        self.audit.close()
        if self.record_states:
            self.reference.close()
            np.savez_compressed(self.out / 'private_reference_states.npz',
                                **{k: np.asarray(v) for k, v in self.states.items()})


class GeometryValidator:
    def __init__(self, robot):
        self.robot, self.sim = robot, robot.env.env.sim
        m = self.sim.model
        self.geom = int(m.geom_name2id(BOARD))
        self.mocap = int(m.body_mocapid[m.body_name2id(BODY)])
        self.physical = [g for g in range(m.ngeom) if g != self.geom and
                         (int(m.geom_contype[self.geom]) & int(m.geom_conaffinity[g]) or
                          int(m.geom_contype[g]) & int(m.geom_conaffinity[self.geom]))]

    def resize(self, size):
        
        size = np.asarray(size, float)
        if size.shape != (3,) or not np.isfinite(size).all() or np.any(size <= 0):
            raise ValueError('INVALID_OBSTACLE_SIZE')
        model = self.sim.model
        half = size / 2
        model.geom_size[self.geom] = half
        model.geom_rbound[self.geom] = np.linalg.norm(half)
        model.geom_aabb[self.geom] = np.r_[np.zeros(3), half]
        self.sim.forward()

    def restore_step(self, arrays, index):
        d = self.sim.data
        for name in ('qpos', 'qvel', 'act', 'ctrl', 'mocap_pos', 'mocap_quat', 'qacc_warmstart'):
            getattr(d, name)[:] = arrays[name][index]
        d.time = float(arrays['time'][index])
        self.sim.forward()
        if 'integration_state' in arrays:
            from collision_guardian.vendor.encore.tools.private_sim_state import restore_integration_state
            restore_integration_state(self.sim,arrays['integration_state'][index])

    def pin(self, center, quat):
        self.sim.data.mocap_pos[self.mocap] = center
        self.sim.data.mocap_quat[self.mocap] = quat
        self.sim.forward()

    def distances(self):
        import mujoco
        m, d = self.sim.model, self.sim.data
        return [(g, float(mujoco.mj_geomDistance(m._model, d._data, self.geom, g, .05, None)))
                for g in self.physical]

    def overlaps(self, clearance=INSERTION_CLEARANCE_M):
        m = self.sim.model
        return [dict(geom=g, body=m.body(int(m.geom_bodyid[g])).name, distance_m=dist)
                for g, dist in self.distances() if dist < clearance]

    def tool_ahead(self, eef, normal, carried):
        
        from collision_guardian.vendor.encore.tools.floating_board_detours import tool_offsets
        offsets = tool_offsets(self.robot,self,eef,carried)
        return float((offsets @ normal).max()) + SIZE_M[1]/2 + INSERTION_CLEARANCE_M

    def goal_overlaps(self, goal, eef, carried, rotation=None):
        




        import mujoco
        m, d = self.sim.model, self.sim.data
        carried = set(carried)
        geoms = [g for g in self.physical if
                 (m.body(int(m.geom_bodyid[g])).name or '').startswith('gripper0') or
                 m.body(int(m.geom_bodyid[g])).name in carried]
        if not geoms:
            raise ValueError('TOOL_ENVELOPE_UNAVAILABLE')
        turn = np.eye(3)
        if rotation is not None:
            site = self.robot.env.env.robots[0].eef_site_id
            site = int(next(iter(site.values()))) if isinstance(site, dict) else int(site)
            current = np.asarray(d.site_xmat[site]).reshape(3, 3)
            turn = np.asarray(rotation, float) @ current.T
        positions = np.asarray(d.geom_xpos[geoms]).copy()
        rotations = np.asarray(d.geom_xmat[geoms]).copy()
        try:
            d.geom_xpos[geoms] = (positions - np.asarray(eef)) @ turn.T + np.asarray(goal)
            d.geom_xmat[geoms] = np.asarray([turn @ r.reshape(3, 3) for r in rotations]).reshape(-1, 9)
            hits = []
            for g in geoms:
                distance = float(mujoco.mj_geomDistance(m._model, d._data, self.geom, g, .05, None))
                if distance <= 0.:
                    hits.append(dict(geom=g, body=m.body(int(m.geom_bodyid[g])).name,
                                     distance_m=distance))
            return hits
        finally:
            d.geom_xpos[geoms] = positions
            d.geom_xmat[geoms] = rotations

    def check_center(self, center):
        low, high = bounds(self.robot)
        return bool(np.all(center >= low) and np.all(center <= high))


def orientation_metrics(normal, center, eef, motion_direction):
    n, c, p, d = (np.asarray(value, float) for value in
                  (normal, center, eef, motion_direction))
    if any(value.shape != (3,) or not np.isfinite(value).all() for value in (n, c, p, d)):
        return None
    sight = c-p
    if any(np.linalg.norm(value) < 1e-6 for value in (n, sight, d)):
        return None
    n, sight, d = (value/np.linalg.norm(value) for value in (n, sight, d))
    angle = lambda cosine: float(np.degrees(np.arccos(np.clip(cosine, -1., 1.))))
    return dict(board_tilt_deg=angle(abs(n[2])),
                face_incidence_deg=angle(abs(float(n @ sight))),
                motion_deviation_deg=angle(float(n @ d)))


def orientation_compliant(metrics):
    return bool(metrics is not None and
                metrics['board_tilt_deg'] >= MIN_BOARD_TILT_DEG-1e-7 and
                metrics['face_incidence_deg'] >= MIN_FACE_INCIDENCE_DEG-1e-7 and
                metrics['motion_deviation_deg'] <= MAX_MOTION_DEVIATION_DEG+1e-7)


def orientation_candidates(motion_direction, center, eef):
    
    d = np.asarray(motion_direction, float)
    if d.shape != (3,) or not np.isfinite(d).all() or np.linalg.norm(d) < 1e-6:
        return
    d /= np.linalg.norm(d)
    tangent = np.cross(d, [0., 0., 1.])
    if np.linalg.norm(tangent) < 1e-8:
        tangent = np.array([1., 0., 0.])
    tangent /= np.linalg.norm(tangent)
    bitangent = np.cross(d, tangent)
    for polar in POLAR_ANGLES_DEG:
        for azimuth in ((0,) if polar == 0 else range(0, 360, AZIMUTH_STEP_DEG)):
            angle, phase = np.radians([polar, azimuth])
            n = np.cos(angle)*d + np.sin(angle)*(
                np.cos(phase)*tangent + np.sin(phase)*bitangent)
            metrics = orientation_metrics(n, center, eef, d)
            if orientation_compliant(metrics):
                yield n, metrics, dict(polar_deg=polar, azimuth_deg=azimuth)


def motion_candidates(trace, commands):
    





    by_command = {}
    states_at_step = {row['sim_steps']: i for i, row in enumerate(trace)}
    for i, row in enumerate(trace):
        if row['command_id'] in commands and row.get('direction') is not None:
            by_command.setdefault(row['command_id'], []).append(i)
    candidates = []
    for command_id, recorded in by_command.items():
        command = commands[command_id]
        start = np.asarray(command['start'], float)
        indices = list(recorded)
        first = states_at_step.get(command['step_start'])
        if first is not None and np.allclose(trace[first]['eef'], start, atol=1e-7):
            row = dict(trace[first], command_id=command_id, command_step=0,
                       direction=trace[recorded[0]]['direction'])
            indices.insert(0, len(trace))
            trace.append(row)
        points = np.asarray([trace[i]['eef'] for i in indices], float)
        lengths = np.linalg.norm(np.diff(np.vstack([start, points]), axis=0), axis=1)
        arc = np.cumsum(lengths)
        total = float(arc[-1] + np.linalg.norm(np.asarray(command['goal']) - points[-1]))
        if total <= 1e-5:
            continue
        for local in range(1, len(indices)):
            if lengths[local] <= 1e-7 or arc[local] > MAX_MOTION_FRACTION * total + 1e-10:
                continue
            tangent = points[min(len(points)-1, local+2)] - points[max(0, local-2)]
            norm = float(np.linalg.norm(tangent))
            if norm <= 1e-5:
                continue
            normal = tangent / norm
            ahead = (points[local] - points[:local]) @ normal
            earlier = np.flatnonzero((arc[:local] < arc[local]) &
                                    (ahead > SIZE_M[1]/2 + INSERTION_CLEARANCE_M))
            if not len(earlier):
                continue
            candidates.append(dict(index=indices[local], indices=indices, local=local,
                earlier=earlier, arc=arc, total=total, normal=normal,
                weight=float(lengths[local])))
    return candidates


def sample_legacy_scenario(robot, clean, suite, task, episode, master=700):
    
    clean = Path(clean)
    trace = read_rows(clean / 'reference_steps.jsonl')
    arrays = np.load(clean / 'private_reference_states.npz')
    rng, seed = derived_rng(master, suite, task, episode)
    validator = GeometryValidator(robot)
    commands = {r['command_id']: r for r in read_rows(clean / 'commands.jsonl')}
    eligible = motion_candidates(trace, commands)
    rejection = []
    pose_checks = 0
    checked_centers = 0
    scenario = dict(schema=SCENARIO_SCHEMA, status='INJECTION_FAILED',
                    board_size_m=SIZE_M, master_seed=master, seed=seed, suite=suite,
                    task=task, episode=episode, max_candidates=MAX_CANDIDATES,
                    max_pose_checks=MAX_CANDIDATES*MAX_ORIENTATIONS_PER_CENTER,
                    sampling_policy=dict(LEGACY_SAMPLING_POLICY), runtime_pose_policy='fixed_reference',
                    reference_tolerance_m=REFERENCE_TOL_M, rejections=rejection)
    try:
        if not eligible:
            scenario.update(reason='NO_FIRST_HALF_INSERTION_SPACE', candidates_checked=0)
        else:
            weights = np.asarray([candidate['weight'] for candidate in eligible])
            order = rng.choice(len(eligible), size=min(MAX_CANDIDATES, len(eligible)),
                               replace=False, p=weights/weights.sum())
            for number, choice in enumerate(order, 1):
                checked_centers = number
                candidate = eligible[int(choice)]
                j = candidate['index']
                point = np.asarray(trace[j]['eef'])
                item = dict(candidate=number, command_id=trace[j]['command_id'],
                            intercept_step=trace[j]['sim_steps'], center=point.tolist(),
                            motion_length_m=candidate['total'],
                            intercept_fraction=float(candidate['arc'][candidate['local']]/candidate['total']))
                if not validator.check_center(point):
                    rejection.append(dict(item, reason='SCENE_BOUNDARY'))
                    continue
                selected = None
                angle_available = False
                for local in rng.permutation(candidate['earlier']):
                    i = candidate['indices'][int(local)]
                    row = trace[i]
                    p = np.asarray(row['eef'])
                    validator.restore_step(arrays, row['state_index'])
                    variants = []
                    for normal, angles, rotation in orientation_candidates(candidate['normal'], point, p):
                        angle_available = True
                        required = validator.tool_ahead(p, normal, row['carried_bodies'])
                        ahead = float(np.dot(point-p, normal))
                        if ahead >= required:
                            variants.append((normal, angles, rotation, required, ahead))
                        if len(variants) == MAX_ORIENTATIONS_PER_CENTER:
                            break
                    if variants:
                        selected = (row, int(local), variants)
                        break
                if selected is None:
                    rejection.append(dict(item, reason=('INSUFFICIENT_FORWARD_CLEARANCE'
                                                      if angle_available else 'NO_ANGLE_COMPLIANT_ORIENTATION')))
                    continue
                row, local, variants = selected
                p = np.asarray(row['eef'])
                command = commands[row['command_id']]
                goal = command['goal']
                item.update(activation_step=row['sim_steps'], command_step=row['command_step'],
                            activation_fraction=float(candidate['arc'][local]/candidate['total']))
                for rank, (normal, angles, rotation, required, ahead) in enumerate(variants, 1):
                    pose_checks += 1
                    _, quat = board_rotation(normal)
                    attempt = dict(item, orientation_rank=rank, orientation=rotation,
                                   normal=normal.tolist(), quat_wxyz=quat.tolist(),
                                   angles_deg=angles, required_ahead_m=required, ahead_m=ahead)
                    validator.restore_step(arrays, row['state_index'])
                    validator.pin(point, quat)
                    overlap = validator.overlaps()
                    if overlap:
                        rejection.append(dict(attempt, reason='INITIAL_OVERLAP', overlaps=overlap))
                        continue
                    goal_hits = validator.goal_overlaps(goal, p, row['carried_bodies'], command['rotation'])
                    if goal_hits:
                        rejection.append(dict(attempt, reason='GOAL_VOLUME_BLOCKED', overlaps=goal_hits,
                                              goal_space_margin_m=0.))
                        continue
                    validator.restore_step(arrays, trace[j]['state_index'])
                    validator.pin(point, quat)
                    future_hits = [o for o in validator.overlaps(clearance=0.) if
                                   moving_robot(o['body']) or o['body'] in trace[j]['carried_bodies']]
                    if not future_hits:
                        rejection.append(dict(attempt, reason='NO_REFERENCE_BLOCK'))
                        continue
                    scenario.update(status='READY', candidate=number, center=point.tolist(),
                        quat_wxyz=quat.tolist(), normal=normal.tolist(), angles_deg=angles,
                        orientation=rotation, orientation_rank=rank,
                        reference=dict(command_id=row['command_id'], command_step=row['command_step'],
                            sim_steps=row['sim_steps'], eef=p.tolist(), goal=goal, rotation=command['rotation'],
                            motion_direction=candidate['normal'].tolist(),
                            intercept_step=trace[j]['sim_steps'], motion_length_m=candidate['total'],
                            carried_bodies=row['carried_bodies'],
                            activation_fraction=item['activation_fraction'],
                            intercept_fraction=item['intercept_fraction']),
                        geometry_audit=dict(required_ahead_m=required, ahead_m=ahead,
                            insertion_clearance_m=INSERTION_CLEARANCE_M,
                            goal_space_margin_m=0., goal_volume_check='PASSED',
                            goal_pose_policy='activation-tool-at-original-command-goal',
                            future_hits=future_hits), candidates_checked=number)
                    break
                if scenario['status'] == 'READY':
                    break
        scenario.setdefault('candidates_checked', checked_centers)
        scenario.setdefault('reason', 'NO_VALID_FIRST_HALF_CANDIDATE' if scenario['status'] != 'READY' else None)
    finally:
        scenario['orientation_checks'] = pose_checks
        arrays.close()
        validator.pin(PARK, [1., 0., 0., 0.])
    scenario['sha256'] = hashlib.sha256(json.dumps(scenario, sort_keys=True).encode()).hexdigest()
    return scenario


def sample_scenario(robot, clean, suite, task, episode, master=700, *,
                    policy='task-preserving-v3', output=None, max_trials=None):
    if policy == 'task-preserving-v3':
        from collision_guardian.vendor.encore.tools.task_preserving_rrt import sample_rrt_constrained
        return sample_rrt_constrained(robot,clean,suite,task,episode,master,output=output,max_trials=max_trials)
    if max_trials is None:max_trials=64
    if policy == 'legacy-v6':
        return sample_legacy_scenario(robot, clean, suite, task, episode, master)
    if policy == 'task-preserving-v2':
        from collision_guardian.vendor.encore.tools.collision_injection_strict import sample_strict_scenario
        return sample_strict_scenario(robot,clean,suite,task,episode,master,output=output,max_trials=max_trials)
    if policy != 'task-preserving-v1':
        raise ValueError('UNKNOWN_INJECTION_POLICY')
    from collision_guardian.vendor.encore.tools.task_preserving_injection import sample_certified_scenario
    return sample_certified_scenario(robot, clean, suite, task, episode, master,
                                     output=output, max_trials=max_trials)


def scenario_from_reference(config, bddl, snapshot, clean, suite, task, episode, master=700, *,
                            policy='task-preserving-v3', output=None, max_trials=None):
    from heron.config import HeronConfig
    from heron.robot.libero import LiberoRobot
    from collision_guardian.vendor.encore.tools.collision_scenarios import restore_snapshot
    cfg = HeronConfig.load(config)
    cfg.libero.bddl_file = str(bddl)
    cfg.libero.seed = episode
    cfg.libero.episode = episode
    cfg.libero.init_states_file = None
    cfg.libero.guardian_overhead = True
    cfg.libero.record_every = 0
    cfg.libero.horizon = 4000
    from collision_guardian.vendor.encore.tools.collision_video_quality import enable_render_context_guard
    enable_render_context_guard()
    robot = LiberoRobot(cfg, xml_processor=fixture_xml)
    try:
        restore_snapshot(robot, snapshot)
        return sample_scenario(robot, clean, suite, task, episode, master,
                               policy=policy, output=output, max_trials=max_trials)
    finally:
        robot.shutdown()


def first_half_reference_valid(reference):
    try:
        activation = float(reference.get('activation_fraction', np.nan))
        intercept = float(reference.get('intercept_fraction', np.nan))
        length = float(reference.get('motion_length_m', np.nan))
    except (ValueError, TypeError):
        return False
    return bool(np.isfinite([activation, intercept, length]).all() and
                0 <= activation < intercept <= MAX_MOTION_FRACTION + 1e-10 and length > 0)


def orientation_reference_valid(scenario):
    
    if scenario.get('schema') != SCENARIO_SCHEMA:
        return False
    policy = scenario.get('sampling_policy', {})
    try:
        for field, expected in (('min_board_tilt_deg', MIN_BOARD_TILT_DEG),
                                ('min_face_incidence_deg', MIN_FACE_INCIDENCE_DEG),
                                ('max_motion_deviation_deg', MAX_MOTION_DEVIATION_DEG),
                                ('max_orientations_per_center', MAX_ORIENTATIONS_PER_CENTER)):
            if not np.isclose(float(policy[field]), expected, atol=1e-10, rtol=0.):
                return False
        metrics = orientation_metrics(scenario['normal'], scenario['center'],
                                      scenario['reference']['eef'],
                                      scenario['reference']['motion_direction'])
        angles = scenario['angles_deg']
        quat = np.asarray(scenario['quat_wxyz'], float)
        if quat.shape != (4,) or not np.isfinite(quat).all() or not np.isclose(np.linalg.norm(quat), 1., atol=1e-6):
            return False
        from scipy.spatial.transform import Rotation
        oriented_normal = Rotation.from_quat(np.r_[quat[1:], quat[0]]).apply([0., 1., 0.])
        normal = np.asarray(scenario['normal'], float)
        return bool(orientation_compliant(metrics) and
                    first_half_reference_valid(scenario['reference']) and
                    np.allclose(oriented_normal, normal/np.linalg.norm(normal), atol=1e-6) and
                    all(np.isclose(float(angles[name]), value, atol=1e-5, rtol=0.)
                        for name, value in metrics.items()) and
                    1 <= int(scenario['candidates_checked']) <= MAX_CANDIDATES and
                    1 <= int(scenario['orientation_checks']) <=
                    MAX_CANDIDATES*MAX_ORIENTATIONS_PER_CENTER)
    except (KeyError, TypeError, ValueError, IndexError):
        return False


class FloatingBoardInjector:
    def __init__(self, robot, out, scenario, event, *, private_candidate=False):
        self.strict = bool(scenario and scenario.get('schema') in (STRICT_SCENARIO_SCHEMA,CONSTRUCTIVE_SCENARIO_SCHEMA))
        self.private_candidate = bool(private_candidate)
        self.task_geometry = bool(scenario and scenario.get('schema') in
            (TASK_SCENARIO_SCHEMA, STRICT_SCENARIO_SCHEMA, CONSTRUCTIVE_SCENARIO_SCHEMA, PRIVATE_CANDIDATE_SCHEMA))
        self.certified = bool(self.task_geometry and not self.private_candidate)
        if self.private_candidate:
            if not scenario or scenario.get('status')!='CANDIDATE' or scenario.get('schema')!=PRIVATE_CANDIDATE_SCHEMA:
                raise ValueError('PRIVATE_CANDIDATE_REQUIRED')
            from collision_guardian.vendor.encore.tools.collision_injection_strict import candidate_payload_valid
            if not candidate_payload_valid(scenario):
                raise ValueError('INVALID_PRIVATE_CANDIDATE')
        else:
            if not scenario or scenario.get('status')!='READY':
                raise ValueError('INJECTION_FAILED: READY scenario required before episode start')
            if self.strict:
                from collision_guardian.vendor.encore.tools.collision_injection_strict import strict_scene_valid
                if not strict_scene_valid(scenario,verify_artifacts=True):
                    raise ValueError('SCENARIO_REQUIRES_ORIGINAL_FAILURE_AND_VALID_VIDEO')
            elif self.certified:
                from collision_guardian.vendor.encore.tools.task_preserving_injection import certified_scene_valid
                if not certified_scene_valid(scenario,verify_artifacts=True):
                    raise ValueError('SCENARIO_REQUIRES_TASK_COMPLETION_CERTIFICATE')
            else:
                if np.asarray(scenario.get('board_size_m',[])).shape!=(3,) or not np.allclose(scenario['board_size_m'],SIZE_M,atol=1e-10):
                    raise ValueError('SCENARIO_BOARD_SIZE_MISMATCH')
                if (scenario.get('schema') not in (SCENARIO_SCHEMA, *LEGACY_SCENARIO_SCHEMAS) or
                        not first_half_reference_valid(scenario.get('reference',{}))):
                    raise ValueError('SCENARIO_REQUIRES_FIRST_HALF_PLACEMENT')
                if scenario.get('schema')==SCENARIO_SCHEMA and not orientation_reference_valid(scenario):
                    raise ValueError('SCENARIO_REQUIRES_ANGLED_BOARD')
        self.robot, self.scenario, self.event = robot, scenario, event
        self.out = Path(out) if out is not None else None
        self.activation_certificate = None
        self.strict_activation_binding = None
        self.validator = GeometryValidator(robot)
        if self.task_geometry:
            self.validator.resize(scenario['board_size_m'])
            from collision_guardian.vendor.encore.tools.task_preserving_injection import physical_model_signature
            if physical_model_signature(self.validator.sim.model) != scenario['certification'].get('physical_model_sha256'):
                raise ValueError('CERTIFIED_PHYSICAL_MODEL_MISMATCH')
            initial = Path(out)/'initial_pair.json'
            if initial.is_file() and json.loads(initial.read_text()).get('fingerprint') != scenario['certification'].get('initial_fingerprint'):
                raise ValueError('CERTIFIED_INITIAL_STATE_MISMATCH')
        self.placed = False
        self.insertion_step = self.first_contact_step = None
        self.status = 'ARMED'
        self.actual_center = None
        self._last_eef = None
        self._motion_distance_m = 0.
        self.event('INJECTOR_ARMED', scenario_sha256=scenario['sha256'],
                   planned_command=scenario['reference']['command_id'],
                   planned_offset=scenario['reference']['command_step'],
                   angle_policy=(scenario['sampling_policy'] if scenario['schema'] == SCENARIO_SCHEMA else None))

    def before_step(self, current):
        from collision_guardian.vendor.encore.tools.floating_board_detection import DiagnosticStop
        if self.placed or self.status != 'ARMED' or current is None:
            return
        ref = self.scenario['reference']
        ctx = current['context']
        if ctx['command_id'] < ref['command_id']:
            return
        p = self.robot.get_cartesian('arm')
        if ctx['command_id'] == ref['command_id']:
            previous = np.asarray(ctx['start']) if self._last_eef is None else self._last_eef
            self._motion_distance_m += float(np.linalg.norm(np.asarray(p)-previous))
            self._last_eef = np.asarray(p).copy()
            if current['offset'] < ref['command_step']:
                return
        deviation = float(np.linalg.norm(np.asarray(p) - ref['eef']))
        same_goal = np.allclose(ctx['goal'], ref['goal'], atol=1e-7)
        same_rotation = ((ctx['rotation'] is None and ref['rotation'] is None) or
                         (ctx['rotation'] is not None and ref['rotation'] is not None and
                          np.allclose(ctx['rotation'], ref['rotation'], atol=1e-7)))
        if (ctx['command_id'] != ref['command_id'] or current['offset'] != ref['command_step'] or
                deviation > self.scenario['reference_tolerance_m'] or not same_goal or not same_rotation):
            self.status = 'REFERENCE_DIVERGED'
            self.event(self.status, deviation_m=deviation, command_id=ctx['command_id'],
                       command_step=current['offset'], same_goal=same_goal, same_rotation=same_rotation)
            raise DiagnosticStop(self.status)
        if self.strict or self.private_candidate:
            from collision_guardian.vendor.encore.tools.collision_injection_strict import activation_state, validate_activation_binding
            state=activation_state(self.robot,ctx,current['offset'])
            write_json(self.out/'private_activation_state.json',state)
            if self.strict:
                binding=validate_activation_binding(self.scenario,state)
                write_json(self.out/'strict_activation_validation.json',binding)
                if not binding['matched']:
                    self.status='REFERENCE_DIVERGED'
                    self.event(self.status,reason='STRICT_ACTIVATION_STATE_MISMATCH',binding=binding)
                    raise DiagnosticStop(self.status)
                self.strict_activation_binding=dict(path=str((self.out/'strict_activation_validation.json').resolve()),matched=True)
                self.event('STRICT_ACTIVATION_VERIFIED',binding=self.strict_activation_binding)
        if self.certified and not self.strict:
            data = self.validator.sim.data
            state_matches = (np.asarray(ref['qpos']).shape == data.qpos.shape and
                np.asarray(ref['qvel']).shape == data.qvel.shape and
                np.allclose(data.qpos, ref['qpos'], atol=1e-6, rtol=0.) and
                np.allclose(data.qvel, ref['qvel'], atol=1e-5, rtol=0.))
            from collision_guardian.vendor.encore.tools.task_preserving_injection import revalidate_activation, digest_file
            self.event('ACTIVATION_REVALIDATION_START', reference_state_matches=bool(state_matches))
            certificate = revalidate_activation(self.robot,self.scenario,
                self.out/'private_activation_validation',context=ctx)
            if certificate is None:
                self.status = 'INJECTION_FAILED'
                self.event(self.status, reason='ACTUAL_ACTIVATION_NOT_TASK_CERTIFIED')
                raise DiagnosticStop(self.status)
            self.activation_certificate = dict(path=str(certificate.resolve()),sha256=digest_file(certificate))
            self.event('ACTIVATION_REVALIDATION_FINISH', verified=True,
                       certificate=self.activation_certificate, fixed_obstacle=True)
        activation_fraction = self._motion_distance_m / ref['motion_length_m']
        if not self.task_geometry and activation_fraction > MAX_MOTION_FRACTION + 1e-10:
            self.status = 'INJECTION_FAILED'
            self.event(self.status, reason='ACTIVATION_AFTER_HALFWAY',
                       activation_fraction=activation_fraction)
            raise DiagnosticStop(self.status)
        if not self.task_geometry and activation_fraction >= ref['intercept_fraction']:
            self.status = 'INJECTION_FAILED'
            self.event(self.status, reason='ACTIVATION_PAST_INTERCEPT',
                       activation_fraction=activation_fraction,
                       intercept_fraction=ref['intercept_fraction'])
            raise DiagnosticStop(self.status)
        center = np.asarray(self.scenario['center']).copy()
        if self.scenario.get('runtime_pose_policy') not in ('fixed_paired', 'fixed_reference'):
            center += np.asarray(p) - ref['eef']
        angles = None
        if self.scenario['schema'] == SCENARIO_SCHEMA:
            angles = orientation_metrics(self.scenario['normal'], center, p, ctx['direction'])
            if not orientation_compliant(angles):
                self.status = 'INJECTION_FAILED'
                self.event(self.status, reason='ACTIVATION_ORIENTATION_INVALID', angles_deg=angles)
                raise DiagnosticStop(self.status)
        self.validator.pin(center, self.scenario['quat_wxyz'])
        overlaps = self.validator.overlaps()
        if overlaps or (not self.task_geometry and not self.validator.check_center(center)):
            self.validator.pin(PARK, [1., 0., 0., 0.])
            self.status = 'INJECTION_FAILED'
            self.event(self.status, reason='ACTIVATION_OVERLAP_OR_BOUNDARY', overlaps=overlaps)
            raise DiagnosticStop(self.status)
        goal_hits = self.validator.goal_overlaps(ref['goal'], p, ref.get('carried_bodies', []), ref['rotation'])
        if goal_hits:
            self.validator.pin(PARK, [1., 0., 0., 0.])
            self.status = 'INJECTION_FAILED'
            self.event(self.status, reason='GOAL_VOLUME_BLOCKED', overlaps=goal_hits,
                       goal_space_margin_m=0.)
            raise DiagnosticStop(self.status)
        self.placed = True
        self.status = 'ACTIVATED'
        
        self.insertion_step = self.robot.sim_steps
        self.actual_center = center.tolist()
        self.event('BOARD_INSERTED', center=self.actual_center, quat_wxyz=self.scenario['quat_wxyz'],
                   normal=self.scenario['normal'], board_size_m=self.scenario['board_size_m'], deviation_m=deviation,
                   command_id=ctx['command_id'], command_step=current['offset'],
                   affects_next_control_step=self.robot.sim_steps + 1,
                   activation_fraction=activation_fraction,
                   intercept_fraction=ref['intercept_fraction'],
                   motion_length_m=ref['motion_length_m'],
                   angles_deg=angles,
                   goal_volume_check='PASSED', goal_space_margin_m=0.,
                   activation_certificate=self.activation_certificate, strict_activation_binding=self.strict_activation_binding,
                   private_candidate=self.private_candidate, insertion_penetrations=overlaps)

    def summary(self):
        return dict(status=self.status, placed=self.placed, insertion_step=self.insertion_step,
                    first_contact_step=self.first_contact_step, center=self.actual_center,
                    board_size_m=self.scenario['board_size_m'],
                    task_certified=self.certified, activation_certificate=self.activation_certificate,
                    strict_activation_binding=self.strict_activation_binding,private_candidate=self.private_candidate,
                    strict_profile=self.strict,task_failure_only=self.scenario.get('sampling_policy',{}).get('mode')=='task-preserving-v3',clean_reference=(self.scenario.get('private_clean_reference') or
                        self.scenario.get('certification',{}).get('clean_reference')),
                    scenario_sha256=self.scenario['sha256'])


def main():
    import argparse
    parser = argparse.ArgumentParser(description='PRIVATE evaluation: floating-board sampling, per-step states and contact evidence.\n\nNothing in this module supplies contact/fixture information to the XYZ detector.\nThe old v6 profile keeps its historical first-half/angle restrictions.\nThe default task-preserving sampler constructs geometry outside an independently\nexecuted RRT task witness, and requires original-program official failure. The old angled first-half sampler\nremains available as explicit legacy-v6 for reproduction.\n')
    parser.add_argument('--config', required=True)
    parser.add_argument('--bddl', required=True)
    parser.add_argument('--snapshot', required=True)
    parser.add_argument('--clean', required=True)
    parser.add_argument('--suite', required=True)
    parser.add_argument('--task', required=True)
    parser.add_argument('--episode', required=True, type=int)
    parser.add_argument('--master', default=700, type=int)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--injection-policy', choices=('task-preserving-v3','task-preserving-v2','task-preserving-v1','legacy-v6'), default='task-preserving-v3')
    parser.add_argument('--max-trials', type=int)
    args = parser.parse_args()
    if args.out.exists():
        parser.error('scenario output exists; never overwrite')
    value = scenario_from_reference(args.config, args.bddl, args.snapshot, args.clean,
                                    args.suite, args.task, args.episode, args.master,
                                    policy=args.injection_policy, output=args.out.parent/'private_certification',
                                    max_trials=args.max_trials)
    write_json(args.out, value)
    print(json.dumps(dict(status=value['status'], candidates=value['candidates_checked'])))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
