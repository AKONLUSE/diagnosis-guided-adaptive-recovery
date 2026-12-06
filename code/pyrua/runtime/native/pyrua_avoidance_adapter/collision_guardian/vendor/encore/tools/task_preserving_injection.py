






from __future__ import annotations

from collections import defaultdict
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from collision_guardian.vendor.encore.tools.floating_board_detection import DualViewRecorder, clock_fields, read_rows, write_json
from collision_guardian.vendor.encore.tools.floating_board_detours import (
    NativeDetourValidator, ShadowRejected, controller_snapshot, restore_controllers,
    forbidden_box, route_candidates, scene_contacts, tool_offsets, geom_corners,
)

SCHEMA = 'encore-task-preserving-obstacle-v1'
CERTIFICATE_SCHEMA = 'encore-native-task-certificate-v1'

SIZES = ((.09, .008, .08), (.06, .008, .06), (.12, .008, .10),
         (.04, .006, .04), (.16, .010, .12), (.20, .012, .16))
STOP_DELAY_S = .10
ROUTE_CLEARANCE_M = .010
ARRIVAL_M = .012


def digest_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def physical_model_signature(model):
    
    result = hashlib.sha256()
    for name in ('body_pos','body_quat','body_mass','body_inertia','geom_type','geom_size',
                 'geom_pos','geom_quat','geom_contype','geom_conaffinity','geom_friction',
                 'jnt_type','jnt_pos','jnt_axis','jnt_range','dof_damping','actuator_gear',
                 'actuator_gainprm','actuator_biasprm','mesh_vert','mesh_face'):
        value = np.ascontiguousarray(getattr(model, name))
        result.update(name.encode())
        result.update(str((value.shape, str(value.dtype))).encode())
        result.update(value.tobytes())
    for name in ('timestep','gravity','integrator','solver','iterations'):
        result.update(name.encode())
        result.update(np.asarray(getattr(model.opt, name)).tobytes())
    return result.hexdigest()


def scene_identity(scene):
    value = {k: scene[k] for k in ('schema', 'board_size_m', 'center', 'quat_wxyz', 'normal', 'reference')}
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def certified_scene_valid(scene, *, verify_artifacts=False):
    
    try:
        size = np.asarray(scene['board_size_m'], float)
        quat = np.asarray(scene['quat_wxyz'], float)
        center = np.asarray(scene['center'], float)
        normal = np.asarray(scene['normal'], float)
        ref, proof = scene['reference'], scene['certification']
        if (scene.get('schema') != SCHEMA or scene.get('status') != 'READY' or
                size.shape != (3,) or np.any(size <= 0) or not np.isfinite(size).all() or
                center.shape != (3,) or not np.isfinite(center).all() or
                quat.shape != (4,) or not np.isfinite(quat).all() or not np.isclose(np.linalg.norm(quat), 1.) or
                normal.shape != (3,) or not np.isfinite(normal).all() or not np.isclose(np.linalg.norm(normal), 1.) or
                proof.get('schema') != CERTIFICATE_SCHEMA or proof.get('scene_identity_sha256') != scene_identity(scene) or
                proof.get('physical_contact_samples', 0) <= 0 or proof.get('max_contact_force_n', 0) < .1 or
                not all(proof.get(k) is True for k in ('retreat_executed', 'route_executed', 'official_task_success', 'full_arm_audited')) or
                proof.get('unexpected_contacts', 1) != 0 or proof.get('post_retreat_board_contacts', 1) != 0 or
                len(proof.get('physical_model_sha256', '')) != 64 or
                not proof.get('source_sha256') or not proof.get('artifacts') or
                not isinstance(ref.get('command_id'), int) or not isinstance(ref.get('command_step'), int) or
                ref['command_step'] < 0):
            return False
        from scipy.spatial.transform import Rotation
        if not np.allclose(Rotation.from_quat(np.r_[quat[1:], quat[0]]).apply([0., 1., 0.]), normal, atol=1e-7):
            return False
        for field in ('eef', 'goal'):
            if np.asarray(ref[field]).shape != (3,) or not np.isfinite(ref[field]).all():
                return False
        if not all(np.isfinite(ref[field]).all() for field in ('qpos', 'qvel')):
            return False
        if verify_artifacts:
            from collision_guardian.vendor.encore.tools.output_paths import resolve_archived_path
            required = {'result.json', 'trajectory.jsonl', 'physics_contacts.jsonl',
                        'video_validation.json', 'raw_dual.mp4', 'annotated_dual.mp4'}
            if not required <= {Path(name).name for name in proof['artifacts']}:
                return False
            for name, expected in {**proof['source_sha256'], **proof['artifacts']}.items():
                path = resolve_archived_path(name)
                if not path.is_file() or digest_file(path) != expected:
                    return False
            evidence = json.loads(resolve_archived_path(proof['evidence_file']).read_text())
            if (evidence.get('scene_identity_sha256') != scene_identity(scene) or
                    evidence.get('official_task_success') is not True or
                    evidence.get('physical_contact_samples', 0) <= 0 or
                    evidence.get('video', {}).get('status') != 'PASS'):
                return False
        return True
    except (KeyError, ValueError, TypeError, OSError, IndexError):
        return False


def candidate_specs(trace, commands, rng, *, geometry=None, arrays=None):
    
    from collision_guardian.vendor.encore.tools.floating_board_scenarios import board_rotation
    by_command, at_step = defaultdict(list), {}
    for index, row in enumerate(trace):
        at_step[row['sim_steps']] = index
        if row.get('command_id') in commands:
            by_command[row['command_id']].append(index)
    groups = []
    for cid, indices in by_command.items():
        command = commands[cid]
        if command.get('status') not in (None, 'COMPLETE'):
            continue
        first = at_step.get(command['step_start'])
        if first is None:
            continue
        indices = [first]+[i for i in indices if i != first]
        points = np.asarray([trace[i]['eef'] for i in indices])
        arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
        total = float(arc[-1])
        direction = np.asarray(command['goal'])-np.asarray(command['start'])
        if total < .04 or np.linalg.norm(direction) < .03:
            continue
        direction /= np.linalg.norm(direction)
        weight = total*(1.5 if any(trace[i].get('carried_bodies') for i in indices) else 1.)
        groups.append((weight, cid, indices, points, arc, total, direction))
    if not groups:
        return
    ordered = [g for _,g in sorted([(rng.random()**(1/max(g[0],1e-9)),g) for g in groups],
                                   key=lambda x:x[0],reverse=True)]
    prototypes = []
    for fraction in (.50, .70, .35):
        for _,cid,indices,points,arc,total,direction in ordered:
            local = int(np.argmin(abs(arc-fraction*total)))
            if local <= 1:
                continue
            anchors = []
            if geometry is not None:
                row = trace[indices[local]]
                geometry.restore_step(arrays, row['state_index'])
                model = geometry.sim.model
                held = set(row.get('carried_bodies', []))
                bodies = set()
                payload = []
                for geom in geometry.physical:
                    name = model.body(int(model.geom_bodyid[geom])).name or ''
                    if name in held:
                        payload.append((geom_corners(geometry.sim, geom).mean(axis=0),name))
                    if name.startswith('gripper0') and 'tip' in name and name not in bodies:
                        anchors.append((geom_corners(geometry.sim, geom).mean(axis=0),name))
                        bodies.add(name)
                if payload:
                    anchors.append(min(payload,key=lambda item:item[0][2]))
                    anchors.append(max(payload,key=lambda item:item[0]@direction))
            anchors.append((points[local].copy(),'tool_origin'))
            seen = set()
            rotation,quat = board_rotation(direction)
            for point,body in anchors:
                key = tuple(np.round(point/.002).astype(int))
                if key in seen:
                    continue
                seen.add(key)
                prototypes.append(dict(command_id=cid, activation_index=indices[0],
                    intercept_index=indices[local], center=np.asarray(point).tolist(),
                    anchor_body=body, normal=direction.tolist(),quat_wxyz=quat.tolist(),
                    rotation=rotation.tolist(),motion_length_m=total,activation_fraction=0.,
                    intercept_fraction=float(arc[local]/total)))
    
    small = (SIZES[0], SIZES[1], SIZES[3])
    larger = [size for size in SIZES if size not in small]
    for scale_pass in range(len(SIZES)):
        for index,prototype in enumerate(prototypes):
            size = small[(index+scale_pass)%len(small)] if scale_pass<3 else larger[scale_pass-3]
            yield dict(prototype,board_size_m=list(size))


class ContactBoundary(Exception):
    pass


class TaskCompleted(Exception):
    pass


class NativeTaskVerifier:
    
    def __init__(self, robot, clean, *, stop_delay_s=STOP_DELAY_S):
        from collision_guardian.vendor.encore.tools.floating_board_scenarios import GeometryValidator
        from collision_guardian.vendor.encore.tools.collision_video_quality import enable_render_context_guard
        enable_render_context_guard()
        self.robot, self.clean = robot, Path(clean)
        self.geometry = GeometryValidator(robot)
        self.trace = read_rows(self.clean/'reference_steps.jsonl')
        self.commands = {v['command_id']: v for v in read_rows(self.clean/'commands.jsonl')}
        self.arrays = np.load(self.clean/'private_reference_states.npz', allow_pickle=False)
        self.preparer = NativeDetourValidator(robot, self.geometry, self.arrays, self.trace, self.commands)
        self.stop_delay_s = float(stop_delay_s)
        self.allowed = defaultdict(set)
        self.task_objects = defaultdict(set)
        for row in self.trace:
            for contact in row.get('scene_contacts', []):
                self.allowed[row.get('command_id')].add(tuple(sorted(contact['bodies'])))
        
        
        by_step = {row['sim_steps']: row for row in self.trace}
        for cid, command in self.commands.items():
            previous = by_step.get(command['step_start'], {})
            for contact in previous.get('scene_contacts', []):
                self.allowed[cid].add(tuple(sorted(contact['bodies'])))
        for cid, pairs in self.allowed.items():
            for pair in pairs:
                if any(n.startswith('gripper0') for n in pair):
                    self.task_objects[cid].update(n for n in pair if not n.startswith(('gripper0','robot0')))
        
        
        
        ordered = sorted(self.commands.values(), key=lambda item:item['command_id'])
        for index, command in enumerate(ordered):
            next_start = ordered[index+1]['step_start'] if index+1<len(ordered) else command['step_end']
            cid = command['command_id']
            for row in self.trace:
                if command['step_end'] <= row['sim_steps'] <= next_start:
                    for contact in row.get('scene_contacts', []):
                        if any(n.startswith('gripper0') for n in contact['bodies']):
                            self.task_objects[cid].update(n for n in contact['bodies']
                                if not n.startswith(('gripper0','robot0')))
        self.recorder = None

    def close(self):
        if hasattr(self.arrays, 'close'):
            self.arrays.close()

    def success(self):
        return bool(self.robot.env.check_success())

    def snapshot(self):
        sim, inner, robot = self.geometry.sim, self.robot.env.env, self.robot
        from collision_guardian.vendor.encore.tools.private_sim_state import capture_integration_state
        return dict(integration_state=capture_integration_state(sim),
            data={name:np.asarray(getattr(sim.data, name)).copy() for name in
                         ('qpos','qvel','act','ctrl','mocap_pos','mocap_quat','qacc_warmstart')},
            time=float(sim.data.time), steps=robot.sim_steps, timestep=inner.timestep,
            cur_time=inner.cur_time, grip=robot._grip_cmd, controllers=controller_snapshot(robot))

    def restore(self, snapshot):
        robot, inner, sim = self.robot, self.robot.env.env, self.geometry.sim
        for name, value in snapshot['data'].items():
            getattr(sim.data, name)[:] = value
        sim.data.time = snapshot['time']
        sim.forward()
        from collision_guardian.vendor.encore.tools.private_sim_state import restore_integration_state
        restore_integration_state(sim,snapshot['integration_state'])
        robot.sim_steps = snapshot['steps']
        inner.timestep, inner.cur_time = snapshot['timestep'], snapshot['cur_time']
        robot.terminated = robot.task_success = inner.done = False
        robot._grip_cmd = snapshot['grip']
        restore_controllers(robot, snapshot['controllers'])
        robot.obs = robot.env.regenerate_obs_from_state(sim.get_state().flatten())
        restore_integration_state(sim,snapshot['integration_state'])
        restore_controllers(robot,snapshot['controllers'])
        robot._collision_history.clear()

    def set_phase(self, phase, cid=None):
        self.phase, self.cid = phase, cid

    def permitted(self, contact):
        names = contact['bodies']
        if all(n.startswith('gripper0') and 'finger' in n and 'tip' in n for n in names):
            return True  
        if any(n.startswith('gripper0') for n in names) and any(n in self.carried for n in names):
            return True
        pair = tuple(sorted(names))
        if self.phase == 'CONTINUATION' and any(n.startswith('gripper0') for n in names):
            
            
            command = self.commands.get(self.cid)
            near_interaction = (command is None or min(np.linalg.norm(self.robot.get_cartesian('arm')-p)
                for p in (np.asarray(command['start']), np.asarray(command['goal']))) <= .05)
            if near_interaction and any(n in self.task_objects[self.cid] for n in names):
                return True
        if self.phase == 'ROUTE':
            
            return (np.linalg.norm(self.robot.get_cartesian('arm')-self.goal) <= .05 and
                    pair in self.allowed[self.cid])
        return pair in self.allowed[self.cid] or pair in self.initial_pairs

    @contextmanager
    def audit(self):
        sim, robot = self.geometry.sim, self.robot
        native_step, physics, physics2 = robot._step_env, sim.step, sim.step2
        last_physics = None

        def inspect():
            nonlocal last_physics
            stamp = float(sim.data.time)
            if last_physics == stamp:
                return
            last_physics = stamp
            observer = getattr(self, 'physics_observer', None)
            if observer is not None:
                observer()
            contacts = scene_contacts(robot, self.carried)
            board_name = 'encore_floating_board_fixture'
            board = [c for c in contacts if board_name in c['bodies'] and c['force_n'] >= .1]
            if contacts:
                self.physics_rows.append(dict(time_s=stamp, phase=self.phase, contacts=contacts))
            if self.phase in ('PROBE','CONTROL_PROBE') and board:
                self.contact_samples += len(board)
                self.max_force = max(self.max_force, max(c['force_n'] for c in board))
                self.last_contact_time=stamp
                if self.first_contact_time is None:
                    self.first_contact_time = stamp
            elif board:
                if self.phase != 'RETREAT' or any(tuple(sorted(c['bodies'])) not in self.stop_board_pairs for c in board):
                    self.post_retreat_contacts += len(board)
                    raise ShadowRejected('NEW_BOARD_CONTACT', phase=self.phase, contacts=board)
            if self.phase not in ('PROBE','CONTROL_PROBE'):
                unexpected = [c for c in contacts if board_name not in c['bodies'] and not self.permitted(c)]
                if unexpected:
                    self.unexpected_contacts += len(unexpected)
                    raise ShadowRejected('UNEXPECTED_SCENE_CONTACT', phase=self.phase, contacts=unexpected)

        def physics_step(*args, **kwargs):
            result = physics(*args, **kwargs); inspect(); return result

        def physics_step2(*args, **kwargs):
            result = physics2(*args, **kwargs); inspect(); return result

        def control(*args, **kwargs):
            if time.monotonic() > self.deadline:
                raise ShadowRejected('CERTIFICATION_TIME_BUDGET')
            if robot.terminated:
                if self.phase in ('CONTINUATION','CONTROL_PROBE') and self.success():
                    raise TaskCompleted()
                raise ShadowRejected('CERTIFICATION_HORIZON', sim_steps=robot.sim_steps,
                                     official_task_success=self.success())
            before = robot.sim_steps
            result = native_step(*args, **kwargs)
            if robot.sim_steps > before:
                record = dict(**clock_fields(robot.sim_steps, sim.data.time),
                    eef=robot.get_cartesian('arm').tolist(), phase=self.phase, command_id=self.cid,
                    grip=float(robot._grip_cmd), qpos=sim.data.qpos.tolist())
                self.steps.append(record)
                if self.phase == 'PROBE' and self.first_contact_time is not None and self.contact_step is None:
                    self.contact_step = robot.sim_steps
                if self.recorder:
                    self.recorder.capture(record, dict(status='PRIVATE_'+self.phase,
                        insertion_step=self.activation_step, first_contact_step=self.contact_step,
                        gmo_version='NO_DETECTOR', gmo_enabled=False, observe_only=True))
                if self.phase == 'CONTINUATION' and self.success():
                    raise TaskCompleted()
                if self.phase == 'PROBE' and self.first_contact_time is not None:
                    if self.contact_step is None:
                        self.contact_step = robot.sim_steps
                    if float(sim.data.time)-self.first_contact_time >= self.stop_delay_s-1e-9:
                        raise ContactBoundary()
            return result

        sim.step, sim.step2, robot._step_env = physics_step, physics_step2, control
        try:
            yield
        finally:
            sim.step, sim.step2, robot._step_env = physics, physics2, native_step

    def move(self, point, rotation, seconds, *, tolerance=ARRIVAL_M):
        if rotation is None:
            self.robot.move_cartesian('arm', np.asarray(point), seconds=seconds)
        else:
            self.robot.move_pose('arm', np.asarray(point), rotation=np.asarray(rotation), seconds=seconds)
        residual = float(np.linalg.norm(self.robot.get_cartesian('arm')-point))
        if residual > tolerance:
            raise ShadowRejected('NATIVE_TARGET_NOT_REACHED', phase=self.phase,
                                 residual_m=residual, report=self.robot.last_motion_report)

    def initialize(self, spec):
        self.steps, self.physics_rows = [], []
        self.geometry.resize(spec['board_size_m'])
        row = self.preparer.prepare(spec['activation_index'], spec['center'], spec['quat_wxyz'])
        if self.success():
            raise ShadowRejected('TASK_ALREADY_SUCCEEDED')
        self.command = self.commands[spec['command_id']]
        self.goal = np.asarray(self.command['goal'], float)
        self.carried = set(row.get('carried_bodies', []))
        self.initial_pairs = {tuple(sorted(c['bodies'])) for c in row.get('scene_contacts', [])}
        self.activation_step = self.robot.sim_steps
        self.contact_step = self.first_contact_time = self.last_contact_time = None
        self.contact_samples = self.max_force = 0
        self.unexpected_contacts = self.post_retreat_contacts = 0
        self.stop_board_pairs = set()
        self.physics_rows, self.steps = [], []
        self.deadline = time.monotonic()+120.
        self.set_phase('PROBE', spec['command_id'])
        return row

    def probe_original_motion(self,spec):
        
        self.initialize(spec)
        self.set_phase('CONTROL_PROBE',spec['command_id'])
        task_completed=False
        try:
            with self.audit():
                self.move(self.goal,self.command['rotation'],self.command['seconds'])
        except TaskCompleted:
            task_completed=True
        except ShadowRejected as exc:
            if exc.reason not in ('NATIVE_TARGET_NOT_REACHED',):
                return dict(verified=False,reason=exc.reason,details=exc.details)
        residual=float(np.linalg.norm(self.robot.get_cartesian('arm')-self.goal))
        clean_residual=float(np.linalg.norm(np.asarray(self.command['actual_end'])-self.goal))
        recent=(self.last_contact_time is not None and
                float(self.geometry.sim.data.time)-self.last_contact_time<=.1000001)
        report=dict(getattr(self.robot,'last_motion_report',{}))
        blocked=bool(not task_completed and not self.success() and self.contact_samples>0 and recent and
                     report.get('status') in ('not_converged','stalled','terminated') and
                     residual>max(.03,clean_residual+.02))
        return dict(verified=blocked,reason=None if blocked else 'ORIGINAL_NATIVE_COMMAND_NOT_BLOCKED',
            no_collision_interruption=True,official_task_success=self.success(),
            residual_m=residual,clean_residual_m=clean_residual,board_contact_recent=recent,
            contact_samples=self.contact_samples,final_sim_steps=self.robot.sim_steps,
            native_report=dict(getattr(self.robot,'last_motion_report',{})))

    def contact_and_retreat(self):
        try:
            self.move(self.goal, self.command['rotation'], self.command['seconds'])
        except ContactBoundary:
            pass
        else:
            raise ShadowRejected('NO_EFFECTIVE_CONTACT')
        if not self.contact_samples:
            raise ShadowRejected('NO_EFFECTIVE_CONTACT')
        board_name = 'encore_floating_board_fixture'
        contacts = scene_contacts(self.robot, self.carried)
        self.stop_board_pairs = {tuple(sorted(c['bodies'])) for c in contacts if board_name in c['bodies']}
        self.stop_state = dict(time_s=float(self.geometry.sim.data.time), sim_steps=self.robot.sim_steps,
                              eef=self.robot.get_cartesian('arm').tolist())
        self.set_phase('RETREAT', self.cid)
        start = self.robot.get_cartesian('arm')
        direction = np.asarray(self.command['start'])-self.goal
        direction /= np.linalg.norm(direction)
        distance = .10 if self.carried else .06
        points = [start+direction*d for d in np.r_[np.arange(.025, distance-1e-9, .025), distance]]
        for point in points:
            self.move(point, self.command['rotation'], min(1., self.command['seconds']))
        remaining = [c for c in scene_contacts(self.robot, self.carried) if board_name in c['bodies'] and c['force_n'] >= .1]
        if remaining:
            raise ShadowRejected('RETREAT_STILL_IN_CONTACT', contacts=remaining)
        self.retreat_points = [p.tolist() for p in points]
        self.retreat_distance = float(np.linalg.norm(self.robot.get_cartesian('arm')-start))

    def routes(self, spec):
        start = self.robot.get_cartesian('arm')
        offsets = tool_offsets(self.robot, self.geometry, start, self.carried)
        rotation = np.asarray(spec['rotation'])
        low, high = forbidden_box(spec['board_size_m'], rotation, offsets, margin=ROUTE_CLEARANCE_M)
        
        
        proposal_bounds = np.array([np.full(3, -np.inf), np.full(3, np.inf)])
        routes = route_candidates(start, self.goal, spec['center'], rotation, low, high, proposal_bounds)
        
        
        
        self.geometric_routes = routes
        routes = [r for r in routes if r['geometric_rejection'] not in
                  ('NO_DETOUR_WAYPOINT', 'DETOUR_OUTSIDE_WORKSPACE')]
        return sorted(routes, key=lambda r:sum(np.linalg.norm(np.asarray(a)-b) for a,b in
            zip([start,*r['waypoints']], [*r['waypoints'],self.goal])))

    def continuation(self):
        
        end = self.command['step_end']
        seen = set()
        for row in self.trace:
            if row['sim_steps'] <= end:
                continue
            if self.success():
                return
            cid = row.get('command_id')
            self.set_phase('CONTINUATION', cid)
            self.carried = set(row.get('carried_bodies', []))
            self.initial_pairs = set()
            if cid is not None:
                if cid in seen:
                    continue
                seen.add(cid)
                command = self.commands[cid]
                self.robot._grip_cmd = command['gripper_command']
                tolerance = max(ARRIVAL_M, float(np.linalg.norm(np.asarray(command['goal'])-command['actual_end']))+.005)
                self.move(command['goal'], command['rotation'], command['seconds'], tolerance=tolerance)
            else:
                action = np.asarray(row['native_action'], float)
                if action.shape != (7,) or not np.isfinite(action).all():
                    raise ShadowRejected('REFERENCE_ACTION_UNAVAILABLE')
                self.robot.step_raw(action)
        if not self.success():
            raise ShadowRejected('TASK_CONTINUATION_FAILED')

    def execute_route(self, route):
        self.set_phase('ROUTE', self.command['command_id'])
        for point in [*route['waypoints'], self.goal]:
            self.move(point, self.command['rotation'], self.command['seconds'])
        try:
            self.continuation()
        except TaskCompleted:
            pass
        if not self.success():
            raise ShadowRejected('TASK_CONTINUATION_FAILED')

    def verify(self, spec, folder):
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=False)
        result = dict(verified=False, reason=None, attempts=[], stop_delay_s=self.stop_delay_s, specification=spec)
        try:
            self.initialize(spec)
            with self.audit():
                self.contact_and_retreat()
            after_retreat = self.snapshot()
            routes = self.routes(spec)
            result['geometric_routes'] = self.geometric_routes
            if not routes:
                raise ShadowRejected('NO_GEOMETRIC_DETOUR')
            selected = None
            for route in routes:
                self.restore(after_retreat)
                self.carried = set(self.trace[spec['activation_index']].get('carried_bodies', []))
                try:
                    with self.audit():
                        self.execute_route(route)
                    selected = route
                    result['attempts'].append(dict(source=route['source'], verified=True))
                    break
                except ShadowRejected as exc:
                    result['attempts'].append(dict(source=route['source'], verified=False,
                                                   reason=exc.reason, details=exc.details))
            if selected is None:
                raise ShadowRejected('NO_EXECUTED_TASK_ROUTE')
            
            self.initialize(spec)
            self.recorder = DualViewRecorder(self.robot, folder, True)
            initial = dict(**clock_fields(self.robot.sim_steps, self.geometry.sim.data.time),
                           eef=self.robot.get_cartesian('arm').tolist())
            self.recorder.capture(initial, dict(status='PRIVATE_ACTIVATION',
                gmo_version='NO_DETECTOR', gmo_enabled=False, observe_only=True))
            with self.audit():
                self.contact_and_retreat()
                self.execute_route(selected)
            result.update(verified=True, route=selected,
                physical_contact_samples=self.contact_samples, max_contact_force_n=self.max_force,
                first_contact_time_s=self.first_contact_time, stop_state=self.stop_state,
                retreat_executed=True, retreat_distance_m=self.retreat_distance,
                retreat_points=self.retreat_points, route_executed=True,
                official_task_success=self.success(), full_arm_audited=True,
                unexpected_contacts=self.unexpected_contacts,
                post_retreat_board_contacts=self.post_retreat_contacts,
                final_sim_steps=self.robot.sim_steps)
        except ShadowRejected as exc:
            result.update(reason=exc.reason, details=exc.details)
        finally:
            if self.recorder:
                result['video'] = self.recorder.close(self.robot.sim_steps)
                self.recorder = None
                if result['video']['status'] != 'PASS':
                    result.update(verified=False, reason='WITNESS_VIDEO_FAILED')
            for name, rows in (('trajectory.jsonl', self.steps), ('physics_contacts.jsonl', self.physics_rows)):
                with (folder/name).open('w') as stream:
                    for row in rows:
                        stream.write(json.dumps(row)+'\n')
            write_json(folder/'result.json', result)
        return result


def sample_certified_scenario(robot, clean, suite, task, episode, master=700, *, output=None, max_trials=64,
                              candidate_filter=None,candidate_acceptor=None,candidate_source=None,
                              protect_reference_postures=True):
    from collision_guardian.vendor.encore.tools.floating_board_scenarios import (GeometryValidator, V1_SAMPLING_POLICY,
                                               PARK, board_rotation, derived_rng)
    clean = Path(clean)
    if not 1 <= max_trials <= 256:
        raise ValueError('max_trials must be 1..256')
    scenario = dict(schema=SCHEMA, status='INJECTION_FAILED', reason=None,
        suite=suite, task=task, episode=episode, master_seed=master,
        sampling_policy=dict(V1_SAMPLING_POLICY), runtime_pose_policy='fixed_reference',
        candidates_checked=0, rejections=[], reference_tolerance_m=.02,
        max_candidates=max_trials)
    required = [clean/name for name in ('reference_steps.jsonl','commands.jsonl',
        'private_reference_states.npz','results.jsonl','initial_pair.json')]
    if not all(p.is_file() for p in required):
        scenario['reason'] = 'UNUSABLE_CLEAN_REFERENCE'
        return scenario
    results = read_rows(clean/'results.jsonl')
    if not results or results[-1].get('benchmark_success') is not True:
        scenario['reason'] = 'CLEAN_TASK_NOT_SUCCESSFUL'
        return scenario
    trace = read_rows(clean/'reference_steps.jsonl')
    if not trace or any(row.get('native_action') is None for row in trace[1:]):
        scenario['reason'] = 'REFERENCE_ACTION_TAPE_UNAVAILABLE'
        return scenario
    output = Path(output) if output is not None else clean.parent/'private_certification'
    output.mkdir(parents=True, exist_ok=False)
    source_sha = {str(p.resolve()):digest_file(p) for p in required}
    rng, seed = derived_rng(master, suite, task, episode)
    scenario['seed'] = seed
    verifier = NativeTaskVerifier(robot, clean)
    validator = verifier.geometry
    try:
        specifications=(candidate_source(verifier,rng) if candidate_source is not None else
                        candidate_specs(verifier.trace,verifier.commands,rng,geometry=validator,arrays=verifier.arrays))
        for number,spec in enumerate(specifications,1):
            if number > max_trials:
                break
            scenario['candidates_checked'] = number
            row = verifier.trace[spec['activation_index']]
            command = verifier.commands[spec['command_id']]
            validator.resize(spec['board_size_m'])
            verifier.preparer.prepare(spec['activation_index'], spec['center'], spec['quat_wxyz'])
            if validator.overlaps():
                scenario['rejections'].append(dict(candidate=number, reason='INITIAL_OVERLAP', size_m=spec['board_size_m']))
                continue
            if validator.goal_overlaps(command['goal'], row['eef'], row.get('carried_bodies', []), command['rotation']):
                scenario['rejections'].append(dict(candidate=number, reason='GOAL_VOLUME_BLOCKED', size_m=spec['board_size_m']))
                continue
            
            
            future_hit = None
            for later in verifier.commands.values():
                if later['step_start'] < command['step_end']:
                    continue
                end_row = next((r for r in reversed(verifier.trace)
                                if r['sim_steps'] == later['step_end']), None)
                if end_row is None:
                    continue
                validator.restore_step(verifier.arrays, end_row['state_index'])
                validator.pin(spec['center'], spec['quat_wxyz'])
                from collision_guardian.vendor.encore.tools.floating_board_scenarios import moving_robot
                hits = [h for h in validator.overlaps(clearance=0.) if
                        moving_robot(h['body']) or h['body'] in end_row.get('carried_bodies', [])]
                if hits:
                    future_hit = dict(command_id=later['command_id'], contacts=hits)
                    break
            if future_hit and protect_reference_postures:
                scenario['rejections'].append(dict(candidate=number, reason='FUTURE_GOAL_CONFIGURATION_BLOCKED',
                    size_m=spec['board_size_m'], details=future_hit))
                continue
            trial = output/f'trial_{number:03d}'
            preliminary=candidate_filter(verifier,spec) if candidate_filter is not None else None
            if preliminary is not None and not preliminary.get('verified'):
                record=output/f'rejected_{number:03d}_native.json'
                write_json(record,preliminary)
                scenario['rejections'].append(dict(candidate=number,reason=preliminary['reason'],
                    size_m=spec['board_size_m'],details_file=str(record.resolve())))
                continue
            proof = verifier.verify(spec, trial)
            if preliminary is not None:write_json(trial/'original_native_probe.json',preliminary)
            if not proof['verified']:
                scenario['rejections'].append(dict(candidate=number, reason=proof['reason'],
                    size_m=spec['board_size_m'], details_file=str((trial/'result.json').resolve())))
                continue
            reference = dict(command_id=spec['command_id'], command_step=int(row['sim_steps']-command['step_start']),
                sim_steps=row['sim_steps'], eef=row['eef'], goal=command['goal'], rotation=command['rotation'],
                motion_direction=(np.asarray(command['goal'])-command['start']).tolist(),
                intercept_step=verifier.trace[spec['intercept_index']]['sim_steps'],
                motion_length_m=spec['motion_length_m'], activation_fraction=spec['activation_fraction'],
                intercept_fraction=spec['intercept_fraction'], carried_bodies=row.get('carried_bodies', []),
                qpos=verifier.arrays['qpos'][row['state_index']].tolist(),
                qvel=verifier.arrays['qvel'][row['state_index']].tolist())
            scenario.update(status='READY', reason=None, candidate=number,
                board_size_m=spec['board_size_m'], center=spec['center'], quat_wxyz=spec['quat_wxyz'],
                normal=spec['normal'], reference=reference,
                geometry_audit=dict(goal_volume_check='PASSED', insertion_clearance_m=.002,
                                    goal_space_margin_m=0.,
                                    reference_end_posture_required=protect_reference_postures,
                                    reference_end_posture_conflict=future_hit),
                verified_detour=dict(verified=True, verified_modes=[proof['route']['mode']],
                    task_completed=True, clearance_m=ROUTE_CLEARANCE_M,
                    recorded_replay=dict(path=str(trial.resolve()))))
            identity = scene_identity(scenario)
            proof['scene_identity_sha256'] = identity
            write_json(trial/'result.json', proof)
            evidence = {str(p.resolve()):digest_file(p) for p in trial.iterdir() if p.is_file()}
            scenario['certification'] = dict(schema=CERTIFICATE_SCHEMA,
                scene_identity_sha256=identity, source_sha256=source_sha,
                artifacts=evidence, evidence_file=str((trial/'result.json').resolve()),
                initial_fingerprint=json.loads((clean/'initial_pair.json').read_text())['fingerprint'],
                physical_model_sha256=physical_model_signature(validator.sim.model),
                **{k:proof[k] for k in ('physical_contact_samples','max_contact_force_n',
                    'retreat_executed','route_executed','official_task_success','full_arm_audited',
                    'unexpected_contacts','post_retreat_board_contacts','stop_delay_s')})
            if not certified_scene_valid(scenario, verify_artifacts=True):
                raise RuntimeError('generated certificate failed independent validation')
            if candidate_acceptor is not None:
                acceptance=candidate_acceptor(scenario,trial,proof)
                if not acceptance.get('verified'):
                    scenario['status']='INJECTION_FAILED'
                    scenario['rejections'].append(dict(candidate=number,reason=acceptance['reason'],
                        size_m=spec['board_size_m'],details=acceptance))
                    continue
                scenario['strict_control']=acceptance
            break
        if scenario['status'] != 'READY':
            scenario['reason'] = 'NO_TASK_CERTIFIED_CANDIDATE'
    finally:
        verifier.close()
        validator.pin(PARK, [1.,0.,0.,0.])
    scenario['sha256'] = hashlib.sha256(json.dumps(scenario, sort_keys=True).encode()).hexdigest()
    write_json(output/'sampling.json', scenario)
    return scenario


def revalidate_activation(robot, scene, output, *, context=None):
    




    import copy
    import random
    from heron.robot.libero import LiberoRobot
    from collision_guardian.vendor.encore.tools.collision_scenarios import save_snapshot
    from collision_guardian.vendor.encore.tools.floating_board_scenarios import fixture_xml, board_rotation
    from collision_guardian.vendor.encore.tools.output_paths import resolve_archived_path
    from collision_guardian.vendor.encore.tools.floating_board_detours import controller_snapshot

    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    sim = robot.env.env.sim
    untouched = {name:np.asarray(getattr(sim.data,name)).copy() for name in
                 ('qpos','qvel','act','ctrl','mocap_pos','mocap_quat','qacc_warmstart')}
    original_time, original_steps = float(sim.data.time), robot.sim_steps
    controller_before = controller_snapshot(robot)
    numpy_before, python_before = np.random.get_state(), random.getstate()
    env_rng = getattr(robot.env.env,'rng',None)
    env_rng_before = copy.deepcopy(env_rng.bit_generator.state) if env_rng is not None else None
    snapshot_file = output/'activation_snapshot.json'
    snapshot = save_snapshot(robot, snapshot_file)
    clone = verifier = None
    try:
        source = next(resolve_archived_path(path) for path in scene['certification']['source_sha256']
                      if Path(path).name == 'reference_steps.jsonl')
        clean = source.parent
        config = copy.deepcopy(robot.cfg)
        config.libero.record_every = 0
        config.libero.guardian_overhead = True
        clone = LiberoRobot(config, xml_processor=fixture_xml)
        clone_sim = clone.env.env.sim
        clone_sim.model.body_pos[:] = sim.model.body_pos
        clone_sim.model.body_quat[:] = sim.model.body_quat
        clone.table_z = clone.cfg.table_z = robot.table_z
        verifier = NativeTaskVerifier(clone, clean, stop_delay_s=scene['certification']['stop_delay_s'])
        if context is not None:
            verifier.commands[scene['reference']['command_id']]['start'] = list(context['start'])
        index = next(i for i,row in enumerate(verifier.trace) if row['sim_steps']==scene['reference']['sim_steps'])
        row = verifier.trace[index]
        state_index = row['state_index']
        recorded = verifier.arrays
        arrays = {name:recorded[name].copy() for name in recorded.files}
        recorded.close()
        verifier.arrays = verifier.preparer.arrays = arrays
        for name,value in untouched.items():
            arrays[name][state_index] = value
        if 'integration_state' not in arrays:
            arrays['integration_state']=np.tile(snapshot['integration_state'],(len(arrays['time']),1))
        arrays['integration_state'][state_index]=snapshot['integration_state']
        arrays['time'][state_index] = original_time
        carried = scene['reference'].get('carried_bodies',[])
        verifier.trace[index] = dict(row,sim_steps=original_steps,
            eef=robot.get_cartesian('arm').tolist(),gripper_command=float(robot._grip_cmd),
            native_controller_state=controller_before,scene_contacts=scene_contacts(robot,carried))
        rotation,_ = board_rotation(scene['normal'])
        spec = dict(activation_index=index,command_id=scene['reference']['command_id'],
            center=scene['center'],normal=scene['normal'],quat_wxyz=scene['quat_wxyz'],
            board_size_m=scene['board_size_m'],rotation=rotation.tolist())
        verifier.geometry.resize(scene['board_size_m'])
        if physical_model_signature(clone_sim.model) != physical_model_signature(sim.model):
            raise ShadowRejected('ACTIVATION_CLONE_MODEL_MISMATCH')
        proof = verifier.verify(spec, output/'witness')
        if not proof['verified']:
            write_json(output/'revalidation.json',dict(verified=False,reason=proof['reason']))
            return None
        actual = copy.deepcopy(scene)
        actual['reference'].update(eef=robot.get_cartesian('arm').tolist(),sim_steps=original_steps,
                                   qpos=untouched['qpos'].tolist(),qvel=untouched['qvel'].tolist())
        identity = scene_identity(actual)
        proof.update(scene_identity_sha256=identity)
        evidence_file = output/'witness/result.json'
        write_json(evidence_file,proof)
        artifacts = {str(p.resolve()):digest_file(p) for p in (output/'witness').iterdir() if p.is_file()}
        artifacts[str(snapshot_file.resolve())] = digest_file(snapshot_file)
        observation_file=Path(snapshot['observation_npz'])
        artifacts[str(observation_file.resolve())]=digest_file(observation_file)
        actual['certification'] = dict(scene['certification'],scene_identity_sha256=identity,
            artifacts=artifacts,evidence_file=str(evidence_file.resolve()),
            actual_activation_revalidated=True,
            **{k:proof[k] for k in ('physical_contact_samples','max_contact_force_n',
                'retreat_executed','route_executed','official_task_success','full_arm_audited',
                'unexpected_contacts','post_retreat_board_contacts')})
        actual.pop('sha256',None)
        actual['sha256'] = hashlib.sha256(json.dumps(actual,sort_keys=True).encode()).hexdigest()
        if not certified_scene_valid(actual, verify_artifacts=True):
            raise RuntimeError('actual activation certificate failed validation')
        write_json(output/'scenario.actual.json',actual)
        write_json(output/'revalidation.json',dict(verified=True,
            scenario=str((output/'scenario.actual.json').resolve()),fixed_obstacle=True))
        return output/'scenario.actual.json'
    finally:
        if verifier is not None:
            verifier.close()
        if clone is not None:
            clone.shutdown()
        np.random.set_state(numpy_before)
        random.setstate(python_before)
        if env_rng_before is not None:
            env_rng.bit_generator.state = env_rng_before
        unchanged = (robot.sim_steps == original_steps and float(sim.data.time) == original_time and
                     all(np.array_equal(getattr(sim.data,name),value) for name,value in untouched.items()) and
                     controller_snapshot(robot) == controller_before)
        write_json(output/'live_state_guard.json',dict(unchanged=unchanged,sim_steps=original_steps,
                   sim_time_s=original_time,physics_in_private_clone_only=True,rng_restored=True))
        if not unchanged:
            raise RuntimeError('private activation validation changed live state')
