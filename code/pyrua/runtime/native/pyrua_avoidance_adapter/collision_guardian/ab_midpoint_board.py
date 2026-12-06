




from __future__ import annotations

from collections import Counter
import numpy as np

from .common import identity, write_json

POLICY = 'ab-midpoint-v1'
SCHEMA = 'pyrua-ab-midpoint-board-v1'
WIDTH_M, THICKNESS_M = .20, .003
TOP_ABOVE_TCP_M = .07
GOAL_MARGIN_M = .02
TABLE_CLEARANCE_M = .01
TRIGGER_DISTANCE_M, CLEARANCE_M = .02, 0.
MIN_HEIGHT_M = .001
SEED_HEIGHT_M = .001
GEOMETRY_POLICY = 'transport-first-table-base-v9'


def head_width(robot):
    




    from .gt_state import geometry_state
    from .live_geometry import _geometry_corners_from_context
    geometry = geometry_state(robot)
    model, data = robot.env.env.sim.model, robot.env.env.sim.data
    points = []
    for geom in geometry['tool_collision_geom_ids']:
        if int(model.geom_type[geom]) == 7:
            mesh = int(model.geom_dataid[geom])
            first, count = int(model.mesh_vertadr[mesh]), int(model.mesh_vertnum[mesh])
            vertices = np.asarray(model.mesh_vert[first:first+count], float)
            rotation = np.asarray(data.geom_xmat[geom], float).reshape(3, 3)
            points.append(vertices @ rotation.T + data.geom_xpos[geom])
        else:
            points.append(_geometry_corners_from_context(model, data, geom))
    if not points:
        raise ValueError('EEF_HEAD_GEOMETRY_UNAVAILABLE')
    local = (np.concatenate(points)-robot.get_cartesian()) @ robot.get_tool_rotation()
    extents = np.ptp(local, axis=0)
    width = float(max(extents[:2]))
    if not np.isfinite(width) or width <= 0:
        raise ValueError('INVALID_EEF_HEAD_WIDTH')
    return width, extents.tolist()


def select_segment(initial_eef, a, b, width):
    
    start, source, goal = (np.asarray(value, float)[:2] for value in (initial_eef, a, b))
    pre_midpoint = (start+source)/2
    pre_goal_distance = float(np.linalg.norm(pre_midpoint-goal))
    pre_length = float(np.linalg.norm(source-start))
    ab_length = float(np.linalg.norm(goal-source))
    half_width = float(width)/2
    threshold = half_width+GOAL_MARGIN_M
    result = dict(pre_center_xy=pre_midpoint.tolist(),
                  pre_goal_distance_m=pre_goal_distance, ab_length_m=ab_length,
                  post_goal_distance_m=ab_length/2,
                  eef_head_width_m=float(width), eef_head_half_width_m=half_width,
                  goal_margin_m=GOAL_MARGIN_M,
                  distance_threshold_m=threshold)
    if ab_length/2 > threshold:
        phase, p, q = 'POST_GRASP', source, goal
    elif pre_goal_distance > threshold and pre_length >= .001:
        phase, p, q = 'PRE_GRASP', start, source
    else:
        return dict(result, status='SKIPPED', reason='CLOSE_TRANSFER_NO_PRE_GRASP_SPACE', phase=None)
    from .vendor.encore.tools.floating_board_scenarios import board_rotation
    normal = np.r_[(q-p)/np.linalg.norm(q-p), 0.]
    rotation, quat = board_rotation(normal)
    return dict(result, status='READY', reason=None, phase=phase,
                segment_start_xy=p.tolist(), segment_end_xy=q.tolist(),
                center_xy=((p+q)/2).tolist(), normal=normal.tolist(),
                rotation=rotation.tolist(), quat_wxyz=quat.tolist())


def build_scene(robot):
    
    from .gt_state import goal_entities

    inner = robot.env.env
    goal = (getattr(inner, 'parsed_problem', None) or {}).get('goal_state', [])
    scene = dict(schema=SCHEMA, policy=POLICY, status='UNSUPPORTED',
                 goal_state=goal, width_m=WIDTH_M, thickness_m=THICKNESS_M,
                 top_above_tcp_m=TOP_ABOVE_TCP_M, table_clearance_m=TABLE_CLEARANCE_M,
                 height_policy='table-plus-1cm-to-tcp-plus-7cm',
                 trigger_distance_m=TRIGGER_DISTANCE_M, clearance_m=CLEARANCE_M,
                 geometry_policy=GEOMETRY_POLICY, min_height_m=MIN_HEIGHT_M,
                 seed_height_m=SEED_HEIGHT_M,
                 height_anchors=['tcp'],
                 direction_policy='fixed-selected-segment-normal',
                 coordinate_frame='libero-world', gt_private=True)
    sources, destinations = goal_entities(goal, 'source'), goal_entities(goal, 'destination')
    try:
        if len(sources) != 1 or len(destinations) != 1:
            raise ValueError('REQUIRES_ONE_PICK_AND_PLACE_GOAL')
        payload, receiver = next(iter(sources)), next(iter(destinations))
        if payload not in inner.objects_dict:
            raise ValueError('SOURCE_IS_NOT_A_MOVABLE_OBJECT')
        a = np.asarray(inner.object_states_dict[payload].get_geom_state()['pos'], float).copy()
        b = np.asarray(inner.object_states_dict[receiver].get_geom_state()['pos'], float).copy()
        if a.shape != (3,) or b.shape != (3,) or not np.isfinite([a, b]).all():
            raise ValueError('INVALID_ENDPOINT_POSITION')
        initial_eef = np.asarray(robot.get_cartesian(), float).copy()
        if initial_eef.shape != (3,) or not np.isfinite(initial_eef).all():
            raise ValueError('INVALID_INITIAL_EEF')
        width, extents = head_width(robot)
        body = int(inner.obj_body_id[payload])
        body_name = inner.sim.model.body(body).name
        scene.update(payload=body_name,
                     payload_entity=payload, receiver=receiver,
                     receiver_kind=inner.object_states_dict[receiver].object_state_type,
                     S=initial_eef.tolist(), A=a.tolist(), B=b.tolist(),
                     eef_head_extents_eef_m=extents,
                     eef_head_width_source='actual-gripper-collision-vertices-max-transverse-extent',
                     **select_segment(initial_eef, a, b, width))
    except (KeyError, ValueError) as exc:
        scene['reason'] = str(exc)
    scene['sha256'] = identity(scene)
    return scene


def board_pose(scene, tcp_z, table_z):
    
    bottom = float(table_z)+TABLE_CLEARANCE_M
    top = float(tcp_z)+TOP_ABOVE_TCP_M
    if not np.isfinite([bottom, top]).all() or bottom >= top or tcp_z < bottom:
        raise ValueError('TCP_BELOW_BOARD_VERTICAL_RANGE')
    return [*scene['center_xy'], (bottom+top)/2], [WIDTH_M, THICKNESS_M, top-bottom]


def approach_gap(scene, tool_points, payload_points):
    points = np.concatenate([np.asarray(tool_points, float).reshape(-1, 3),
                             np.asarray(payload_points, float).reshape(-1, 3)])
    if not len(points) or not np.isfinite(points).all():
        raise ValueError('MOVING_COLLISION_GEOMETRY_UNAVAILABLE')
    center = np.r_[scene['center_xy'], 0.]
    signed_front = float(np.max((points-center) @ np.asarray(scene['normal'])))
    return -THICKNESS_M/2 - signed_front


def fit_height(validator, scene, tcp_z, table_z):
    




    from .vendor.encore.tools.floating_board_scenarios import PARK
    floor = float(table_z)+TABLE_CLEARANCE_M
    low, high = max(floor, tcp_z-SEED_HEIGHT_M/2), tcp_z+SEED_HEIGHT_M/2
    requested_low, requested_high = floor, tcp_z+TOP_ABOVE_TCP_M
    count = 0
    last_hits = []
    def probe(bottom, top):
        nonlocal count, last_hits
        count += 1
        center = [*scene['center_xy'], (bottom+top)/2]
        size = [WIDTH_M, THICKNESS_M, top-bottom]
        validator.resize(size)
        validator.pin(center, scene['quat_wxyz'])
        last_hits = validator.overlaps(clearance=CLEARANCE_M)
        return not last_hits
    try:
        if tcp_z < floor or not probe(low, high):
            validator.pin(PARK, [1., 0., 0., 0.])
            return dict(clear=False, hits=last_hits, queries=count)
        if probe(low, requested_high):
            high = requested_high
        else:
            good, bad = high, requested_high
            while bad-good > .001:
                middle = (good+bad)/2
                if probe(low, middle): good = middle
                else: bad = middle
            high = good
        if probe(requested_low, high):
            low = requested_low
        else:
            bad, good = requested_low, low
            while good-bad > .001:
                middle = (good+bad)/2
                if probe(middle, high): good = middle
                else: bad = middle
            low = good
        if not probe(low, high):
            raise RuntimeError('NONMONOTONIC_BOARD_HEIGHT_QUERY')
        if high-low < MIN_HEIGHT_M:
            validator.pin(PARK, [1., 0., 0., 0.])
            return dict(clear=False, hits=[], queries=count,
                        reason='VERTICAL_FREE_INTERVAL_TOO_SMALL')
        distances = validator.distances()
        return dict(clear=True, center=[*scene['center_xy'], (low+high)/2],
                    size=[WIDTH_M, THICKNESS_M, high-low], queries=count,
                    distances=distances, clearance_min_m=min((d for _, d in distances), default=None))
    except BaseException:
        validator.pin(PARK, [1., 0., 0., 0.])
        raise


def position_trigger(scene, eef, points):
    
    values = np.asarray(points, float).reshape(-1, 3)
    if not len(values): values = np.asarray(eef, float).reshape(1, 3)
    signed = (values[:, :2]-np.asarray(scene['center_xy'])) @ np.asarray(scene['normal'])[:2]
    lower, upper = float(np.min(signed)), float(np.max(signed))
    distance = max(0., lower, -upper)
    return dict(ready=distance <= TRIGGER_DISTANCE_M, plane_distance_m=distance,
                tool_signed_range_m=[lower, upper])


def placement_direction(scene, measured_motion=None, action=None):
    
    return scene['normal'], scene['rotation'], scene['quat_wxyz']


class MidpointBoardInjector:
    strict = False

    def __init__(self, robot, out, scene, event):
        from .board_substeps import BoardSubsteps
        from .vendor.encore.tools.floating_board_scenarios import GeometryValidator
        self.robot, self.scenario, self.event = robot, scene, event
        self.status = 'ARMED' if scene['status'] == 'READY' else scene['status']
        self.reason = scene.get('reason')
        self.placed = False
        self.insertion_step = self.first_contact_step = None
        self.selected_center = self.selected_size = self.trigger_state = None
        self.selected_anchor = self.selected_normal = self.selected_quat = None
        self.previous_eef = self.action_start = self.trigger_decision = None
        self.source_grasp_seen = False
        self.insertion_clearance_min_m = None
        self.geometry_rejections = self.activation_boundary_attempts = self.height_fit_queries = 0
        self.rejection_bodies, self.reason_counts = Counter(), Counter()
        self.block_verified = False
        self.block_evidence = None
        self.block_streak = 0
        self.last_block_step = None
        self.opposing_contact_steps = 0
        self.validator = GeometryValidator(robot)
        self.audit = BoardSubsteps(robot, out, self)
        write_json(out/'ab_midpoint_scene.json', scene, exclusive=True)
        self.event('OBJECT_BOARD_ARMED' if self.status == 'ARMED' else
                   'OBJECT_BOARD_SKIPPED' if self.status == 'SKIPPED' else 'OBJECT_BOARD_UNSUPPORTED',
                   activation_mode=POLICY, geometry_policy=GEOMETRY_POLICY,
                   scenario_sha256=scene['sha256'], reason=self.reason, phase=scene.get('phase'))

    def before_step(self, current):
        pass

    def decision(self, reason, **values):
        self.reason_counts[reason] += 1
        self.trigger_decision = dict(ready=reason == 'POSITION_READY', reason=reason,
                                     native_step=int(self.robot.sim_steps), **values)

    def height_anchors(self, eef):
        return [('tcp', float(eef[2]))]

    def before_action(self, action, context):
        eef = np.asarray(self.robot.get_cartesian(), float).copy()
        self.action_start = eef
        if self.status != 'ARMED': return
        from .gt_state import geometry_state
        from .vendor.encore.tools.floating_board_scenarios import PARK
        geometry = geometry_state(self.robot)
        hold = geometry['hold']
        target_held = bool(hold.get('confirmed') and self.scenario['payload'] in hold.get('bodies', []))
        self.source_grasp_seen |= target_held
        if self.scenario['phase'] == 'PRE_GRASP':
            if self.source_grasp_seen:
                self.status, self.reason = 'NOT_TRIGGERED', 'SOURCE_GRASPED_BEFORE_PRE_INSERTION'
                self.decision(self.reason)
                self.event('OBJECT_BOARD_NOT_TRIGGERED', reason=self.reason, phase='PRE_GRASP')
                return
            if hold.get('confirmed'):
                self.decision('WAITING_FOR_EMPTY_GRIPPER')
                return
        elif not target_held:
            self.decision('WAITING_FOR_SOURCE_GRASP')
            return
        trigger = position_trigger(self.scenario, eef, geometry['tool_points_world'])
        if not trigger['ready']:
            self.decision('WAITING_FOR_MIDPOINT', **{k:v for k,v in trigger.items() if k!='ready'})
            return
        normal, rotation, quat = placement_direction(self.scenario)
        placement = dict(self.scenario, normal=normal, rotation=rotation, quat_wxyz=quat)
        self.activation_boundary_attempts += 1
        candidates = []
        for anchor, height in self.height_anchors(eef):
            fitted = fit_height(self.validator, placement, height, self.robot.table_z)
            self.height_fit_queries += fitted['queries']
            if fitted['clear']:
                candidates.append((anchor, fitted))
                self.validator.pin(PARK, [1.,0.,0.,0.])
            else:
                self.geometry_rejections += 1
                self.rejection_bodies.update({hit['body'] for hit in fitted['hits']})
        if not candidates:
            self.decision('WAITING_FOR_NONPENETRATING_HEIGHT', **{k:v for k,v in trigger.items() if k!='ready'})
            return
        anchor, fitted = max(candidates, key=lambda entry: entry[1]['size'][2])
        self.validator.resize(fitted['size'])
        self.validator.pin(fitted['center'], quat)
        self.selected_center, self.selected_size = fitted['center'], fitted['size']
        self.selected_anchor, self.selected_normal, self.selected_quat = anchor, normal, quat
        self.insertion_clearance_min_m = fitted['clearance_min_m']
        self.placed, self.status, self.insertion_step = True, 'ACTIVATED', int(self.robot.sim_steps)
        self.trigger_state = dict(tcp_xyz=eef.tolist(), hold_gt=hold, phase=self.scenario['phase'])
        self.decision('POSITION_READY', **{k:v for k,v in trigger.items() if k!='ready'})
        self.event('BOARD_INSERTED', activation_mode=POLICY, geometry_policy=GEOMETRY_POLICY,
                   center=self.selected_center, board_size_m=self.selected_size,
                   normal=normal, quat_wxyz=quat, height_anchor=anchor,
                   S=self.scenario['S'], A=self.scenario['A'], B=self.scenario['B'],
                   phase=self.scenario['phase'], trigger=self.trigger_decision,
                   height_policy=self.scenario['height_policy'],
                   bottom_table_gap_m=self.selected_center[2]-self.selected_size[2]/2-self.robot.table_z,
                   activation_hold_gt=geometry['hold'], activation_recovery_phase=context.get('recovery_phase','PROGRAM'),
                   insertion_clearance_min_m=self.insertion_clearance_min_m,
                   affects_next_control_step=self.insertion_step+1, task_certified=False)

    def after_action(self, action, context, outcome):
        
        if not self.placed or self.action_start is None: return
        step = int(context['native_step'])
        if step == self.last_block_step: return
        if self.last_block_step is not None and step != self.last_block_step+1: self.block_streak = 0
        self.last_block_step = step
        contacts = self.audit.control_contacts.get(step, {})
        motion = np.asarray(action, float)[:3]
        magnitude = float(np.linalg.norm(motion))
        direction = motion/max(magnitude, 1e-12)
        forward = float((np.asarray(self.robot.get_cartesian())-self.action_start) @ direction)
        force = np.asarray(contacts.get('summed_moving_force_world', [0.,0.,0.]))
        opposing = -float(force @ direction)/max(contacts.get('moving_substeps',0),1)
        opposing_contact = contacts.get('moving_substeps',0)>0 and opposing>=.1
        self.opposing_contact_steps += int(opposing_contact)
        stalled = opposing_contact and magnitude>.05 and forward<.002 and context.get('recovery_phase','PROGRAM')=='PROGRAM'
        self.block_streak = self.block_streak+1 if stalled else 0
        if not self.block_verified and self.block_streak>=2:
            self.block_verified = True
            self.block_evidence = dict(step=step, first_step=step-self.block_streak+1,
                policy='post-insertion-contact-stall-observation-v1',
                actual_forward_m=forward, commanded_direction_world=direction.tolist(),
                motion_kind='upward' if direction[2]>.5 else 'downward' if direction[2]<-.5 else 'horizontal',
                mean_opposing_force_n=opposing, current_contacts=contacts)
            self.event('BOARD_BLOCK_OBSERVED', **self.block_evidence)

    def finalize(self):
        if self.status!='ARMED': return
        self.status='NOT_TRIGGERED'
        self.reason=('NO_NONPENETRATING_HEIGHT' if self.geometry_rejections else
                     'SOURCE_NEVER_GRASPED' if self.scenario['phase']=='POST_GRASP' and not self.source_grasp_seen
                     else 'MIDPOINT_NOT_REACHED')
        self.event('OBJECT_BOARD_NOT_TRIGGERED',reason=self.reason,
                   reason_counts=dict(self.reason_counts),blocking_bodies=dict(self.rejection_bodies))

    def summary(self):
        return dict(status=self.status,reason=self.reason,placed=self.placed,
            insertion_step=self.insertion_step,first_contact_step=self.first_contact_step,
            center=self.selected_center,board_size_m=self.selected_size,
            activation_mode=POLICY,geometry_policy=GEOMETRY_POLICY,scenario_sha256=self.scenario['sha256'],
            S=self.scenario.get('S'),A=self.scenario.get('A'),B=self.scenario.get('B'),
            phase=self.scenario.get('phase'),center_xy=self.scenario.get('center_xy'),
            eef_head_width_m=self.scenario.get('eef_head_width_m'),
            eef_head_half_width_m=self.scenario.get('eef_head_half_width_m'),
            distance_threshold_m=self.scenario.get('distance_threshold_m'),
            source_grasp_seen=self.source_grasp_seen,
            normal=self.selected_normal,quat_wxyz=self.selected_quat,height_anchor=self.selected_anchor,
            height_policy=self.scenario.get('height_policy'),
            bottom_table_gap_m=(self.selected_center[2]-self.selected_size[2]/2-self.robot.table_z
                                if self.selected_center is not None else None),
            trigger=self.trigger_decision,trigger_state=self.trigger_state,
            insertion_clearance_min_m=self.insertion_clearance_min_m,
            activation_boundary_attempts=self.activation_boundary_attempts,
            insertion_clearance_rejections=self.geometry_rejections,
            clearance_rejection_bodies=dict(self.rejection_bodies),
            trigger_reason_counts=dict(self.reason_counts),height_fit_queries=self.height_fit_queries,
            contact_observed=self.first_contact_step is not None,opposing_contact_steps=self.opposing_contact_steps,
            stall_observed=self.block_verified,stall_evidence=self.block_evidence,
            block_metric='post-insertion-observation-only',substep_audit=self.audit.summary(),task_certified=False)
