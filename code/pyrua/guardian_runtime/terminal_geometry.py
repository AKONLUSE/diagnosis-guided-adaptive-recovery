




from copy import deepcopy
from functools import wraps
import math

import numpy as np

ORIGINALS = {}
PROMPT_ORIGINALS = {}
GUIDANCE = '''MEASURED RECOVERY GEOMETRY
With no possible cargo and a current preferred candidate, use the existing
regrasp skill with the supplied target_id and width_m=0.0. It opens empty
fingers before approach, uses the measured pose, closes, lifts and checks
object motion. This native gripper is binary: width_m >= 0.025 is OPEN and
width_m < 0.025 is CLOSE. Use 0.0 to close and 0.08 to open. The measured
object span is geometry, not a width command. A closed-finger approach is
not a new grasp.
At takeover or after a lift, a closed command with unconfirmed holding is
possible cargo. Keep the grip, use verify_hold(distance=.02) with a clear
direction, then inspect both cameras. Restart a grasp only after measured
empty fingers or when the hand is already open. Continue carry/place when
holding is verified. Open verified cargo only as part of placement.
When a vertical pinch is blocked, use a fresh MEASURED_OBSTACLE_SIDE_TILT
candidate if available. Its candidate_index is relative to the same target_id.
The candidate changes wrist orientation and aligns the finger pads with the
measured target cross-section. Approach
and lift still need the existing motion and attachment checks.
Initial support can be an elevated surface, not the global table. Read
initial_source_support and placement.base_support_known before using a base
height. An unknown base must remain unknown.
For confirmed cargo, inspect skill_runtime.carry_geometry. object_xyz is an
OBJECT center goal; xyz is a TCP goal. A rim grasp can place the object several
centimeters away from the TCP. Candidate yaw rotations preserve the upright
axis and account for the measured object/tool offset. They are not proof of
reachability or collision clearance: inspect current geometry and use existing
bounded carry/place skills or staged api.move calls. Keep grip and reobserve
after rotation; do not bypass attachment checks. On a stalled carry, repeatedly
raising the same pose or submitting nearly the same TCP endpoint is not a
replan. Consider a different measured pose and receiver hover height, with an
observed clear path. No tool move or candidate is task completion.
END MEASURED RECOVERY GEOMETRY

'''


def proper_rotation(value):
    try:
        r = np.asarray(value, float)
        if r.shape == (3, 3) and np.isfinite(r).all() and np.linalg.norm(r.T @ r-np.eye(3)) < .01 and abs(np.linalg.det(r)-1) < .01:
            return r
    except (TypeError, ValueError):
        pass
    return None


def measured_initial_support(source, context):
    
    unknown = dict(status='UNKNOWN', z=None, source='initial public RGB-D support ring', contact_proven=False)
    p = np.asarray(source, float); cloud = np.asarray(context, float)
    if p.ndim != 2 or cloud.ndim != 2 or p.shape[1:] != (3,) or cloud.shape[1:] != (3,) or len(p) < 40:
        return unknown
    p = p[np.isfinite(p).all(1)]; cloud = cloud[np.isfinite(cloud).all(1)]
    if len(p) < 40 or len(cloud) < 60:
        return unknown
    lo, hi = np.quantile(p, [.02, .98], axis=0); center = (lo+hi)/2
    outside = np.linalg.norm(np.maximum(np.maximum(lo[:2]-cloud[:,:2], cloud[:,:2]-hi[:2]), 0), axis=1)
    q = cloud[(outside >= .004) & (outside <= .04) & (cloud[:,2] <= lo[2]+.004) & (cloud[:,2] >= lo[2]-.30)]
    if len(q) < 60:
        return unknown
    bins = np.floor(q[:,2]/.004).astype(int)
    values, counts = np.unique(bins, return_counts=True)
    candidates = []
    for bucket, count in zip(values, counts):
        if count < max(35, .08*len(q)):
            continue
        band = q[np.abs(q[:,2]-(bucket+.5)*.004) <= .004]
        if len(band) < 60:
            continue
        fit = np.linalg.lstsq(np.c_[band[:,:2], np.ones(len(band))], band[:,2], rcond=None)[0]
        residual = np.abs(band[:,2]-np.c_[band[:,:2], np.ones(len(band))]@fit)
        sectors = len(set((band[:,0] >= center[0]).astype(int)+2*(band[:,1] >= center[1]).astype(int)))
        spread = np.ptp(band[:,:2], axis=0)
        z = float(np.r_[center[:2], 1.]@fit)
        if np.linalg.norm(fit[:2]) > .15 or np.quantile(residual, .9) > .004 or sectors < 2:
            continue
        if np.any(spread < .7*(hi[:2]-lo[:2])) or z > lo[2]+.004:
            continue
        candidates.append(dict(status='MEASURED_LOCAL_SUPPORT_PLANE', z=z, points=len(band),
            sectors=sectors, plane=fit.tolist(), residual_p90_m=float(np.quantile(residual,.9)),
            source='initial public RGB-D support ring', contact_proven=False))
    return max(candidates, key=lambda row:row['z']) if candidates else unknown


def rigid_offset(offset, previous_rotation, current_rotation):
    return current_rotation @ previous_rotation.T @ np.asarray(offset, float)


def grasp_parameters(width_m, lift_m):
    width = float(width_m)
    if not math.isfinite(width) or not 0.0 <= width < .025:
        raise ValueError('Closing skill requires width_m in [0, 0.025). This native gripper treats 0.025 and above as OPEN. Use width_m=0.0 to close.')
    lift = float(lift_m)
    if not .03 <= lift <= .12:
        raise ValueError('lift must be 3 to 12 cm')
    return width, lift


def tilted_pinch(candidate, points, target_points, table):
    
    rotation = proper_rotation(candidate.get('rotation'))
    if rotation is None or rotation[2, 2] > -.98:
        return None
    position = np.asarray(candidate['xyz'], float)
    angle = math.radians(15)
    local = (points - position) @ rotation
    near_hand = (np.abs(local[:, 0]) < .055) & (-local[:, 2] > .04) & (-local[:, 2] < .18)
    across = local[near_hand, 1]
    counts = [int(np.count_nonzero((sign * across > .06) & (sign * across < .15)))
              for sign in (-1, 1)]
    occupied = max(counts)
    if occupied < 80 or occupied < 2.5 * max(min(counts), 1):
        return None
    sign = -1 if counts[1] > counts[0] else 1
    sine, cosine = math.sin(sign * angle), math.cos(angle)
    local_tilt = np.array([[1., 0., 0.], [0., cosine, -sine], [0., sine, cosine]])
    rotated = rotation @ local_tilt
    target = (np.asarray(target_points, float) - position) @ rotated
    cross_section = target[(np.abs(target[:, 0]) <= .011) & (np.abs(target[:, 1]) <= .035)]
    if len(cross_section) < 20:
        return None
    
    
    pad_center = -.0036
    approach_tolerance = .004
    depth_shift = (np.median(cross_section[:, 2]) - (pad_center - approach_tolerance)) / rotated[2, 2]
    if abs(depth_shift) > .016:
        return None
    adjusted = position + [0., 0., depth_shift]
    open_pad_corners = np.array([[x, y, z] for x in (-.008, .008) for y in (-.04, .04)
                                 for z in (-.0116, .0044)])
    if np.min((open_pad_corners @ rotated.T + adjusted)[:, 2]) < table + .002:
        return None
    local_depth = cross_section[:, 2] - depth_shift * rotated[2, 2]
    if np.count_nonzero((local_depth >= -.014) & (local_depth <= .007)) < 12:
        return None
    return dict(candidate, xyz=adjusted.tolist(), rotation=rotated.tolist(), preferred=False,
                status='MEASURED_OBSTACLE_SIDE_TILT',
                tilt_rad=sign * angle, vertical_pad_alignment_m=float(depth_shift), lateral_depth_counts=counts,
                source='current target cross-section and one-sided elevated RGB-D returns',
                limitation='Candidate only. Check approach arrival, close and lift evidence.')


def indexed_grasps(summary):
    counts = {}
    measured, diagnostics = [], []
    for row in summary['candidates']:
        if row.get('xyz') is None:
            diagnostics.append(row)
            continue
        target = row['target_id']
        row['candidate_index'] = counts.get(target, 0)
        counts[target] = row['candidate_index'] + 1
        measured.append(row)
    summary['candidates'] = measured + diagnostics
    if diagnostics:
        summary['instruction'] = (summary.get('instruction', '') +
            ' Use entries with a candidate_index. Rows without it report rejected or unavailable geometry.')
    return summary


def carry_geometry(api, evidence):
    attachment = api._attachment.snapshot(api.eef())
    placement = evidence.get('placement') or {}
    target = evidence.get('target') or {}
    if not attachment['confirmed'] or evidence.get('identity', {}).get('status') != 'LIKELY_TARGET':
        return dict(status='FRESH_CONFIRMED_TARGET_REQUIRED', candidates=[])
    receiver = placement.get('receiver_center')
    if receiver is None or target.get('center') is None:
        return dict(status='CURRENT_RECEIVER_AND_TARGET_REQUIRED', candidates=[])
    tool = np.asarray(api.eef(),float); r = np.asarray(api.tool_rotation(),float)
    current = np.asarray(target['center'],float)
    heights = [('current_object_height', float(current[2]))]
    floor = placement.get('visible_central_surface_z'); base = placement.get('target_envelope_lo')
    rim = placement.get('rim_z')
    if placement.get('relation') == 'in' and placement.get('registration_reliable') and rim is not None and base is not None:
        clearance = float(rim) + max(0., current[2] - float(base[2])) + .04
        if current[2] < clearance:
            heights = [('measured_rim_clearance', clearance)]
    elif placement.get('base_support_known') and placement.get('registration_reliable') and floor is not None and base is not None:
        height = float(floor) + current[2] - float(base[2]) + .06
        if abs(height-current[2]) > .02:
            heights.append(('measured_receiver_hover', height))
    rows=[]
    for yaw in (0., math.pi/4, -math.pi/4, math.pi/2, -math.pi/2):
        c,s=math.cos(yaw),math.sin(yaw)
        turned=np.array([[c,-s,0.],[s,c,0.],[0.,0.,1.]])@r
        offset=api._attachment.offset_world(turned)
        for name,height in heights:
            obj=np.r_[np.asarray(receiver)[:2],height];tcp=obj-offset
            if (np.abs(tcp[:2])>.55).any() or not api._table+.004 <= tcp[2] <= api._table+.68:
                continue
            distance=float(np.linalg.norm(tcp[:2]-tool[:2]))
            rows.append(dict(skill='carry',args=dict(object_xyz=obj.tolist(),rotation=turned.tolist()),
                height_source=name,yaw_rad=yaw,derived_tcp_xyz=tcp.tolist(),
                tcp_horizontal_travel_m=distance,rank_cost=distance+.005*abs(yaw),
                path_clearance_verified=False,kinematic_feasibility_verified=False))
    rows.sort(key=lambda row:row['rank_cost'])
    
    return dict(status='MEASURED_OBJECT_GOAL_OPTIONS',candidates=rows[:6],
        instruction='Existing carry arguments only. Inspect the path; these are not clearance or reachability proofs. Preserve grip; all motion and attachment guards remain active.')


def receiver_hover_geometry(verifier, evidence):
    
    from recovery_agent.evidence_verifier import hull_margins, reference_receiver
    from scipy.spatial import QhullError

    receiver = getattr(verifier, 'receiver_component', None)
    if (receiver is None or (getattr(verifier, 'roles', None) or {}).get('relation') != 'in'
            or evidence['holding']['status'] != 'HOLD_VERIFIED_BY_MOTION'
            or evidence['holding'].get('visibility_limited')
            or evidence.get('identity', {}).get('status') != 'LIKELY_TARGET'):
        return
    target = evidence.get('target') or {}
    item = verifier.instances.get(target.get('id'))
    if item is None:
        return
    points = np.asarray(item['clean_points'])
    region = reference_receiver(receiver['points'], 'in')
    placement = evidence.setdefault('placement', {})
    placement.setdefault('relation', 'in')
    placement.setdefault('receiver_center', region['center'].tolist())
    placement.setdefault('receiver_extent', region['extent'].tolist())
    placement.setdefault('rim_z', region['rim_z'])
    try:
        margin = hull_margins(points[:, :2], region['points'][:, :2])['q02_m']
    except (ValueError, QhullError):
        return
    offset = np.linalg.norm(np.asarray(target['center'])[:2] - region['center'][:2])
    above_rim = float(np.quantile(points[:, 2], .02)) - region['rim_z']
    full_margin = (placement.get('footprint') or {}).get('q02_m')
    if (offset <= .02 and margin >= .012 and .020 <= above_rim <= .085
            and (full_margin is None or full_margin >= -.01)):
        placement['hover_drop'] = dict(status='ALIGNED_ABOVE_MEASURED_OPENING',
            visible_margin_m=float(margin), visible_base_above_rim_m=above_rim,
            center_error_m=float(offset), floor_contact_proven=False)


def protects_unconfirmed_grip(api):
    return getattr(getattr(api,'_g',None),'_protect_unconfirmed_grip',False)


def grasp_restart_status(api,evidence):
    if not api._g.api.closed_command:
        return 'OPEN'
    if (evidence.get('holding') or {}).get('status')=='EMPTY_GRASP':
        return 'EMPTY_CONFIRMED'
    if api._attachment.snapshot()['confirmed']:
        return 'HOLD_CONFIRMED'
    return 'HOLD_UNCONFIRMED'


def release_footprint_blocked(evidence):
    placement = evidence.get('placement') or {}
    if not placement.get('registration_reliable'):
        return False
    boundary = (placement.get('footprint') or {}).get('q02_m')
    margin = placement.get('required_boundary_margin_m')
    return (placement.get('footprint_within_boundary') is False
            or 'FULL_FOOTPRINT_OUTSIDE_SUPPORT_OR_OPENING' in (evidence.get('contradictions') or ())
            or (boundary is not None and boundary < (margin if margin is not None else -.01)))


def require_grip_evidence(api,*,restart):
    if not protects_unconfirmed_grip(api) or not api._g.api.closed_command:
        return
    evidence=api.verify()
    status=grasp_restart_status(api,evidence)
    if status=='EMPTY_CONFIRMED':
        return
    if status=='HOLD_CONFIRMED' and not restart:
        placement=evidence.get('placement') or {}
        if release_footprint_blocked(evidence):
            from recovery_agent.execution_supervisor import ActionPostconditionFailed
            raise ActionPostconditionFailed(dict(code='PLACEMENT_OUTSIDE_RECEIVER_KEEP_GRIP',reached=False,
                centering_delta_xy=placement.get('suggested_centering_delta_xy'), rim_z=placement.get('rim_z'),
                measured_margin_m=(placement.get('footprint') or {}).get('q02_m'),
                required_margin_m=placement.get('required_boundary_margin_m'),
                instruction='The measured cargo does not clear the receiver boundary. Keep gripping, move above the rim if present, and recenter or rotate before release. See carry_geometry.'))
        return
    from recovery_agent.execution_supervisor import ActionPostconditionFailed
    if status=='HOLD_CONFIRMED':
        code='CARGO_POSSIBLY_HELD'
        instruction='Keep the current grasp and continue to carry or place the verified cargo.'
    else:
        code='HOLD_UNCONFIRMED_KEEP_GRIP'
        instruction='Keep the gripper closed. Use verify_hold for a short measured probe before deciding to carry or regrasp.'
    raise ActionPostconditionFailed(dict(code=code,reached=False,instruction=instruction))


def install():
    if ORIGINALS:
        return
    from guardian_runtime.terminal_evidence import install as install_evidence
    install_evidence()
    from recovery_agent import encore_agent, evidence_verifier, skill_runtime
    from recovery_agent.attachment_state import AttachmentState
    cls=evidence_verifier.EvidenceVerifier;skills=skill_runtime.SkillRuntime
    agent_api = encore_agent.AgentApi
    ORIGINALS.update(cls=cls,skills=skills,bind_reference=cls.bind_reference,
        measure=cls.measure,recommendations=skills.recommendations,
        close_lift=skills._close_lift,regrasp=skills._regrasp,verify_hold=skills._verify_hold,
        attachment=AttachmentState, attachment_update=AttachmentState.update,
        agent_api=agent_api,grasp_candidate_summary=agent_api.grasp_candidate_summary,
        prepare_reference=agent_api.prepare_reference,grip=agent_api.grip,graspvla=agent_api.graspvla)

    @wraps(ORIGINALS['attachment_update'])
    def update_attachment(self, evidence, tool, rotation, closed):
        hold = evidence.get('holding') or {}
        recheck = closed and hold.get('status') == 'HOLD_REOBSERVATION_REQUIRED'
        if recheck and hold.get('same_close') is False:
            self.last_confirmed = None
        result = ORIGINALS['attachment_update'](self, evidence, tool, rotation, closed)
        if recheck and self.last_confirmed is not None:
            self.status = 'UNCERTAIN'
            return self.snapshot(tool)
        return result

    @wraps(ORIGINALS['grip'])
    def grip(self,width_m,arm=None,intent='grasp',target_id=None):
        from guardian_runtime.terminal_hold import open_grasp_witness, seal_grasp_witness

        width = float(width_m)
        if .025 <= width <= .085:
            require_grip_evidence(self,restart=False)
        witness = None
        if (0. <= width < .025 and intent in ('grasp','grasp_contact')
                and protects_unconfirmed_grip(self) and not self._g.api.closed_command):
            witness = open_grasp_witness(self, target_id)
        result = ORIGINALS['grip'](self,width_m,arm=arm,intent=intent,target_id=target_id)
        if witness is not None:
            seal_grasp_witness(self, witness)
        return result

    @wraps(ORIGINALS['graspvla'])
    def graspvla(self,text,hint_xyz=None,max_native_steps=200):
        require_grip_evidence(self,restart=True)
        return ORIGINALS['graspvla'](self,text,hint_xyz=hint_xyz,max_native_steps=max_native_steps)

    @wraps(ORIGINALS['prepare_reference'])
    def prepare_reference(self):
        result = ORIGINALS['prepare_reference'](self)
        from guardian_runtime.terminal_relations import resolve_adjacency_reference
        resolve_adjacency_reference(self)
        from guardian_runtime.terminal_evidence import recover_source_reference
        recover_source_reference(self)
        return result

    @wraps(ORIGINALS['grasp_candidate_summary'])
    def grasp_candidate_summary(self):
        summary = ORIGINALS['grasp_candidate_summary'](self)
        if self._attachment.snapshot()['possible'] or self._table is None:
            return indexed_grasps(summary)
        identity = (self._verification or {}).get('identity', {})
        if identity.get('status') != 'LIKELY_TARGET':
            return indexed_grasps(summary)
        candidate = next((row for row in summary['candidates'] if row.get('preferred') and
                          row.get('status') in ('MEASURED_TOP_DOWN_PINCH_CANDIDATE',
                                                'MEASURED_CROSS_SECTION_WITHOUT_POSE_REGISTRATION')), None)
        if candidate is None:
            return indexed_grasps(summary)
        step = self.steps()
        cached = getattr(self, '_pinch_cloud', None)
        if cached is None or cached[0] != step:
            from recovery_agent.sensor_frontend import _deproject_all
            _, valid, x, y, z = _deproject_all(self.capture('cam_high'))
            if self.steps() != step:
                return indexed_grasps(summary)
            cached = (step, np.column_stack((x[valid], y[valid], z[valid])))
            self._pinch_cloud = cached
        failure = getattr(self, '_last_motion', None) or {}
        condition = failure.get('postcondition', {})
        previous = np.asarray(failure.get('requested', []), float)
        before = np.asarray(failure.get('before', []), float)
        if (condition.get('code') == 'MOTION_STALLED' and condition.get('profile') == 'approach'
                and previous.shape == before.shape == (3,) and before[2] - previous[2] > .025):
            self._blocked_pinch = previous
        tilt = tilted_pinch(candidate, cached[1], self.points(candidate['target_id']), self._table)
        if tilt is not None:
            blocked = getattr(self, '_blocked_pinch', None)
            if blocked is not None and np.linalg.norm(blocked - candidate['xyz']) < .02:
                candidate['preferred'] = False
                tilt['preferred'] = True
            summary['candidates'].append(tilt)
        return indexed_grasps(summary)

    @wraps(ORIGINALS['bind_reference'])
    def bind_reference(self, semantic):
        result=ORIGINALS['bind_reference'](self,semantic)
        source=getattr(self,'reference_target',None)
        context=getattr(self,'reference_context',None)
        self._measured_source_support=measured_initial_support(
            [] if source is None else source['points'], [] if context is None else context)
        return result

    @wraps(ORIGINALS['measure'])
    def measure(self,semantic,scene):
        previous=self.previous;old_offset=self.motion_hold_offset
        old_r=getattr(self,'_tool_rotation_for_previous',None);r=proper_rotation(scene.get('rotation'))
        rotation_shift=None;adjusted=None
        if (previous is not None and old_r is not None and r is not None and
                previous.get('holding_status')=='HOLD_VERIFIED_BY_MOTION' and
                previous.get('closed_command') and scene.get('gripper_command_closed')):
            old_relative=np.asarray(previous['center'])-np.asarray(previous['tool'])
            rotated=rigid_offset(old_relative,old_r,r)
            rotation_shift=rotated-old_relative
            adjusted=dict(previous,center=np.asarray(previous['center'])+rotation_shift)
            self.previous=adjusted
            if old_offset is not None:self.motion_hold_offset=rigid_offset(old_offset,old_r,r)
        support=getattr(self,'_measured_source_support',dict(status='UNKNOWN',z=None))
        table=self.table
        if support.get('z') is not None:self.table=float(support['z'])
        try:
            out=ORIGINALS['measure'](self,semantic,scene)
        finally:
            self.table=table
            if self.previous is adjusted and adjusted is not None:
                self.previous=previous
                if self.motion_hold_offset is not None:self.motion_hold_offset=old_offset
        if self.previous is not previous and r is not None:
            self._tool_rotation_for_previous=r.copy()
        out['initial_source_support']=deepcopy(support)
        placement=out.get('placement')
        if placement is not None:
            placement['base_support_known']=support.get('z') is not None
            placement['initial_source_support']=deepcopy(support)
            if support.get('z') is None:
                placement.update(target_envelope_lo=None,target_envelope_hi=None,
                    support_geometry_consistent=False,base_geometry_status='INITIAL_SUPPORT_UNOBSERVED')
                placement.pop('inferred_base_gap_m',None)
                out['completion_verified']=False
                out['contradictions']=[x for x in out['contradictions'] if x!='INFERRED_RIM_SUPPORT_OR_SUSPENSION']
                out['status']='EVIDENCE_CONTRADICTS_COMPLETION' if out['contradictions'] else 'PLACEMENT_UNVERIFIED'
        if rotation_shift is not None:
            out['rigid_motion_check']=dict(rotation_accounted=True,
                expected_rotation_displacement_world=rotation_shift.tolist(),source='measured previous target-to-tool offset and proprioceptive rotations')
            target=out.get('target') or {}
            if (target.get('observed',True) and target.get('center') is not None and
                    out['identity']['status']=='LIKELY_TARGET' and np.linalg.norm(rotation_shift)>.025):
                actual=np.asarray(target['center'])-np.asarray(previous['center'])
                tool_delta=np.asarray(scene['eef'])-np.asarray(previous['tool'])
                error=float(np.linalg.norm(actual-tool_delta-rotation_shift))
                out['rigid_motion_check']['follows_rigid_tool_residual_m']=error
                if out.get('progress') is not None:
                    out['progress'].update(target_displacement_m=float(np.linalg.norm(actual)),
                        follows_tool_model='rigid_tool_pose',follows_tool_residual_m=error)
                if np.linalg.norm(actual)<.008 and np.linalg.norm(tool_delta+rotation_shift)>.025 and error>.025:
                    out['holding'].update(status='CONTACT_WITHOUT_OBJECT_MOTION',offset_valid_for_transport=False)
                    self.motion_hold_offset=None
                    out['contradictions'].append('CONTACT_WITHOUT_OBJECT_MOTION')
                    out['completion_verified']=False
                    out['status']='EVIDENCE_CONTRADICTS_COMPLETION'
                    if self.previous is not None:self.previous['holding_status']='CONTACT_WITHOUT_OBJECT_MOTION'
        if r is not None:
            from guardian_runtime.terminal_hold import refresh_terminal_hold
            refresh_terminal_hold(self, out, scene, previous=previous, previous_rotation=old_r)
            receiver_hover_geometry(self, out)
        self.last=out
        return out

    @wraps(ORIGINALS['recommendations'])
    def recommendations(self,evidence):
        result=ORIGINALS['recommendations'](self,evidence)
        result['carry_geometry']=carry_geometry(self.api,evidence)
        drop = (evidence.get('placement') or {}).get('hover_drop') or {}
        if (drop.get('status') == 'ALIGNED_ABOVE_MEASURED_OPENING'
                and self.api._attachment.snapshot()['confirmed'] and not release_footprint_blocked(evidence)):
            result['skills'] = [row for row in result['skills'] if row['skill'] != 'place']
            result['skills'].insert(0, dict(skill='release_verify', args={},
                when='Cargo is confirmed and centered above the measured opening. Release here and verify the result.'))
        if protects_unconfirmed_grip(self.api):
            status=grasp_restart_status(self.api,evidence)
            result['grasp_restart_status']=status
            if status=='HOLD_UNCONFIRMED':
                result['skills']=[row for row in result['skills']
                                  if row['skill'] not in ('regrasp','contact_escape','verify_hold')]
                result['skills'].insert(0,dict(skill='verify_hold',
                    when='Closed fingers may still hold cargo. Preserve grip and remeasure.',
                    args=dict(distance=.02)))
        holding = evidence.get('holding', {}).get('status')
        if holding in ('EMPTY_GRASP', 'OPEN_COMMAND_NO_VERIFIED_HOLD') and evidence.get('identity', {}).get('status') == 'LIKELY_TARGET':
            selected=evidence['identity'].get('selected_id')
            for row in result['skills']:
                if row['skill'] == 'regrasp':
                    row.update(args=dict(target_id=selected, width_m=0.0),
                               when='Use the current preferred candidate with an open approach, then the native close command.')
        return result

    @wraps(ORIGINALS['verify_hold'])
    def verify_hold(self, direction=None, distance=.02):
        api = self.api
        if not protects_unconfirmed_grip(api):
            return ORIGINALS['verify_hold'](self, direction=direction, distance=distance)
        from guardian_runtime.terminal_hold import arm_hold_probe
        evidence = api.verify()
        try:
            if grasp_restart_status(api, evidence) == 'HOLD_UNCONFIRMED':
                arm_hold_probe(api, evidence)
            return ORIGINALS['verify_hold'](self, direction=direction, distance=distance)
        finally:
            api._verifier._terminal_probe_patch = None

    @wraps(ORIGINALS['regrasp'])
    def regrasp(self, target_id=None, candidate_index=None, width_m=0., lift_m=.06):
        width_m, lift_m = grasp_parameters(width_m, lift_m)
        api = self.api
        require_grip_evidence(api,restart=True)
        if api._attachment.snapshot()['possible']:
            self._fail('CARGO_POSSIBLY_HELD', 'Preserve possible cargo. Observe or carry before choosing a new grasp.')
        summary = api.grasp_candidate_summary()
        selected = target_id or summary.get('selected_target_id')
        candidates = [c for c in summary['candidates'] if c.get('target_id') == selected and c.get('xyz') is not None]
        if not candidates:
            raise ValueError('no measured grasp candidate: refine source mask or supply a measured close_lift pose')
        candidate = (next((item for item in candidates if item.get('preferred')), candidates[0])
                     if candidate_index is None else candidates[int(candidate_index)])
        pose = np.asarray(candidate['xyz'], float)
        rotation = np.asarray(candidate['rotation'], float)
        hover = np.asarray(candidate.get('approach_xyz', pose + [0., 0., .10]), float)
        current = np.asarray(api.eef(), float)
        height = max(float(hover[2]), float(current[2]), float(api._table) + .14)
        
        
        if api._g.api.closed_command or float(api.gripper().get('width_m', 0)) < .07:
            api.grip(.08)
        if current[2] < height - .006:
            api.move([current[0], current[1], height], seconds=.4, profile='approach')
        api.move([hover[0], hover[1], height], rotation=rotation, seconds=.6, profile='approach')
        api.move(pose, rotation=rotation, seconds=.5, profile='approach')
        return self._close_lift(width_m=width_m, lift_m=lift_m)

    @wraps(ORIGINALS['close_lift'])
    def close_lift(self,width_m=0.,lift_m=.06,xyz=None,rotation=None,accept_contact=False,target_id=None):
        width_m, lift_m = grasp_parameters(width_m, lift_m)
        require_grip_evidence(self.api,restart=True)
        
        if xyz is not None and self.api._g.api.closed_command:
            evidence=self.api.verify()
            if evidence.get('holding',{}).get('status')=='EMPTY_GRASP' and not self.api._attachment.snapshot()['possible']:
                self.api.grip(.08)
        return ORIGINALS['close_lift'](self,width_m=width_m,lift_m=lift_m,xyz=xyz,rotation=rotation,
            accept_contact=accept_contact,target_id=target_id)

    cls.bind_reference=bind_reference;cls.measure=measure
    AttachmentState.update=update_attachment
    skills.recommendations=recommendations;skills._close_lift=close_lift;skills._regrasp=regrasp
    skills._verify_hold=verify_hold
    agent_api.grasp_candidate_summary=grasp_candidate_summary
    agent_api.prepare_reference=prepare_reference
    agent_api.grip=grip;agent_api.graspvla=graspvla
    ORIGINALS['wrappers']=dict(bind_reference=bind_reference,measure=measure,attachment_update=update_attachment,
        recommendations=recommendations,close_lift=close_lift,regrasp=regrasp,verify_hold=verify_hold,
        grasp_candidate_summary=grasp_candidate_summary,prepare_reference=prepare_reference,
        grip=grip,graspvla=graspvla)


def install_prompt():
    
    if PROMPT_ORIGINALS:return
    from recovery_agent import agent_rpc
    original=agent_rpc.system_prompt
    @wraps(original)
    def system_prompt(source):
        text=original(source)
        prose,marker,program=text.partition('<native_policy>')
        return prose+GUIDANCE+marker+program
    PROMPT_ORIGINALS.update(module=agent_rpc,original=original,wrapper=system_prompt)
    agent_rpc.system_prompt=system_prompt


def uninstall():
    if not ORIGINALS:return
    cls=ORIGINALS['cls'];skills=ORIGINALS['skills']
    for owner,attr,name in ((cls,'bind_reference','bind_reference'),(cls,'measure','measure'),
                           (ORIGINALS['attachment'],'update','attachment_update'),
                           (skills,'recommendations','recommendations'),(skills,'_close_lift','close_lift'),
                           (skills,'_regrasp','regrasp'),(skills,'_verify_hold','verify_hold'),
                           (ORIGINALS['agent_api'],'grasp_candidate_summary','grasp_candidate_summary'),
                           (ORIGINALS['agent_api'],'prepare_reference','prepare_reference'),
                           (ORIGINALS['agent_api'],'grip','grip'),
                           (ORIGINALS['agent_api'],'graspvla','graspvla')):
        if getattr(owner,attr) is ORIGINALS['wrappers'][name]:setattr(owner,attr,ORIGINALS[name])
    ORIGINALS.clear()


def uninstall_prompt():
    if PROMPT_ORIGINALS:
        if PROMPT_ORIGINALS['module'].system_prompt is PROMPT_ORIGINALS['wrapper']:
            PROMPT_ORIGINALS['module'].system_prompt=PROMPT_ORIGINALS['original']
        PROMPT_ORIGINALS.clear()
