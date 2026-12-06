
import json

import numpy as np
from scipy.spatial import cKDTree

from recovery_agent.evidence_verifier import connected_members, geometry
from recovery_agent.sensor_frontend import _deproject_all


def _cloud(frame, mask=None, bounds=None):
    rgb, valid, x, y, z = _deproject_all(frame)
    robot = getattr(frame, 'robot_self_mask', None)
    if robot is None or np.shape(robot) != valid.shape:
        return np.empty((0, 3)), np.empty((0, 3))
    valid &= ~np.asarray(robot, bool)
    if mask is not None:
        if np.shape(mask) != valid.shape:
            return np.empty((0, 3)), np.empty((0, 3))
        valid &= mask
    if bounds is not None:
        lo, hi = bounds
        for axis, grid in enumerate((x, y, z)):
            valid &= (grid >= lo[axis]) & (grid <= hi[axis])
    return np.column_stack((x[valid], y[valid], z[valid])), rgb[valid]


def bind_hold_patch(frame, mask, scene, epoch, camera):
    return _bind_patch(*_cloud(frame, mask=mask), scene, epoch, camera)


def _bind_patch(points, colors, scene, epoch, camera):
    if len(points) < 40:
        return None
    keep = connected_members(points)
    points, colors = points[keep], colors[keep]
    if len(points) < 40:
        return None
    center = geometry(points)['center']
    tool = np.asarray(scene['eef'])
    if np.linalg.norm(center-tool) > .20:
        return None
    rotation = np.asarray(scene['rotation'])
    _, indices = np.unique(np.floor(points/.0035).astype(int), axis=0, return_index=True)
    if len(indices) < 30:
        return None
    indices.sort()
    indices = indices[np.linspace(0, len(indices)-1, min(256, len(indices)), dtype=int)]
    return dict(step=int(scene['native_step']), epoch=epoch, camera=camera,
                tool=tool, rotation=rotation, center=center, center_local=(center-tool) @ rotation,
                patch_local=(points[indices]-tool) @ rotation, colors=colors[indices].astype(float),
                gap=float(scene['gripper']['width_m']))


def _patch_support(tree, colors, points, expected_colors):
    distances, indices = tree.query(points, k=12)
    color_error = np.linalg.norm(colors[indices]-expected_colors[:, None, :], axis=2)
    valid = (distances <= .010) & (color_error <= 55.)
    matched = np.flatnonzero(valid.any(axis=1))
    if len(matched) < max(30, .65*len(points)):
        return None
    nearest = np.argmax(valid[matched], axis=1)
    selected = indices[matched, nearest]
    if len(np.unique(selected)) < .75*len(selected):
        return None
    return matched, selected, float(np.quantile(distances[matched, nearest], .70))


def match_hold_patch(anchor, frame, scene, epoch, table, previous_center=None, previous_rotation=None,
                     *, check_stationary=False):
    
    step = int(scene['native_step'])
    tool = np.asarray(scene['eef'])
    rotation = np.asarray(scene['rotation'])
    gap = float(scene['gripper']['width_m'])
    if (epoch != anchor['epoch'] or not scene['gripper_command_closed'] or step <= anchor['step']
            or not .003 < gap < .075 or abs(gap-anchor['gap']) > .013
            or np.linalg.norm(tool-anchor['tool']) < .012):
        return None
    predicted = anchor['patch_local'] @ rotation.T + tool
    previous_center = anchor['center'] if previous_center is None else previous_center
    previous_rotation = anchor['rotation'] if previous_rotation is None else previous_rotation
    stationary = (anchor['patch_local']-anchor['center_local']) @ previous_rotation.T + previous_center
    lo = np.minimum(predicted.min(0), stationary.min(0))-.010
    hi = np.maximum(predicted.max(0), stationary.max(0))+.010
    lo[2] = max(lo[2], float(table)+.012)
    points, colors = _cloud(frame, bounds=(lo, hi))
    if len(points) < 30:
        return None
    tree = cKDTree(points)
    colors = colors.astype(float)
    moving = _patch_support(tree, colors, predicted, anchor['colors'])
    still = _patch_support(tree, colors, stationary, anchor['colors'])
    if moving is None:
        if check_stationary and still is not None and len(still[0]) >= .80*len(predicted) and still[2] <= .0045:
            return dict(stationary=True, coverage=float(len(still[0])/len(predicted)), residual_m=still[2])
        return None
    matched, selected, residual = moving
    if still is not None and len(still[0]) >= len(matched)-.07*len(predicted) and still[2] <= residual+.0015:
        return None
    shift = np.median(points[selected]-predicted[matched], axis=0)
    center = anchor['center_local'] @ rotation.T + tool + shift
    if np.linalg.norm(shift) > .006 or np.linalg.norm(center-previous_center) < .012:
        return None
    return dict(center=center, points=points[selected], colors=colors[selected],
                coverage=float(len(matched)/len(predicted)), residual_m=residual)


def _near_grip(points, scene):
    local = (points-np.asarray(scene['eef'])) @ np.asarray(scene['rotation'])
    gap = float(scene['gripper']['width_m'])
    limit = np.array([.035, gap/2+.018, .045])
    return np.count_nonzero(np.all(np.abs(local) <= limit, axis=1)) >= 12


def _bind_signature_patch(frame, reference, scene, epoch, camera, table, distractors=()):
    from recovery_agent.evidence_verifier import color_distance, color_signature, register_shape

    tool = np.asarray(scene['eef'])
    extent = geometry(reference['points'])['extent']
    radius = float(np.clip(.65*np.linalg.norm(extent)+.022, .065, .14))
    lo, hi = tool-radius, tool+radius
    lo[2] = max(lo[2], table+.012)
    points, colors = _cloud(frame, bounds=(lo, hi))
    if len(points) < 60:
        return None
    signature = color_signature(reference['colors'])
    matches = []

    def score(component, cloud, appearance):
        if appearance > .45:
            return None
        fit = register_shape(component['points'], cloud)
        if (fit and fit['reliable'] and fit['residual_m'] <= .012
                and fit['reference_coverage'] >= .55 and fit['current_coverage'] >= .72):
            return fit['residual_m'] + .035*appearance
        return None

    palette = np.asarray(reference['colors'], float)
    palette = palette[np.linspace(0,len(palette)-1,min(len(palette),256),dtype=int)]
    color_match = cKDTree(palette).query(colors)[0] < 50.
    for selection in (np.ones(len(points),bool), color_match):
        if np.count_nonzero(selection) < 60:
            continue
        cloud, rgb = points[selection], colors[selection]
        keep = connected_members(cloud)
        cloud, rgb = cloud[keep], rgb[keep]
        if len(cloud) < 60 or not _near_grip(cloud, scene):
            continue
        appearance = color_signature(rgb)
        cost = score(reference, cloud, color_distance(signature, appearance))
        if cost is None:
            continue
        other_costs = [score(other, cloud, color_distance(color_signature(other['colors']), appearance))
                       for other in distractors]
        if any(value is not None and value <= cost+.004 for value in other_costs):
            continue
        patch = _bind_patch(cloud, rgb, scene, epoch, camera)
        if patch is not None:
            matches.append((cost, patch))
    return min(matches, key=lambda row:row[0])[1] if matches else None


def _probe_scene(api):
    return dict(native_step=int(api.steps()), eef=api.eef(),
                rotation=api.tool_rotation(), gripper=api.gripper())


def _capture_target_patch(api, evidence, scene, closed, target_id=None):
    verifier = api._verifier
    capture = getattr(api._g.api, 'capture_hold', None)
    step = scene['native_step']
    if not callable(capture) or evidence.get('native_step') != step:
        return None
    identity = evidence.get('identity', {})
    selected = identity.get('selected_id')
    item = verifier.instances.get(selected)
    if (identity.get('status') != 'LIKELY_TARGET' or not item or
            item.get('native_step') != step or item.get('mask') is None):
        item = None
    if target_id is not None and target_id != selected:
        return None
    roles = getattr(verifier, 'roles', None) or {}
    direct = bool(roles.get('target_query')) and roles.get('target_initial_phrase') == roles['target_query']
    binding = verifier.reference_binding.get('status')
    table = getattr(verifier, 'table', None)
    reference = verifier.reference_target
    use_signature = (reference is not None and table is not None and np.isfinite(table)
                     and (binding == 'INITIAL_MASK_BOUND_TO_INSTRUCTION' or
                          (direct and binding in ('INITIAL_MASK_BOUND_TO_NATIVE_CLOSE','BOUND_NATIVE_PICK'))))
    cameras = ('cam_arm_wrist','cam_high') if item is None else (item['camera'],'cam_arm_wrist','cam_high')
    distractors = getattr(verifier, '_initial_semantic_others', ())
    for camera in dict.fromkeys(cameras):
        try:
            state, frame = capture(camera)
            if state['step'] != step or bool(state['closed']) != closed:
                continue
            patch = None
            if item is not None and camera == item['camera']:
                points, colors = _cloud(frame, mask=item['mask'])
                if _near_grip(points, scene):
                    patch = _bind_patch(points, colors, scene, state['epoch'], camera)
            if patch is None and use_signature:
                patch = _bind_signature_patch(frame, reference, scene, state['epoch'], camera, table, distractors)
        except (RuntimeError, ValueError, OSError):
            continue
        if patch is not None:
            return dict(patch, bound_first_hold=True)
    return None


def arm_hold_probe(api, evidence):
    
    scene = _probe_scene(api)
    if not api._g.api.closed_command or not .003 < scene['gripper']['width_m'] < .075:
        return
    patch = _capture_target_patch(api, evidence, scene, True)
    if patch is not None:
        api._verifier._terminal_probe_patch = patch


def open_grasp_witness(api, target_id=None):
    
    return _capture_target_patch(api, api.verify(), _probe_scene(api), False, target_id)


def seal_grasp_witness(api, witness):
    
    scene = _probe_scene(api)
    if not api._g.api.closed_command or not .003 < scene['gripper']['width_m'] < .075:
        return
    try:
        state, frame = api._g.api.capture_hold(witness['camera'])
        if (not state['closed'] or state['epoch'] != witness['epoch']+1
                or state['step'] != scene['native_step'] or state['step'] <= witness['step']
                or np.linalg.norm(scene['eef']-witness['tool']) > .018):
            return
        expected = witness['patch_local'] @ np.asarray(scene['rotation']).T + scene['eef']
        points, colors = _cloud(frame, bounds=(expected.min(0)-.012,expected.max(0)+.012))
        if len(points) < 40:
            return
        support = _patch_support(cKDTree(points), colors.astype(float), expected, witness['colors'])
        if support is None:
            return
        matched, selected, residual = support
        if residual > .007 or not _near_grip(points[selected], scene):
            return
        patch = _bind_patch(points[selected], colors[selected], scene, state['epoch'], witness['camera'])
        if patch is not None:
            api._verifier._terminal_first_hold_patch = dict(patch, bound_first_hold=True,
                preclose_step=witness['step'])
    except (RuntimeError, ValueError, OSError):
        return


def _clear_hold_reference(verifier):
    verifier._terminal_hold_patch = None
    verifier._terminal_probe_patch = None
    verifier._terminal_first_hold_patch = None
    verifier._terminal_last_hold_step = None
    verifier._terminal_hold_recheck = False


def _record_recheck(verifier, evidence, scene, status, reference_step, **details):
    report = dict(status=status, reference_step=reference_step, native_step=int(scene['native_step']), **details)
    evidence['hold_recheck'] = report
    logger = getattr(verifier.g, '_log', None)
    if callable(logger):
        logger('[TERMINAL_HOLD_RECHECK] '+json.dumps(report, allow_nan=False))


def refresh_terminal_hold(verifier, evidence, scene, previous=None, previous_rotation=None):
    capture = getattr(getattr(verifier.g, 'api', None), 'capture_hold', None)
    if not callable(capture):
        return
    holding = evidence['holding']['status']
    if (not scene.get('gripper_command_closed') or holding in
            ('EMPTY_GRASP', 'PAYLOAD_LOST', 'PAYLOAD_SLIP')):
        _clear_hold_reference(verifier)
        return

    step = int(scene['native_step'])
    target = evidence.get('target') or {}
    identity = evidence.get('identity', {}).get('status')
    anchor = getattr(verifier, '_terminal_hold_patch', None)
    prior_step = getattr(verifier, '_terminal_last_hold_step', None)
    if prior_step is None and anchor is not None:
        prior_step = anchor['step']
    semantic_loss = holding == 'CONTACT_WITHOUT_OBJECT_MOTION'
    contradicts_hold = semantic_loss or identity == 'SOURCE_IDENTITY_CONTRADICTED'
    recheck = getattr(verifier, '_terminal_hold_recheck', False) or (
        prior_step is not None and contradicts_hold)
    if (not recheck and holding == 'HOLD_VERIFIED_BY_MOTION'
            and not evidence['holding'].get('visibility_limited') and identity == 'LIKELY_TARGET'):
        verifier._terminal_last_hold_step = step
        item = verifier.instances.get(target.get('id'))
        if not item or item.get('native_step') != step or item.get('mask') is None:
            return
        camera = item['camera']
        try:
            state, frame = capture(camera)
            if state['step'] == step and state['closed']:
                if anchor is not None and state['epoch'] != anchor['epoch']:
                    verifier._terminal_hold_patch = None
                patch = bind_hold_patch(frame, item['mask'], scene, state['epoch'], camera)
                if patch is not None:
                    verifier._terminal_hold_patch = patch
        except (RuntimeError, OSError, ValueError):
            pass
        return

    probing = anchor is None
    if probing:
        anchor = (getattr(verifier, '_terminal_probe_patch', None)
                  or getattr(verifier, '_terminal_first_hold_patch', None))
    table = getattr(verifier, 'table', None)
    stationary = None
    same_close = None
    if (anchor is not None and step > anchor['step'] and table is not None and np.isfinite(table)
            and (not (probing and contradicts_hold) or anchor.get('bound_first_hold'))):
        if previous and previous.get('closed_command') and previous.get('holding_status') == 'HOLD_VERIFIED_BY_MOTION':
            previous_center = previous['center']
        else:
            previous_center, previous_rotation = anchor['center'], anchor['rotation']
        for camera in dict.fromkeys((anchor['camera'], 'cam_arm_wrist', 'cam_high')):
            try:
                state, frame = capture(camera)
                if state['step'] != step:
                    continue
                same_close = bool(state['closed'] and state['epoch'] == anchor['epoch'])
                if not same_close:
                    _clear_hold_reference(verifier)
                    break
                measured = match_hold_patch(anchor, frame, scene, state['epoch'], table,
                                            previous_center, previous_rotation,
                                            check_stationary=recheck and not probing)
            except (RuntimeError, OSError, ValueError):
                continue
            if measured is None:
                continue
            if measured.get('stationary'):
                stationary = (camera, measured)
                continue
            candidate = target.get('center')
            if recheck or (probing and contradicts_hold):
                
                
                if measured['coverage'] < .80 or measured['residual_m'] > .0045:
                    continue
            elif (identity == 'LIKELY_TARGET' and target.get('observed', True) and candidate is not None
                  and np.linalg.norm(measured['center']-candidate) > .065):
                continue
            _report_patch(verifier, evidence, scene, anchor, measured, camera)
            verifier._terminal_last_hold_step = step
            verifier._terminal_hold_recheck = False
            if probing:
                verifier._terminal_hold_patch = anchor
                verifier._terminal_first_hold_patch = None
                report = evidence['hold_reobservation']
                report['method'] = 'REBOUND_TARGET_RGBD_PROBE'
                if 'preclose_step' in anchor:
                    report.update(method='FIRST_CLOSE_RGBD_WITNESS', preclose_step=anchor['preclose_step'])
                logger = getattr(verifier.g, '_log', None)
                if callable(logger):
                    logger('[TERMINAL_FIRST_HOLD] '+json.dumps(report,allow_nan=False))
            if recheck:
                evidence['hold_reobservation']['method'] = 'SAME_CLOSE_HOLD_RECHECK'
                _record_recheck(verifier, evidence, scene, 'CONFIRMED', anchor['step'], camera=camera,
                                matched_fraction=measured['coverage'], residual_m=measured['residual_m'])
            return

    if same_close is False:
        _clear_hold_reference(verifier)
        evidence['holding'].update(status='HOLD_REOBSERVATION_REQUIRED', offset_valid_for_transport=False,
                                   same_close=False)
        verifier.previous = None
        verifier.motion_hold_offset = None
        _record_recheck(verifier, evidence, scene, 'CLOSE_CHANGED', prior_step)
    elif stationary is not None:
        camera, measured = stationary
        evidence['holding'].update(status='PAYLOAD_LOST', offset_valid_for_transport=False)
        _clear_hold_reference(verifier)
        verifier.motion_hold_offset = None
        _record_recheck(verifier, evidence, scene, 'STATIONARY_TARGET_VERIFIED', anchor['step'], camera=camera,
                        matched_fraction=measured['coverage'], residual_m=measured['residual_m'])
    elif recheck:
        
        
        evidence['holding'].update(status='HOLD_REOBSERVATION_REQUIRED', offset_valid_for_transport=False)
        evidence['contradictions'] = [code for code in evidence.get('contradictions', [])
                                      if code != 'CONTACT_WITHOUT_OBJECT_MOTION']
        evidence['completion_verified'] = False
        evidence['status'] = 'HOLD_REOBSERVATION_REQUIRED'
        verifier._terminal_hold_recheck = True
        verifier.motion_hold_offset = None
        if previous and previous.get('holding_status') == 'HOLD_VERIFIED_BY_MOTION':
            verifier.previous = previous
            verifier._tool_rotation_for_previous = previous_rotation
        _record_recheck(verifier, evidence, scene, 'REOBSERVATION_REQUIRED', prior_step,
                        observed_status=holding, observed_identity=identity)


def _report_patch(verifier, evidence, scene, anchor, measured, camera):
    center = measured['center']
    tool = np.asarray(scene['eef'])
    points, colors = measured['points'], measured['colors']
    shape = geometry(points)
    step = int(scene['native_step'])
    key = f'HELD_{step}'
    verifier.instances[key] = dict(id=key, camera=camera, native_step=step,
        points=points, colors=colors, clean_points=points, clean_colors=colors,
        point_count=len(points), clean_point_count=len(points), retained_fraction=1.,
        clean_center=center, clean_extent=shape['extent'], clean_z_min=float(shape['lo'][2]),
        clean_top=float(shape['hi'][2]))
    evidence['hold_reobservation'] = dict(method='LOCKED_RGBD_PATCH', camera=camera,
        reference_step=anchor['step'], native_step=step,
        matched_fraction=measured['coverage'], residual_m=measured['residual_m'])
    evidence['identity'].update(status='LIKELY_TARGET', selected_id=key,
        source='current RGB-D matched to the verified cargo in the same close', identity_proven=False)
    evidence['target'] = dict(id=key, camera=camera, observed=True,
        center=center.tolist(), extent=shape['extent'].tolist(),
        visible_z_min=float(shape['lo'][2]), visible_z_max=float(shape['hi'][2]),
        partial_geometry=True)
    evidence['holding'] = dict(status='HOLD_VERIFIED_BY_MOTION', gripper=scene['gripper'],
        effort_is_force_measurement=False, measured_object_to_tool_offset_world=(center-tool).tolist(),
        offset_valid_for_transport=True)
    evidence['status'] = 'HELD_TARGET_REOBSERVED'
    evidence.pop('visibility_limited', None)
    
    placement = evidence.pop('placement', None)
    if placement:
        evidence['placement'] = {name: placement[name] for name in
            ('relation', 'receiver_center', 'receiver_extent', 'rim_z') if name in placement}
    evidence.pop('progress', None)
    evidence.pop('rigid_motion_check', None)
    evidence['contradictions'] = [reason for reason in evidence.get('contradictions', []) if reason not in
        ('CONTACT_WITHOUT_OBJECT_MOTION', 'FULL_FOOTPRINT_OUTSIDE_SUPPORT_OR_OPENING', 'INFERRED_RIM_SUPPORT_OR_SUSPENSION')]
    evidence['completion_verified'] = False
    verifier.motion_hold_offset = center-tool
    verifier.previous = dict(step=step, center=center, extent=shape['extent'], tool=tool, id=key,
        closed_command=True, holding_status='HOLD_VERIFIED_BY_MOTION', identity_status='LIKELY_TARGET')
    verifier._tool_rotation_for_previous = np.asarray(scene['rotation']).copy()

