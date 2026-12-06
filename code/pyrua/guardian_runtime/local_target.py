
from types import SimpleNamespace

import numpy as np

from recovery_agent.sensor_frontend import _deproject_all, clusters_from_frame
from recovery_agent.target_matching import bind_anchor, compatible, distance, locate_translation


MIN_SUPPORT_CLEARANCE = .004  


def saved_frame(path):
    with np.load(path, allow_pickle=False) as arrays:
        return SimpleNamespace(**{key: arrays[key] for key in arrays.files})


def components(frame):
    
    return clusters_from_frame(frame, 'pose', cell_xy=.006, cell_z=.0125)


def geometric_reference(clean_frame, before_frame, close_xyz):
    _, clean = components(clean_frame)
    support, before = components(before_frame)
    recorded = bind_anchor(before, close_xyz)
    if recorded is None:
        return None
    anchor = bind_anchor(clean, close_xyz)
    if anchor is None or distance(anchor, recorded) > .035 or not compatible(anchor, recorded):
        
        
        sources = [c for c in clean if locate_translation(c,clean,before).target is recorded]
        if len(sources)!=1:
            return None
        anchor=sources[0]
    return clean,anchor,recorded,support


def close_shape(a,b):
    return all(abs(a[k]-b[k]) <= max(.009,.18*max(a[k],b[k])) for k in ('dx','dy','h'))


def geometric_binding(clean_frame, before_frame, close_xyz, current_frame):
    
    reference=geometric_reference(clean_frame,before_frame,close_xyz)
    if reference is None:
        return None
    clean,anchor,recorded,_=reference
    support,current=components(current_frame)
    association = associate_components(anchor, clean, recorded, current)
    if association is not None:
        target, code = association
        return recorded, target, support, code
    return None


def associate_components(anchor, clean, recorded, current):
    verdict=locate_translation(anchor,clean,current)
    if verdict.target is not None:
        return verdict.target,verdict.code
    if verdict.code == 'TARGET_AMBIGUOUS':
        return None
    
    
    nearby=[c for c in current if distance(recorded,c)<=.035 and close_shape(recorded,c)
            and not any(p is not anchor and distance(p,c)<.025 and close_shape(p,c) for p in clean)]
    if len(nearby)==1:
        return nearby[0], 'NEAR_LOCKED_SHAPE'
    return None


def semantic_instances(frame, query, native_step, folder, *, camera='cam_high'):
    
    from recovery_agent.agent_perception import segment_frame
    from recovery_agent.encore_agent import AgentApi

    reply, arrays = segment_frame(frame, query, camera, native_step, folder)
    decoder = object.__new__(AgentApi)
    decoder._segmentation_stats = {'filtered_masks': 0}
    masks = decoder._decode_instances({'segmentation': reply}, arrays, camera, native_step)
    return [m for m in masks if len(m['clean_points']) >= max(40, .50*m['mask'].sum())]


def source_queries(query):
    words = query.split(maxsplit=1)
    if len(words) == 2 and words[0] in {
            'black', 'blue', 'brown', 'green', 'grey', 'gray', 'red', 'white', 'yellow'}:
        return [query, words[1]]
    return [query]


def bind_pick_source(clean_frame, before_frame, close_xyz, query, folder, native_step, table):
    
    from recovery_agent.evidence_verifier import intent_reference

    if query:
        for index, text in enumerate(source_queries(query)):
            try:
                masks = semantic_instances(before_frame, text, native_step, folder/f'query_{index}')
            except (RuntimeError, ValueError, OSError):
                break
            masks = [m for m in masks if m['score'] >= .35]
            selected = intent_reference(masks, close_xyz, max_gap=.055)
            if selected is None and sum(intent_reference([m], close_xyz, max_gap=.055) is not None
                                        for m in masks) > 1:
                return None
            if selected is not None:
                return mask_reference(selected, masks, text, table, before_frame, native_step)

    reference = geometric_reference(clean_frame, before_frame, close_xyz)
    if reference is None:
        return None
    scene, anchor, recorded, support = reference
    return dict(recorded=recorded, anchor=anchor, scene=scene, query=query,
                support=support, method='COMPONENT')


def source_descriptions(query):
    
    if not query or query.split()[-1] in {'bowl', 'box', 'bottle', 'can', 'carton', 'cup', 'jar', 'plate'}:
        return ()
    return (f'{query} box', f'{query} bottle')


def direct_source(roles, masks):
    from guardian_runtime.terminal_relations import unique_contact

    if not roles.get('target_query') or roles.get('target_initial_phrase') != roles['target_query']:
        return None
    measured = [m for m in masks if len(m['clean_points']) >= 40
                and m['retained_fraction'] >= .50 and max(m['clean_extent']) <= .25]
    return unique_contact(measured, min_score=.65)


def expand_source_description(roles, masks, observe, *, descriptions=None):
    
    query = roles['target_query']
    candidates = []
    proposals = list(masks)
    descriptions = source_descriptions(query) if descriptions is None else descriptions
    for description in descriptions:
        observed = observe(description)
        proposals.extend(observed)
        selected = direct_source(roles, observed)
        if selected is not None:
            candidates.append((selected, description))
    if not candidates:
        return None, masks, query
    selected, description = max(candidates, key=lambda row: row[0]['score'])
    witnesses = [candidate for candidate, _ in candidates] + [m for m in masks if m['score'] >= .65]
    center = selected['clean_center']
    if any(np.linalg.norm(witness['clean_center']-center) >= .035 for witness in witnesses):
        return None, masks, query
    return selected, [selected, *(m for m in proposals
        if np.linalg.norm(m['clean_center']-center) >= .025)], description


def bind_initial_source(frame, roles, folder, native_step, table, *, expand=False):
    
    from guardian_runtime.terminal_relations import anchor_queries, select_adjacent_reference, unique_contact

    query = roles['target_query']
    try:
        masks = semantic_instances(frame, query, native_step, folder/'source')
        if not expand:
            masks = [m for m in masks if m['score'] >= .35]
        selected = None
        if roles['target_initial_phrase'] == query:
            selected = direct_source(roles, masks) if expand else unique_contact(masks, min_score=.65)
            if expand and selected is None:
                def observe(description):
                    return semantic_instances(frame, description, native_step,
                                              folder/f"source_{description.split()[-1]}")
                selected, masks, query = expand_source_description(roles, masks, observe)
        else:
            masks = [m for m in masks if m['score'] >= .35]
            for index, anchor in enumerate(anchor_queries(roles)):
                anchors = semantic_instances(frame, anchor, native_step, folder/f'anchor_{index}')
                match = select_adjacent_reference(masks, anchors)
                if match is not None:
                    selected = match[0]
                    break
    except (RuntimeError, ValueError, OSError):
        return None
    if selected is None:
        return None
    reference = mask_reference(selected, masks, query, table, frame, native_step)
    if expand:
        reference['alternate_query'] = roles['target_query']
    return reference


def mask_reference(selected, masks, query, table, frame, native_step):
    from recovery_agent.evidence_verifier import measured_component

    recorded = measured_component(selected)
    scene = [recorded if mask is selected else measured_component(mask) for mask in masks]
    return dict(recorded=recorded, anchor=recorded, scene=scene, query=query,
                support=source_support(recorded, table), method='MASK', frame=frame, native_step=native_step)


def source_support(component, table):
    floor = float(np.quantile(component['points'][:, 2], .02))
    return max(float(table), floor-.015)


def same_location(a, b):
    return distance(a, b) < .025 and abs(a['top']-b['top']) < .025 and compatible(a, b)


def match_rotated_source(reference, masks):
    
    from recovery_agent.evidence_verifier import color_distance, color_signature, measured_component, register_shape

    anchor = reference['anchor']
    signature = color_signature(anchor['colors'])
    matches = []
    for mask in masks:
        if mask['score'] < .35:
            continue
        candidate = measured_component(mask)
        if distance(anchor, candidate) > .22 or any(
                item is not anchor and same_location(item, candidate) for item in reference['scene']):
            continue
        color = color_distance(signature, color_signature(candidate['colors']))
        if color > .35:
            continue
        fit = register_shape(anchor['points'], candidate['points'])
        if fit and fit['reliable'] and fit['residual_m'] <= .012 and min(
                fit['reference_coverage'], fit['current_coverage']) >= .65:
            matches.append((fit['residual_m'] + .035*color, candidate))
    matches.sort(key=lambda row: row[0])
    if matches and (len(matches) == 1 or matches[1][0] - matches[0][0] >= .004):
        return matches[0][1]
    return None


def bind_initial_pick_source(clean, before, close_xyz, roles, folder, clean_step, before_step, table):
    
    if not roles:
        return None
    reference = bind_initial_source(clean, roles, folder/'initial', clean_step, table, expand=True)
    if reference is None:
        return None
    matched = reobserve_pick_source(reference, before, before_step, folder/'before_close',
                                    table, allow_rotation=True)
    if matched is None:
        return None
    target, support, method = matched
    if np.min(np.linalg.norm(target['points']-np.asarray(close_xyz), axis=1)) > .055:
        return None
    return dict(reference, recorded=target, support=support, method='INITIAL_SOURCE_'+method)


def observe_geometry_target(robot, folder, clean_frame, clean_step):
    
    from guardian_runtime.terminal_relations import placement_roles

    roles = placement_roles(robot.task_language)
    if roles is None:
        return dict(reason='NO_TRANSPORT_SOURCE')
    reference = bind_initial_source(saved_frame(clean_frame), roles, folder/'initial',
                                    clean_step, robot.table_z, expand=True)
    if reference is None:
        return dict(reason='INITIAL_GEOMETRY_SOURCE_UNBOUND')
    step = int(robot.sim_steps)
    current = reobserve_pick_source(reference, robot.capture('cam_high'), step, folder/'current',
                                    robot.table_z, allow_rotation=True)
    if current is None or int(robot.sim_steps) != step:
        return dict(reason='CURRENT_GEOMETRY_SOURCE_UNBOUND')
    target, support, code = current
    fit = shape_fit(target['points'], target['colors'], support)
    if fit is None:
        return dict(reason='CURRENT_GEOMETRY_SHAPE_UNUSABLE')
    recorded = reference['recorded']
    return dict(target_fit=fit, target_reference=reference_cloud(recorded['points'], recorded['colors']),
                binding=code, native_step=step)


def reobserve_pick_source(reference, frame, native_step, folder, table, *, allow_rotation=False):
    
    from recovery_agent.evidence_verifier import measured_component

    if reference['method'] == 'MASK':
        anchor = reference['anchor']
        queries = source_queries(reference['query'])
        alternate = reference.get('alternate_query')
        if allow_rotation and alternate and alternate not in queries:
            queries.append(alternate)
        for index, query in enumerate(queries):
            location = folder if index == 0 else folder/f'alternate_{index}'
            scene = reference['scene']
            try:
                if index:
                    
                    
                    
                    prior = semantic_instances(reference['frame'], query, reference['native_step'],
                                               folder/f'reference_alternate_{index}')
                    wider = [measured_component(mask) for mask in prior if mask['score'] >= .35]
                    scene = [*scene, *(item for item in wider if not same_location(anchor, item))]
                masks = semantic_instances(frame, query, native_step, location)
            except (RuntimeError, ValueError, OSError):
                return None
            current = [measured_component(mask) for mask in masks if mask['score'] >= .35]
            association = associate_components(anchor, scene, reference['recorded'], current)
            if association is not None:
                target, code = association
                if not any(item is not anchor and same_location(item, target) for item in scene):
                    return target, source_support(target, table), code
            if allow_rotation:
                target = match_rotated_source(dict(reference, scene=scene), masks)
                if target is not None:
                    return target, source_support(target, table), 'MATCHED_CURRENT_RIGID_POSE'
        return None

    support, current = components(frame)
    association = associate_components(reference['anchor'], reference['scene'],
                                       reference['recorded'], current)
    if association is None:
        return None
    target, code = association
    return target, support, code


def reference_cloud(points,colors):
    p=np.asarray(points)
    c=np.asarray(colors)
    indices=np.linspace(0,len(p)-1,min(480,len(p)),dtype=int)
    return dict(points=p[indices].tolist(),colors=c[indices].tolist())


def shape_fit(points, colors, support):
    
    points = np.asarray(points, float)
    if len(points) < 30 or not np.isfinite(points).all() or not np.isfinite(support):
        return None
    xy = points[:, :2]
    _, axes = np.linalg.eigh(np.cov(xy.T))
    long = axes[:, -1]
    short = np.array([-long[1], long[0]])
    uv = np.column_stack((xy @ long, xy @ short))
    lo, hi = np.quantile(uv, [.015, .985], axis=0)
    top = float(np.quantile(points[:, 2], .99))
    if not .012 <= top-support <= .25 or max(hi-lo) > .23:
        return None
    center = np.r_[.5*(lo+hi) @ np.vstack((long, short)), (support+top)/2]
    corners = [np.r_[u*long+v*short, z].tolist() for u in (lo[0], hi[0])
               for v in (lo[1], hi[1]) for z in (support, top)]
    return dict(center=center.tolist(), corners=corners, color=np.mean(colors, axis=0).tolist(),
                support=float(support), top=top)


def pose_evidence(frame, fit, before, rotation_before, tool, rotation, gap, *,
                  lifting, tracking=False):
    
    tool, before = np.asarray(tool, float), np.asarray(before, float)
    transform = np.asarray(rotation_before) @ np.asarray(rotation).T
    expected = (np.asarray(fit['corners'])-before) @ transform+tool
    lo, hi = expected.min(0), expected.max(0)
    rgb, valid, x, y, z = _deproject_all(frame)
    robot_mask = getattr(frame, 'robot_self_mask', None)
    if robot_mask is not None:
        valid = valid & ~np.asarray(robot_mask, bool)
    color = np.asarray(fit['color'])
    mask = (valid & (x>=lo[0]-.012) & (x<=hi[0]+.012)
            & (y>=lo[1]-.012) & (y<=hi[1]+.012)
            & (z>=lo[2]-.006) & (z<=hi[2]+.010)
            & (np.linalg.norm(rgb.astype(float)-color, axis=-1)<80.))
    count = int(mask.sum())
    report = dict(verified=False, pixels=count, reason='LOCKED_VOLUME_UNOBSERVED')
    if count < 100:
        return report
    points = np.column_stack((x[mask], y[mask], z[mask]))
    a, b = np.quantile(points, [.02, .98], axis=0)
    if np.any((b-a)[:2] < .40*(hi-lo)[:2]):
        return report
    center = (a+b)/2
    center[2] = np.quantile(points[:, 2], .99)-(hi[2]-lo[2])/2
    object_delta = center-np.asarray(fit['center'])
    tool_delta = tool-before
    expected_center = ((np.asarray(fit['center'])-before) @ transform+tool
                       if tracking else np.asarray(fit['center'])+tool_delta)
    residual = float(np.linalg.norm(center-expected_center))
    report.update(center=center.tolist(), object_lift_m=float(object_delta[2]),
                  tool_lift_m=float(tool_delta[2]), following_error_m=residual)
    if not lifting:
        report.update(verified=residual<=.030, reason='CLOSE_VOLUME_OBSERVED' if residual<=.030 else 'TARGET_MOVED')
        return report
    supported = center[2]-(hi[2]-lo[2])/2 <= fit['support']+.015
    verified = bool(.003 < gap < .070 and (tracking or tool_delta[2]>.025)
                    and residual<.035 and not supported)
    report.update(verified=verified, reason='ENCORE_POSE_HOLD_VERIFIED' if verified else 'ATTACHMENT_NOT_VERIFIED')
    return report


def refresh_transport_reference(guardian, fit, rotation_before, close_step, report):
    from avoidance.diagnostic_core import ObjectEvidence

    tool = np.asarray(report['tool'])
    rotation = np.asarray(report['rotation'])
    center = np.asarray(report['center'])
    
    
    transform = np.asarray(rotation_before) @ rotation.T
    corners = (np.asarray(fit['corners'])-np.asarray(fit['center'])) @ transform+center
    refreshed = dict(fit,center=center.tolist(),corners=corners.tolist())
    guardian._local_hold_context = (refreshed,tool,rotation,close_step)
    guardian.target_before = ObjectEvidence(center=center.tolist(),
        extent=np.ptp(corners,axis=0).tolist(),supported=False,follows_tool=True)
    guardian._log('LOCAL_TARGET_REFERENCE_UPDATED',native_step=report['native_step'],
                  close_step=close_step,center=center.tolist())


def observe_hold(guardian, fit, before, rotation_before, *, lifting, close_step=None):
    return guardian.prim.env._client.call('env.terminal_agent',
        kwargs=dict(op='local_hold_evidence', fit=fit,
                    before=None if before is None else np.asarray(before).tolist(),
                    rotation_before=None if rotation_before is None else np.asarray(rotation_before).tolist(),
                    lifting=lifting,
                    close_step=close_step), timeout_s=30)['data']


def reobserve_transport(guardian):
    context = getattr(guardian,'_local_hold_context',None)
    if context is None:
        return False
    fit, tool, rotation, close_step = context
    try:
        report = observe_hold(guardian,fit,tool,rotation,lifting=True,close_step=close_step)
    except (RuntimeError, ValueError, OSError):
        return False
    if not report['verified']:
        if report['reason']=='CLOSE_CONTEXT_CHANGED':
            guardian._local_hold_context=None
        return False
    
    
    if report['following_error_m']<=.015:
        refresh_transport_reference(guardian,fit,rotation,close_step,report)
    guardian._log('DIAGNOSIS',point='after_move_pose_hold',diag='HOLD_VERIFIED',
                  native_step=report.get('native_step'),close_step=close_step,center=report.get('center'),
                  gap=guardian.gap(),following_error_m=report['following_error_m'])
    return True
