
import base64
import io
import re

import numpy as np


OPEN_THEN_PLACE = re.compile(
    r'open (?:the )?(.+?) and (?:put|place) (?:the )?(.+?) (?:inside|in it)')


def placement_roles(instruction):
    from recovery_agent.agent_contract import transport_roles

    text = instruction.strip().lower().rstrip(' .')
    match = OPEN_THEN_PLACE.fullmatch(text)
    if match:
        drawer, source = match.groups()
        return dict(target_query=source, target_initial_phrase=source, receiver_query=drawer, relation='in')
    roles = transport_roles(instruction)
    if roles is not None:
        roles['target_query'] = roles['target_query'].split(' from ', 1)[0]
    return roles


def contact_roles(instruction):
    
    text = instruction.strip().lower().rstrip(' .')
    sequence = OPEN_THEN_PLACE.fullmatch(text)
    if sequence and sequence[1].endswith(' drawer'):
        return dict(action='open', target_query=sequence[1], anchor_query='cabinet')
    push = re.fullmatch(r'push (?:the )?(.+?) to the (front|back|left|right) of (?:the )?(.+)', text)
    if push:
        target, direction, anchor = push.groups()
        return dict(action='push', target_query=target, anchor_query=anchor, direction=direction)
    joint = re.fullmatch(r'(open|close|turn on|turn off) (?:the )?(.+?)(?: of (?:the )?(.+))?', text)
    if joint and not re.search(r'\band\b', text):
        action, target, anchor = joint.groups()
        return dict(action=action, target_query=target, anchor_query=anchor)
    return None


def unique_contact(proposals, min_score=.5):
    ranked = sorted(proposals, key=lambda row: -float(row['score']))
    if ranked and ranked[0]['score'] >= min_score and (
            len(ranked) == 1 or ranked[0]['score']-ranked[1]['score'] >= .15):
        return ranked[0]
    return None


def ordinal_handle(anchor, proposals, ordinal):
    center = np.asarray(anchor['clean_center'])
    half_extent = np.asarray(anchor['clean_extent']) / 2
    handles = [p for p in proposals if p['score'] >= .55 and np.all(
        np.abs(np.asarray(p['clean_center'])-center) <= half_extent+.035)]
    handles.sort(key=lambda p: p['clean_center'][2])
    heights = np.array([p['clean_center'][2] for p in handles])
    if len(handles) < 3 or np.any(np.diff(heights) < .025):
        return None
    if ordinal == 'middle' and len(handles) % 2 == 0:
        return None
    index = {'bottom': 0, 'middle': len(handles)//2, 'top': -1}[ordinal]
    
    
    if heights[-1] < center[2]+.35*half_extent[2] or heights[0] > center[2]-.35*half_extent[2]:
        return None
    return handles[index]


def observe_contact(roles, observe):
    anchor_query = roles.get('anchor_query')
    target_query = roles['target_query']
    anchor = unique_contact(observe(anchor_query)) if anchor_query else None
    drawer = re.fullmatch(r'(top|middle|bottom) drawer', target_query)
    if drawer:
        target_query = 'drawer handle'
        target = ordinal_handle(anchor, observe(target_query), drawer[1]) if anchor is not None else None
    else:
        target = unique_contact(observe(target_query))

    def summarize(mask, query):
        if mask is None:
            return None
        return dict(id=mask['id'], query=query, center=np.asarray(mask['clean_center']).tolist(),
                    score=float(mask['score']))

    return dict(roles=roles, target=summarize(target, target_query),
                anchor=summarize(anchor, anchor_query))


def anchor_queries(roles):
    subject = roles.get('target_query', '')
    phrase = roles.get('target_initial_phrase', '')
    match = re.fullmatch(re.escape(subject) + r' next to (?:the )?([a-z][a-z ]{0,50})', phrase)
    if not subject or not match:
        return []
    anchor = match.group(1).strip()
    if any(word in anchor.split() for word in ('and', 'or', 'next', 'between')):
        return []
    queries = [anchor]
    words = anchor.split()
    if len(words) == 2 and words[1] == 'box':
        content = words[0] if words[0].endswith('s') else words[0] + 's'
        queries.append(f'box of {content}')
    return queries


def select_adjacent_reference(targets, anchors):
    from recovery_agent.evidence_verifier import geometry

    anchors = sorted(anchors, key=lambda row: -float(row['score']))
    if not anchors or anchors[0]['score'] < .65:
        return None
    if len(anchors) > 1 and anchors[0]['score'] - anchors[1]['score'] < .15:
        return None
    anchor = anchors[0]
    bounds = geometry(anchor['clean_points'])
    candidates = []
    for item in targets:
        if len(item['clean_points']) < 40:
            continue
        target = geometry(item['clean_points'])
        if abs(target['lo'][2] - bounds['lo'][2]) > .018:
            continue
        gap = np.maximum(np.maximum(bounds['lo'][:2] - target['hi'][:2],
                                    target['lo'][:2] - bounds['hi'][:2]), 0.)
        distance = float(np.linalg.norm(gap))
        if distance >= .003:
            candidates.append((distance, item))
    candidates.sort(key=lambda row: row[0])
    if not candidates or candidates[0][0] > .06:
        return None
    if len(candidates) > 1 and candidates[1][0] - candidates[0][0] < .025:
        return None
    return candidates[0][1], dict(anchor_score=float(anchor['score']), gap_m=candidates[0][0],
        runner_up_gap_m=candidates[1][0] if len(candidates) > 1 else None)


def resolve_adjacency_reference(api):
    
    from recovery_agent.evidence_verifier import measured_component
    from guardian_runtime.terminal_geometry import measured_initial_support

    verifier = api._verifier
    previous = verifier.reference_binding
    if previous.get('status') not in ('NO_RECORDED_GRASP_INTENT', 'INITIAL_SEMANTIC_INTENT_AMBIGUOUS',
                                     'INITIAL_MASK_BOUND_TO_NATIVE_CLOSE'):
        return
    reference = getattr(api, '_reference_semantic', None)
    clean = getattr(api._g, '_pose_clean_observation', None)
    if not reference or not clean or not reference['target']:
        return
    queries = anchor_queries(reference['roles'])
    if not queries:
        return
    frame = clean[0]
    packet = io.BytesIO()
    np.savez_compressed(packet, rgb=np.asarray(frame.rgb), depth=np.asarray(frame.depth),
        intrinsics=np.asarray(frame.intrinsics), t_base_cam=np.asarray(frame.t_base_cam))
    encoded = base64.b64encode(packet.getvalue()).decode()
    for query in queries:
        try:
            reply, arrays = api._segment_request('agent_segment_reference', query=query,
                frame_npz_b64=encoded, reference_step=reference['native_step'])
            anchors = api._decode_instances(reply, arrays, 'cam_high', reference['native_step'])
        except (RuntimeError, ValueError, OSError) as error:
            reference['errors'].append(dict(role='target_adjacency_anchor',error=str(error)[:300]))
            return
        match = select_adjacent_reference(reference['target'], anchors)
        if match is None:
            continue
        selected, evidence = match
        verifier.reference_target = measured_component(selected)
        verifier.reference_binding = dict(status='INITIAL_MASK_BOUND_TO_PUBLIC_ADJACENCY',
            initial_id=selected['id'], reference_step=reference['native_step'], anchor_query=query,
            prior_binding_status=previous.get('status'), prior_initial_id=previous.get('initial_id'),
            corrected_conflicting_intent=(previous.get('initial_id') is not None and
                                          previous['initial_id'] != selected['id']),
            identity_proven=False, **evidence)
        verifier._initial_semantic_others = [measured_component(item) for item in reference['target']
            if item['id'] != selected['id'] and len(item['clean_points']) >= 40]
        context = getattr(verifier, 'reference_context', None)
        verifier._measured_source_support = measured_initial_support(
            verifier.reference_target['points'], [] if context is None else context)
        return
