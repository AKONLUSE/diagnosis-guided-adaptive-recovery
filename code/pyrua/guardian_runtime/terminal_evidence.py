





import base64
import io
import json
from pathlib import Path
import re
from copy import deepcopy
from functools import wraps

import numpy as np

ORIGINALS = {}
MIN_RECEIVER_SCORE = .65
MIN_RECEIVER_SCORE_GAP = .15


def release_prediction_status(g):
    history = getattr(g, '_native_command_history', [])
    closes = [i for i, row in enumerate(history)
              if row.get('op') == 'grip' and row.get('width', 1.) < .025]
    releases = [i for i, row in enumerate(history)
                if row.get('op') == 'grip' and row.get('width', 0.) >= .025]
    if not closes or not releases:
        return dict(eligible=False, reason='NO_CLOSE_RELEASE_PAIR')
    close, release = closes[-1], releases[-1]
    close_step = history[close].get('start_step')
    release_step = history[release].get('start_step')
    ordered = (release > close and close_step is not None and release_step is not None
               and release_step >= close_step)
    return dict(eligible=ordered, reason='LATEST_CLOSE_THEN_RELEASE' if ordered
                else 'RELEASE_PRECEDES_LATEST_CLOSE', close_step=close_step,
                release_step=release_step)


def receiver_candidates(proposals):
    from recovery_agent.evidence_verifier import measured_component
    from recovery_agent.target_matching import compatible, distance
    rows = []
    for proposal in proposals:
        if proposal.get('camera') != 'cam_high':
            continue
        points = np.asarray(proposal.get('clean_points', proposal.get('points', [])))
        score = proposal.get('score')
        if points.ndim != 2 or points.shape[1] != 3 or len(points) < 40:
            continue
        if not np.isfinite(points).all() or score is None or not np.isfinite(score):
            continue
        component = measured_component(proposal)
        if not (.045 < min(component['dx'], component['dy']) < .5 and component['h'] < .42):
            continue
        rows.append(dict(component=component, score=float(score), id=proposal['id'],
                         native_step=proposal.get('native_step')))
    unique = []
    for row in sorted(rows, key=lambda r: -r['score']):
        if not any(distance(row['component'], old['component']) < .025 and
                   compatible(row['component'], old['component']) for old in unique):
            unique.append(row)
    return unique


def select_receiver_reference(semantic):
    rows = receiver_candidates(semantic.get('receiver', []))
    selected = rows[0] if rows else None
    eligible = (selected is not None and selected['score'] >= MIN_RECEIVER_SCORE
                and (len(rows) == 1 or selected['score'] - rows[1]['score'] >= MIN_RECEIVER_SCORE_GAP))
    return selected if eligible else None, rows


def associate_receiver(selected, initial_rows, semantic, native_step):
    from recovery_agent.target_matching import locate_translation, distance
    if selected is None:
        return None, dict(status='INITIAL_RECEIVER_AMBIGUOUS_OR_UNOBSERVED')
    proposals = [p for p in semantic.get('receiver', []) if p.get('native_step') == native_step]
    rows = receiver_candidates(proposals)
    anchor = selected['component']
    verdict = locate_translation(anchor, [r['component'] for r in initial_rows],
                                 [r['component'] for r in rows])
    if verdict.target is None or verdict.code not in ('TARGET_AT_REFERENCE', 'MATCHED_XY_DISPLACEMENT'):
        return None, dict(status=verdict.code, initial_id=selected['id'], native_step=native_step)
    row = next(r for r in rows if r['component'] is verdict.target)
    shift = np.array([verdict.target['cx'] - anchor['cx'], verdict.target['cy'] - anchor['cy'], 0.])
    if row['score'] < MIN_RECEIVER_SCORE or abs(verdict.target['top'] - anchor['top']) > .02:
        return None, dict(status='CURRENT_RECEIVER_GEOMETRY_OR_CONFIDENCE_UNCERTAIN',
                          initial_id=selected['id'], native_step=native_step)
    component = deepcopy(anchor)
    component['points'] = np.asarray(anchor['points']) + shift
    component['cx'] += shift[0]
    component['cy'] += shift[1]
    evidence = dict(status=verdict.code, initial_id=selected['id'], current_id=row['id'],
                    native_step=native_step, translation_world=shift.tolist(),
                    current_score=row['score'], identity_proven=False,
                    geometry_source='historical RGB-D receiver shape translated by current measured association',
                    matcher='existing unique missing-to-new translation matcher')
    return component, evidence


def receiver_depth_anchor(component, binding, semantic):
    from recovery_agent.evidence_verifier import reference_receiver

    if (semantic.get('roles') or {}).get('relation') != 'in':
        return None
    item = next((p for p in semantic.get('receiver', []) if p['id'] == binding['current_id']), None)
    if item is None:
        return None
    points = np.asarray(item['clean_points'])
    colors = np.asarray(item['clean_colors'])
    region = reference_receiver(component['points'], 'in')
    rim = points[:, 2] >= region['rim_z'] - .03
    points, colors = points[rim], colors[rim]
    _, indices = np.unique(np.floor(points/.004).astype(int), axis=0, return_index=True)
    if len(indices) < 40:
        return None
    indices.sort()
    indices = indices[np.linspace(0, len(indices)-1, min(256, len(indices)), dtype=int)]
    return dict(component=component, binding=binding, points=points[indices], colors=colors[indices].astype(float))


def reobserve_receiver(anchor, capture, step):
    from scipy.spatial import cKDTree
    from guardian_runtime.terminal_hold import _cloud, _patch_support

    if anchor is None or not callable(capture):
        return None
    expected = anchor['points']
    try:
        state, frame = capture('cam_high')
        if state['step'] != step or not state['closed']:
            return None
        points, colors = _cloud(frame, bounds=(expected.min(0)-.01, expected.max(0)+.01))
        if len(points) < 40:
            return None
        support = _patch_support(cKDTree(points), colors.astype(float), expected, anchor['colors'])
    except (RuntimeError, OSError, ValueError):
        return None
    if support is None:
        return None
    matched, current, residual = support
    coverage = len(matched)/len(expected)
    displacement = np.median(points[current]-expected[matched], axis=0)
    if coverage < .75 or residual > .004 or np.linalg.norm(displacement) > .005:
        return None
    binding = dict(anchor['binding'], status='CURRENT_RGBD_RIM_MATCH', native_step=step,
        geometry_source='prior associated receiver rim supported by current public RGB-D',
        matched_fraction=float(coverage), residual_m=residual, reference_step=anchor['binding']['native_step'])
    
    
    
    return anchor['component'], binding


NATIVE_ADJECTIVES = 'small|short|tall|large|red|brown|white|yellow|orange|green|blue|black|gray|grey'
NATIVE_CONTAINERS = 'box|bottle|carton|can|package|jar'
NATIVE_PACKAGING = re.compile(
    rf'^(?:the |a )?((?:(?:{NATIVE_ADJECTIVES}) ){{1,3}}(?:{NATIVE_CONTAINERS}))\b',
    re.IGNORECASE)


def initial_description_hints(directory, native_step, query, *, camera='agentview'):
    
    if directory is None or native_step != 0 or not query:
        return {}
    query = ' '.join(query.split())
    named = re.compile(
        rf'(?:the |a )?(?:(?:{NATIVE_ADJECTIVES}|and) ){{0,6}}{re.escape(query)}'
        rf'(?: (?:{NATIVE_CONTAINERS}))?', re.IGNORECASE)
    proposals = {}
    for path in sorted(Path(directory).glob('segment_00_*.json')):
        try:
            record = json.loads(path.read_text())
            if not isinstance(record, dict):
                continue
            point = np.asarray(record.get('world_xyz'), float)
            prompt = ' '.join(str(record.get('prompt') or '').split())
            score = float(record.get('score') or 0.)
            if (record.get('source_step') != 0 or record.get('camera') != camera
                    or record.get('found') is not True or not np.isfinite(score) or score < .50
                    or point.shape != (3,) or not np.isfinite(point).all()):
                continue
        except (OSError, ValueError, TypeError):
            continue
        if named.fullmatch(prompt):
            description = prompt
        elif camera == 'agentview' and (phrase := NATIVE_PACKAGING.match(prompt)) is not None:
            description = f"the {phrase[1].lower()} of {query}"
        else:
            continue
        proposals.setdefault(description, []).append(point)
        if len(proposals) >= 3:
            break
    return proposals


def recover_source_reference(api):
    
    from guardian_runtime.local_target import direct_source, expand_source_description, source_descriptions
    from guardian_runtime.terminal_geometry import measured_initial_support
    from recovery_agent.evidence_verifier import geometry, measured_component

    verifier = api._verifier
    reference = getattr(api, '_reference_semantic', None)
    binding = verifier.reference_binding
    if not reference or binding.get('status') in ('BOUND_NATIVE_PICK','INITIAL_MASK_BOUND_TO_PUBLIC_ADJACENCY'):
        return
    roles = reference['roles']
    query = roles['target_query']
    if roles['target_initial_phrase'] != query:
        return  
    masks = reference['target']
    native_binding = binding.get('status') == 'INITIAL_MASK_BOUND_TO_NATIVE_CLOSE'
    if native_binding and any(m['id'] == binding.get('initial_id') and m['score'] >= .65 for m in masks):
        return
    selected = direct_source(roles, masks)
    description_provenance = None
    if selected is None:
        step = reference['native_step']
        directory = getattr(api._g, '_native_segment_directory', None)

        def observe(description, view, op, **kwargs):
            try:
                reply, arrays = api._segment_request(op, query=description, **kwargs)
                if view == 'cam_arm_wrist' and int(api.steps()) != step:
                    return []
                found = api._decode_instances(reply, arrays, view, step)
                for index, item in enumerate(found):
                    item['id'] = f"INITIAL_TARGET_{view.upper()}_{description.split()[-1].upper()}{index}"
                return found
            except (OSError, RuntimeError, ValueError) as exc:
                reference['errors'].append(dict(role='target', query=description, camera=view, error=str(exc)[:300]))
                return []

        frame = api._g._pose_clean_observation[0]
        packet = io.BytesIO()
        np.savez_compressed(packet, rgb=np.asarray(frame.rgb), depth=np.asarray(frame.depth),
                            intrinsics=np.asarray(frame.intrinsics), t_base_cam=np.asarray(frame.t_base_cam))
        encoded = base64.b64encode(packet.getvalue()).decode()

        def observe_high(description):
            return observe(description, 'cam_high', 'agent_segment_reference',
                           frame_npz_b64=encoded, reference_step=step)

        def observe_wrist(description):
            return observe(description, 'cam_arm_wrist', 'agent_segment', camera='cam_arm_wrist')

        def use_hints(proposals, observe):
            def anchored(description):
                found = observe(description)
                candidate = direct_source(roles, found)
                if candidate is None or min(np.linalg.norm(candidate['clean_center']-p)
                                            for p in proposals[description]) >= .035:
                    return []
                return found
            return expand_source_description(roles, masks, anchored, descriptions=proposals)

        selected, masks, query = expand_source_description(roles, masks, observe_high)
        if selected is None and source_descriptions(query):
            proposals = initial_description_hints(directory, step, query)
            selected, masks, query = use_hints(proposals, observe_high)
            if selected is not None:
                description_provenance = 'CURRENT_EPISODE_INITIAL_NATIVE_OBSERVATION'
        if selected is None:
            proposals = initial_description_hints(directory, step, query, camera='wrist')
            if proposals and int(api.steps()) == step:
                selected, masks, query = use_hints(proposals, observe_wrist)
                if selected is not None:
                    description_provenance = 'CURRENT_EPISODE_INITIAL_NATIVE_WRIST_OBSERVATION'
    if selected is None:
        return
    if native_binding:
        initial = geometry(verifier.reference_target['points'])['center']
        if np.linalg.norm(selected['clean_center']-initial) >= .035:
            return
    if query != roles['target_query']:
        api._terminal_source_query = query
    reference['target'] = masks
    reference['target_observation_query'] = query
    verifier.reference_target = measured_component(selected)
    verifier.reference_binding = dict(status='INITIAL_MASK_BOUND_TO_INSTRUCTION', initial_id=selected['id'],
        reference_step=reference['native_step'], query=query, prior_binding_status=binding.get('status'),
        identity_proven=False)
    if description_provenance is not None:
        verifier.reference_binding['description_provenance'] = description_provenance
    verifier._initial_semantic_others = [measured_component(m) for m in masks if m is not selected]
    context = getattr(verifier, 'reference_context', None)
    verifier._measured_source_support = measured_initial_support(verifier.reference_target['points'],
        [] if context is None else context)


def install():
    if ORIGINALS:
        return
    from recovery_agent import encore_agent, evidence_verifier
    from guardian_runtime.terminal_relations import contact_roles, observe_contact, placement_roles
    cls = evidence_verifier.EvidenceVerifier
    ORIGINALS.update(module=encore_agent, cls=cls, build_scene=encore_agent.build_scene,
                     transport_roles=encore_agent.transport_roles,
                     semantic_observation=encore_agent.semantic_observation,
                     init=cls.__init__,bind_reference=cls.bind_reference, measure=cls.measure,
                     stationary_distractor=cls._stationary_distractor, identity=cls._identity)

    def use_locked_source(verifier):
        locked=getattr(getattr(verifier,'g',None),'_locked_source',None)
        if locked is not None:
            verifier.reference_target=deepcopy(locked)
            verifier.reference_binding=dict(status='BOUND_NATIVE_PICK',identity_proven=False)

    @wraps(ORIGINALS['init'])
    def init(self,g):
        ORIGINALS['init'](self,g)
        use_locked_source(self)

    @wraps(ORIGINALS['semantic_observation'])
    def semantic_observation(api, instruction):
        import os

        result = ORIGINALS['semantic_observation'](api, instruction)
        query = getattr(api, '_terminal_source_query', None)
        if query and os.environ.get('GD_AGENT_SAM3') == '1':
            previous = api._automatic_semantics
            api._automatic_semantics = True
            try:
                for camera in api.cameras:
                    try:
                        found = api.segment(query, camera)
                    except (RuntimeError, OSError, ValueError) as error:
                        result['errors'].append(dict(role='target', query=query, camera=camera, error=str(error)[:300]))
                        continue
                    for item in found:
                        item['id'] = 'T'+str(len(result['target']))
                        result['target'].append(item)
            finally:
                api._automatic_semantics = previous
        roles = contact_roles(instruction)
        if roles is None or os.environ.get('GD_AGENT_SAM3') != '1':
            return result

        def observe(query):
            try:
                return api.segment(query, 'cam_high')
            except (RuntimeError, OSError, ValueError) as error:
                result['errors'].append(dict(role='contact', query=query, error=str(error)[:300]))
                return []

        previous = api._automatic_semantics
        api._automatic_semantics = True
        try:
            result['contact'] = observe_contact(roles, observe)
        finally:
            api._automatic_semantics = previous
        return result

    @wraps(ORIGINALS['build_scene'])
    def build_scene(g, obs, api):
        scene = ORIGINALS['build_scene'](g, obs, api)
        handoff = getattr(g, '_recovery_handoff', None)
        if handoff is not None:
            scene['recovery_handoff'] = handoff
        temporal = release_prediction_status(g)
        scene['legacy_hints']['release_prediction_temporal_check'] = temporal
        if not temporal['eligible']:
            scene['legacy_hints'].pop('last_released_target_prediction', None)
        if getattr(g,'_locked_source',None) is not None:
            scene['legacy_hints']['source_reference']='BOUND_NATIVE_PICK'
        return scene

    @wraps(ORIGINALS['bind_reference'])
    def bind_reference(self, semantic):
        result = ORIGINALS['bind_reference'](self, semantic)
        from recovery_agent.evidence_verifier import measured_component
        selected_id = getattr(self, 'reference_binding', {}).get('initial_id')
        use_locked_source(self)
        self._initial_semantic_others = [measured_component(m) for m in semantic.get('target', [])
            if m['id'] != selected_id and len(m.get('clean_points', m.get('points', []))) >= 40]
        self._receiver_selected, self._receiver_initial_rows = select_receiver_reference(semantic)
        
        
        self.__dict__.pop('receiver_component', None)
        if self._receiver_selected is not None:
            self.receiver_component = deepcopy(self._receiver_selected['component'])
        return result

    @wraps(ORIGINALS['stationary_distractor'])
    def stationary_distractor(self, instance, target_initial_center):
        clean = getattr(self.g, '_pose_clean_observation', None)
        extra = getattr(self, '_initial_semantic_others', [])
        if clean is None or not extra:
            return ORIGINALS['stationary_distractor'](self, instance, target_initial_center)
        
        
        
        self.g._pose_clean_observation = (clean[0], clean[1], [*clean[2], *extra], clean[3])
        try:
            result = ORIGINALS['stationary_distractor'](self, instance, target_initial_center)
        finally:
            self.g._pose_clean_observation = clean
        if result is not None and result['initial_component'] >= len(clean[2]):
            result = dict(result, evidence_source='saved initial semantic mask')
        return result

    @wraps(ORIGINALS['identity'])
    def identity(self, semantic, scene):
        from recovery_agent.evidence_verifier import geometry
        reference = self.reference_target
        if reference is None:
            return ORIGINALS['identity'](self, semantic, scene)
        center = geometry(reference['points'])['center']
        rejected = []
        admitted = []
        for proposal in semantic.get('target', []):
            contradiction = self._stationary_distractor(proposal, center)
            if contradiction is None:
                admitted.append(proposal)
            else:
                rejected.append(dict(id=proposal['id'], counter_evidence=contradiction))
        if not rejected:
            return ORIGINALS['identity'](self, semantic, scene)
        result, best = ORIGINALS['identity'](self, dict(semantic, target=admitted), scene)
        
        
        self.instances.update({m['id']: m for m in semantic.get('target', [])})
        result['excluded_initial_distractors'] = rejected
        if best is None:
            result.update(status='SOURCE_IDENTITY_CONTRADICTED', selected_id=None,
                          reason='Observed candidates match other initial objects; reobserve the original source.')
        return result, best

    @wraps(ORIGINALS['measure'])
    def measure(self, semantic, scene):
        if not hasattr(self, '_receiver_selected'):
            return ORIGINALS['measure'](self, semantic, scene)
        step = int(scene['native_step'])
        component, binding = associate_receiver(self._receiver_selected,
            self._receiver_initial_rows, semantic, step)
        if component is not None:
            self._receiver_depth_anchor = receiver_depth_anchor(component, binding, semantic)
        elif binding['status'] == 'TARGET_UNOBSERVABLE' and scene.get('gripper_command_closed'):
            capture = getattr(getattr(self.g, 'api', None), 'capture_hold', None)
            observed = reobserve_receiver(getattr(self, '_receiver_depth_anchor', None), capture, step)
            if observed is not None:
                component, binding = observed
        self.__dict__.pop('receiver_component', None)
        context = getattr(self, 'reference_context', None)
        if component is not None:
            self.receiver_component = component
            if context is not None:
                self.reference_context = np.asarray(context) + np.asarray(binding['translation_world'])
        try:
            result = ORIGINALS['measure'](self, semantic, scene)
        finally:
            self.reference_context = context
        result['receiver_binding'] = binding
        if result.get('placement') and component is not None:
            result['placement']['receiver_geometry_source'] = binding['geometry_source']
        return result

    encore_agent.transport_roles = placement_roles
    encore_agent.semantic_observation = semantic_observation
    encore_agent.build_scene = build_scene
    cls.__init__ = init
    cls.bind_reference = bind_reference
    cls.measure = measure
    cls._stationary_distractor = stationary_distractor
    cls._identity = identity


def uninstall():
    if ORIGINALS:
        ORIGINALS['module'].transport_roles = ORIGINALS['transport_roles']
        ORIGINALS['module'].semantic_observation = ORIGINALS['semantic_observation']
        ORIGINALS['module'].build_scene = ORIGINALS['build_scene']
        ORIGINALS['cls'].__init__ = ORIGINALS['init']
        ORIGINALS['cls'].bind_reference = ORIGINALS['bind_reference']
        ORIGINALS['cls'].measure = ORIGINALS['measure']
        ORIGINALS['cls']._stationary_distractor = ORIGINALS['stationary_distractor']
        ORIGINALS['cls']._identity = ORIGINALS['identity']
        ORIGINALS.clear()
