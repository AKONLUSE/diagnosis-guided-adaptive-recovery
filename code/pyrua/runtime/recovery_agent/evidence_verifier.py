





import itertools
import numpy as np
from scipy.spatial import ConvexHull, cKDTree


def geometry(points):
    p = np.asarray(points, float).reshape(-1, 3)
    p = p[np.isfinite(p).all(1)]
    if len(p) < 12:
        raise ValueError('at least 12 finite points required')
    lo, hi = np.quantile(p, [.02, .98], axis=0)
    center = (lo + hi) / 2
    cov = np.cov(p.T)
    eig, axes = np.linalg.eigh(cov)
    return dict(center=center, extent=hi-lo, lo=lo, hi=hi,
                axes=axes[:, ::-1], eigenvalues=eig[::-1])


def connected_members(points, pitch=.006):
    
    p = np.asarray(points, float).reshape(-1, 3)
    voxels = np.floor(p / pitch).astype(int)
    keys, inverse, count = np.unique(voxels, axis=0, return_inverse=True, return_counts=True)
    lookup = {tuple(k): i for i, k in enumerate(keys)}
    seen = set(); groups = []
    offsets = list(itertools.product((-1, 0, 1), repeat=3))
    for i in range(len(keys)):
        if i in seen:
            continue
        seen.add(i); stack = [i]; group = []
        while stack:
            j = stack.pop(); group.append(j)
            for d in offsets:
                k = lookup.get(tuple(keys[j] + d))
                if k is not None and k not in seen:
                    seen.add(k); stack.append(k)
        groups.append(group)
    if not groups:
        return np.zeros(len(p), bool)
    best = max(groups, key=lambda g: int(count[g].sum()))
    return np.isin(inverse, best)


def enrich_instance(instance):
    
    item = dict(instance)
    p = np.asarray(item['points'], float)
    keep = connected_members(p)
    clean = p[keep]
    if len(clean) < 30:
        clean = p; keep = np.ones(len(p), bool)
    item.update(point_count=len(p), npoints=len(p), clean_points=clean,
                clean_colors=np.asarray(item['colors'])[keep],
                clean_point_count=len(clean), retained_fraction=float(len(clean)/len(p)))
    s = geometry(clean)
    item.update(clean_center=s['center'], clean_extent=s['extent'],
                clean_z_min=float(s['lo'][2]), clean_top=float(s['hi'][2]))
    return item


def sample_points(points, limit=450):
    p = np.asarray(points, float)
    p = p[np.isfinite(p).all(1)]
    
    _, indices = np.unique(np.floor(p/.0035).astype(int), axis=0, return_index=True)
    p = p[np.sort(indices)]
    if len(p) > limit:
        p = p[np.linspace(0, len(p)-1, limit, dtype=int)]
    return p


def register_shape(reference, current):
    




    a, b = sample_points(reference), sample_points(current)
    if min(len(a), len(b)) < 30:
        return None
    sa, sb = geometry(a), geometry(b)
    ca, cb = sa['center'], sb['center']; centered = a-ca
    tree = cKDTree(b); candidates = []
    for order in itertools.permutations(range(3)):
        for signs in itertools.product((-1., 1.), repeat=3):
            perm = np.eye(3)[:, order] * np.asarray(signs)
            rot = sa['axes'] @ perm @ sb['axes'].T
            if np.linalg.det(rot) < .99:
                continue
            d, _ = tree.query(centered @ rot + cb)
            candidates.append((float(np.quantile(d, .7)), rot, cb.copy()))
    fits = []
    for _, rot, center in sorted(candidates, key=lambda c:c[0])[:5]:
        for _ in range(7):
            moved = centered @ rot + center
            d, idx = tree.query(moved)
            select = d <= max(.003, float(np.quantile(d, .75)))
            src, dst = centered[select], b[idx[select]]
            if len(src) < 20:
                break
            x, y = src.mean(0), dst.mean(0)
            u, _, vt = np.linalg.svd((src-x).T @ (dst-y))
            fix = np.eye(3); fix[2,2] = np.linalg.det(u @ vt)
            rot = u @ fix @ vt; center = y-x@rot
        moved = centered @ rot + center
        d, _ = tree.query(moved)
        reverse, _ = cKDTree(moved).query(b)
        score = float(np.quantile(d, .7)+np.quantile(reverse, .7))
        fits.append((score, rot, center, d, reverse))
    if not fits:
        return None
    score, rot, center, d, reverse = min(fits, key=lambda f:f[0])
    
    ties = [f for f in fits if f[0] <= score+.0015]
    score, rot, center, d, reverse = max(ties, key=lambda f:float(f[1][2,2]))
    return dict(rotation=rot, center=center, reference_center=ca,
                residual_m=score/2, reference_coverage=float(np.mean(d<.012)),
                current_coverage=float(np.mean(reverse<.012)),
                reliable=bool(score < .025 and np.mean(reverse<.015) > .65))


def color_signature(colors):
    c = np.asarray(colors, float).reshape(-1,3)
    if not len(c):
        return np.zeros(24)
    hist = np.concatenate([np.histogram(c[:,i], bins=8, range=(0,256))[0] for i in range(3)]).astype(float)
    return hist / max(1.,hist.sum())


def color_distance(a, b):
    return float(np.linalg.norm(np.sqrt(a)-np.sqrt(b))/np.sqrt(2.))


def hull_margins(points_xy, support_xy):
    



    p = np.asarray(points_xy, float); q = np.asarray(support_xy, float)
    hull = ConvexHull(q)
    eq = hull.equations
    distances = -(p @ eq[:,:2].T + eq[:,2]) / np.linalg.norm(eq[:,:2],axis=1)
    each = distances.min(1)
    return dict(minimum_m=float(each.min()), q02_m=float(np.quantile(each,.02)),
                fraction_inside=float(np.mean(each>=0)),
                support_polygon=q[hull.vertices].tolist())


def reference_receiver(points, relation, context_points=None):
    p = np.asarray(points,float); s = geometry(p)
    xy = p[:,:2]; mean=xy.mean(0)
    _,axes=np.linalg.eigh(np.cov(xy.T)); uv=(xy-mean)@axes
    lo,hi=np.quantile(uv,[.01,.99],axis=0); mid=(lo+hi)/2
    normalized=np.abs((uv-mid)/np.maximum((hi-lo)/2,.005))
    central=np.max(normalized,axis=1)<.55
    center_points=p[central]
    if context_points is not None:
        raw=np.asarray(context_points,float)
        raw_uv=(raw[:,:2]-mean)@axes
        raw_norm=np.abs((raw_uv-mid)/np.maximum((hi-lo)/2,.005))
        inside=np.max(raw_norm,axis=1)<.55
        
        
        inside&=(raw[:,2]>=s['lo'][2]-.04)&(raw[:,2]<=s['hi'][2]+.005)
        if int(inside.sum())>=30:center_points=raw[inside]
    floor=None
    if len(center_points)>=30:
        
        z=center_points[:,2]
        floor=float(np.quantile(z,.15 if relation=='in' else .6))
    outer=p[np.max(normalized,axis=1)>.72]
    rim=float(np.quantile(outer[:,2],.9)) if len(outer)>=20 else float(s['hi'][2])
    return dict(points=p, center=s['center'], extent=s['extent'],
                visible_central_surface_z=floor, rim_z=rim,
                relation=relation, interior_margin_m=.012 if relation=='in' else .003,
                inferred_from='unoccluded initial RGB-D component, associated by native release intent',
                support_contact_proven=False)


def intent_reference(candidates, xyz, max_gap=.065):
    





    p=np.asarray(xyz,float);ranked=[]
    for item in candidates:
        s=geometry(item.get('clean_points',item['points']))
        gap=np.maximum(np.maximum(s['lo']-p,p-s['hi']),0.)
        distance=float(np.linalg.norm(gap))
        if distance<=max_gap and max(s['extent'][:2])<.32:
            ranked.append((distance,item))
    ranked.sort(key=lambda pair:pair[0])
    if not ranked:return None
    if len(ranked)>1 and ranked[1][0]-ranked[0][0]<.012:
        return None
    return ranked[0][1]


def measured_component(item):
    p=np.asarray(item.get('clean_points',item['points']));s=geometry(p)
    colors=np.asarray(item.get('clean_colors',item.get('colors',[])))
    return dict(points=p,colors=colors,cx=float(s['center'][0]),cy=float(s['center'][1]),
                dx=float(s['extent'][0]),dy=float(s['extent'][1]),top=float(s['hi'][2]),
                h=float(s['extent'][2]),blue=float(np.mean(colors[:,2]-colors[:,:2].mean(1))) if len(colors) else 0.)


class EvidenceVerifier:
    def __init__(self, g):
        self.g=g; self.reference_target=None; self.receiver=None; self.previous=None
        self.history=[]; self.last=None; self.instances={}; self.aliases={}; self.roles=None
        self.reference_binding=dict(status='LEGACY_REFERENCE_ONLY')
        self.motion_hold_offset=None
        clean=getattr(g,'_pose_clean_observation',None)
        if clean is None:
            return
        _,self.table,components,_=clean
        self.reference_context=None
        arrays=clean[3]
        if arrays is not None:
            _,valid,x,y,z=arrays
            self.reference_context=np.column_stack((x[valid],y[valid],z[valid]))
        anchor=getattr(getattr(g,'_target',None),'anchor',None)
        if anchor is not None:
            eligible=[c for c in components if 'points' in c and len(c['points'])>=30 and max(c['dx'],c['dy'])<.30]
            if eligible:
                xy=np.array([anchor['cx'],anchor['cy']])
                ref=min(eligible,key=lambda c:np.linalg.norm(np.array([c['cx'],c['cy']])-xy))
                if np.linalg.norm(np.array([ref['cx'],ref['cy']])-xy)<.06:
                    self.reference_target=dict(ref)
        placement=getattr(getattr(g,'_recovery',None),'placement',None)
        if placement is not None:
            goal=np.asarray(placement.goal_xyz,float)
            pool=[c for c in components if 'points' in c and len(c['points'])>=40
                  and .045<min(c['dx'],c['dy'])<.5 and c['h']<.42
                  and np.linalg.norm(np.array([c['cx'],c['cy']])-goal[:2])<.15
                  and (self.reference_target is None or
                       np.linalg.norm(np.array([c['cx'],c['cy']])-
                         np.array([self.reference_target['cx'],self.reference_target['cy']]))>.04)]
            if pool:
                picked=min(pool,key=lambda c:np.linalg.norm(np.array([c['cx'],c['cy']])-goal[:2])+
                           .3*abs(c['top']-goal[2]))
                self.receiver_component=dict(picked)

    def _motion_prior(self, scene, fallback):
        
        if self.previous is None:
            return np.asarray(fallback),dict(enabled=False,source='initial_reference')
        tool=np.asarray(scene.get('eef',self.previous['tool']),float)
        closed=bool(scene.get('gripper_command_closed'))
        prior_closed=bool(self.previous.get('closed_command',False))
        prior_hold=self.previous.get('holding_status')
        if closed and prior_closed and prior_hold in ('HOLD_VERIFIED_BY_MOTION',
                                                       'CANDIDATE_FOLLOWS_TOOL_IDENTITY_UNCERTAIN'):
            delta=tool-np.asarray(self.previous['tool'])
            return np.asarray(self.previous['center'])+delta,dict(
                enabled=True,source='tool_motion_prediction',previous_step=int(self.previous['step']),
                tool_delta=delta.tolist())
        return np.asarray(self.previous['center']),dict(enabled=False,source='last_observed_center',
                                                         previous_step=int(self.previous['step']))

    def bind_reference(self,semantic):
        history=getattr(self.g,'_native_command_history',[])
        closes=[h for h in history if h['op']=='grip' and h['width']<.025]
        if not closes:
            self.reference_binding=dict(status='NO_RECORDED_GRASP_INTENT');return
        source=intent_reference(semantic.get('target',[]),closes[0]['release_eef'])
        if source is None:
            self.reference_binding=dict(status='INITIAL_SEMANTIC_INTENT_AMBIGUOUS')
        else:
            self.reference_target=measured_component(source)
            self.reference_binding=dict(status='INITIAL_MASK_BOUND_TO_NATIVE_CLOSE',
                initial_id=source['id'],native_close_xyz=closes[0]['release_eef'],
                reference_step=semantic['native_step'],identity_proven=False)
        placement=getattr(getattr(self.g,'_recovery',None),'placement',None)
        if placement is not None and semantic.get('receiver'):
            goal=np.asarray(placement.goal_xyz)
            choices=[]
            for m in semantic['receiver']:
                s=geometry(m.get('clean_points',m['points']))
                d=float(np.linalg.norm(np.maximum(np.maximum(s['lo'][:2]-goal[:2],goal[:2]-s['hi'][:2]),0)))
                if d<.07:choices.append((d,m))
            if choices:
                choices.sort(key=lambda c:c[0])
                if len(choices)==1 or choices[1][0]-choices[0][0]>.012:
                    self.receiver_component=measured_component(choices[0][1])

    def geometric_proposals(self,obs,scene):
        




        if self.reference_target is None:return []
        reference=self.reference_target;ref=np.asarray(reference['points']);rs=geometry(ref)
        pred=scene.get('legacy_hints',{}).get('last_released_target_prediction')
        prior=np.asarray(pred['center']) if pred is not None else rs['center']
        prior,motion_prior=self._motion_prior(scene,prior)
        ranked=[];signature=color_signature(reference.get('colors',[]))
        f=obs['frame'];world_cam=np.linalg.inv(np.asarray(f.t_base_cam));intr=np.asarray(f.intrinsics)
        for c in obs['clusters']:
            p=np.asarray(c['points']);s=geometry(p)
            if max(s['extent'])>.24:continue
            if motion_prior['enabled'] and np.linalg.norm(s['center']-prior)>.14:continue
            fit=register_shape(ref,p)
            appearance=color_distance(signature,color_signature(c.get('colors',[])))
            if fit is None or fit['residual_m']>.018 or appearance>.55:continue
            uvw=(np.c_[p,np.ones(len(p))]@world_cam.T)[:,:3]@intr.T
            uv=uvw[:,:2]/np.maximum(uvw[:,2:],1e-9)
            lo,hi=np.quantile(uv,[.02,.98],axis=0)
            item=enrich_instance(dict(id='G'+str(c['id']),points=p,colors=np.asarray(c['colors']),
                center=s['center'],extent=s['extent'],z_min=float(s['lo'][2]),top=float(s['hi'][2]),
                score=0.,box=[float(lo[0]),float(lo[1]),float(hi[0]),float(hi[1])],camera='cam_high',
                native_step=int(scene['native_step']),proposal_source='GEOMETRIC_SIGNATURE_FRAGMENT_UNCONFIRMED'))
            ranked.append((fit['residual_m']+.035*appearance,item))
        return [m for _,m in sorted(ranked,key=lambda q:q[0])[:4]]

    def _identity(self, semantic, scene):
        self.instances={m['id']:m for m in semantic.get('target',[])}
        self.instances.update({m['id']:m for m in semantic.get('receiver',[])})
        reference=self.reference_target
        if reference is None:
            return dict(status='UNKNOWN',reason='no measured initial target signature',candidates=[]), None
        ref=np.asarray(reference['points']); rs=geometry(ref)
        colors=color_signature(reference.get('colors',[]))
        pred=scene.get('legacy_hints',{}).get('last_released_target_prediction')
        prior=np.asarray(pred['center']) if pred is not None else rs['center']
        prior,motion_prior=self._motion_prior(scene,prior)
        candidates=[]
        for m in semantic.get('target',[]):
            p=m.get('clean_points',m['points']); s=geometry(p)
            fit=register_shape(ref,p)
            if fit is None:
                continue
            appearance=color_distance(colors,color_signature(m.get('clean_colors',m['colors'])))
            distance=float(np.linalg.norm(s['center']-prior))
            if self.previous is not None and not motion_prior['enabled']:
                distance=min(distance,float(np.linalg.norm(s['center']-self.previous['center']))+.015)
            
            
            
            prior_weight=.12 if motion_prior['enabled'] else .005
            score=fit['residual_m'] + .035*appearance + prior_weight*min(distance,.5)
            distractor=self._stationary_distractor(m,rs['center'])
            if distractor is not None:score+=.025
            candidates.append(dict(id=m['id'],camera=m['camera'],center=s['center'].tolist(),
                extent=s['extent'].tolist(),appearance_distance=appearance,prior_distance_m=distance,
                registration_residual_m=fit['residual_m'],registration_reliable=fit['reliable'],
                prior_weight=prior_weight,stationary_other_initial_entity=distractor,
                score=score,fit=fit,instance=m))
        if not candidates:
            return dict(status='SOURCE_UNOBSERVED',reason='no source mask with usable geometry',candidates=[]),None
        candidates.sort(key=lambda c:c['score'])
        best=candidates[0]
        
        rivals=[c for c in candidates[1:] if np.linalg.norm(np.asarray(c['center'])-best['center'])>.055]
        margin=rivals[0]['score']-best['score'] if rivals else None
        source_ok=best['registration_reliable'] and best['appearance_distance']<.65 and best['score']<.055
        status='LIKELY_TARGET' if source_ok and (margin is None or margin>.004) else 'AMBIGUOUS'
        if best['instance'].get('proposal_source'):
            status='AMBIGUOUS'
        compact=[{k:v for k,v in c.items() if k not in ('fit','instance')} for c in candidates]
        return dict(status=status,selected_id=best['id'],margin=margin,candidates=compact,
            source='initial measured signature, proper rigid registration and uncertain motion prior',
            identity_proven=False,motion_prior=motion_prior,
            initial_relation_rule='The referring relation identifies the object in the INITIAL scene. A different object currently satisfying that relation is not a replacement target. stationary_other_initial_entity is explicit counter-evidence to that substitution.'),best

    def _stationary_distractor(self,instance,target_initial_center):
        
        clean=getattr(self.g,'_pose_clean_observation',None)
        if clean is None:return None
        p=instance.get('clean_points',instance['points']);current=geometry(p)
        signature=color_signature(instance.get('clean_colors',instance['colors']))
        matches=[]
        for index,component in enumerate(clean[2]):
            points=component.get('points')
            if points is None or len(points)<40:continue
            old=geometry(points)
            if np.linalg.norm(old['center']-target_initial_center)<.07:continue
            displacement=float(np.linalg.norm(old['center']-current['center']))
            if displacement>.025:continue
            appearance=color_distance(signature,color_signature(component.get('colors',[])))
            if appearance>.25:continue
            fit=register_shape(points,p)
            if fit is None or not fit['reliable'] or fit['residual_m']>.010:continue
            matches.append(dict(initial_component=index,initial_center=old['center'].tolist(),
                displacement_m=displacement,appearance_distance=appearance,
                registration_residual_m=fit['residual_m'],identity_proven=False,
                interpretation='Matches a DIFFERENT initial entity still in place; do not substitute it for the moved original target.'))
        return min(matches,key=lambda m:m['displacement_m']) if matches else None

    def _occluded_hold(self,scene):
        




        previous=self.previous
        if previous is None or not bool(scene.get('gripper_command_closed')):
            return None
        if previous.get('holding_status') not in ('HOLD_VERIFIED_BY_MOTION','HOLD_INFERRED_OCCLUDED'):
            return None
        if self.motion_hold_offset is None:return None
        width=float(scene.get('gripper',{}).get('width_m',.08))
        if not .003<=width<.075 or previous.get('holding_status')=='EMPTY_GRASP':
            return None
        now=int(scene['native_step']);tool=np.asarray(scene['eef'],float)
        delta=tool-np.asarray(previous['tool'],float)
        if now<=int(previous['step']) or np.linalg.norm(delta)<.03:
            return None
        center=np.asarray(previous['center'],float)+delta
        extent=np.asarray(previous.get('extent',[0.,0.,0.]),float)
        offset=center-tool
        status='HOLD_INFERRED_OCCLUDED'
        return dict(identity=dict(status='OCCLUDED_TARGET_MOTION',selected_id=previous.get('id'),
                                  candidates=[],identity_proven=False,
                                  source='last visible target plus closed-tool displacement'),
                    target=dict(id=previous.get('id'),camera='motion_prediction',center=center.tolist(),
                                extent=extent.tolist(),observed=False,visibility_limited=True),
                    progress=dict(target_displacement_m=float(np.linalg.norm(delta)),
                                  tool_displacement_m=float(np.linalg.norm(delta)),
                                  follows_tool_residual_m=0.,elapsed_native_steps=now-int(previous['step']),
                                  source='occluded_motion_prediction'),
                    holding=dict(status=status,gripper=scene['gripper'],
                                 effort_is_force_measurement=False,
                                  predicted_object_to_tool_offset_world=offset.tolist(),
                                  offset_valid_for_transport=False,visibility_limited=True),
                    status='SOURCE_OCCLUDED_HOLD_INFERRED',completion_verified=False,
                    contradictions=[],visibility_limited=True,
                    limitation='Source mask unavailable after lift; keep independent placement verification.')

    def measure(self, semantic, scene):
        roles=semantic.get('roles') or {}; self.roles=roles
        identity,best=self._identity(semantic,scene)
        out=dict(version=1,native_step=scene['native_step'],identity=identity,
                 status='PLACEMENT_UNVERIFIED',completion_verified=False,contradictions=[],
                 limitations=['Partial RGB-D geometry and inferred initial support do not prove physical contact.',
                              'Independent evidence is not the official task success signal.'])
        missing_hold=('OPEN_COMMAND_NO_VERIFIED_HOLD' if not scene.get('gripper_command_closed') else
                      'EMPTY_GRASP' if scene['gripper'].get('width_m',.08)<.0018 else 'UNKNOWN')
        out['holding']=dict(status=missing_hold,gripper=dict(scene['gripper']),
            effort_is_force_measurement=False,measured_object_to_tool_offset_world=None,
            offset_valid_for_transport=False)
        out['reference_binding']=self.reference_binding
        if self.reference_target is not None:
            s=geometry(self.reference_target['points'])
            out['initial_target']=dict(center=s['center'].tolist(),extent=s['extent'].tolist(),
                    point_count=len(self.reference_target['points']),assumed_initial_base_z=float(self.table))
        if best is None:
            occluded=self._occluded_hold(scene)
            if occluded is not None:
                out.update(occluded)
                self.previous=dict(step=int(scene['native_step']),center=np.asarray(occluded['target']['center']),
                                   extent=np.asarray(occluded['target']['extent']),tool=np.asarray(scene['eef']),
                                   id=occluded['target']['id'],closed_command=True,
                                   holding_status=occluded['holding']['status'],identity_status='OCCLUDED_TARGET_MOTION')
                self.history.append(dict(step=int(scene['native_step']),target_id=occluded['target']['id'],
                                          center=occluded['target']['center'],status=out['status']))
                self.last=out
                return out
            out['status']='SOURCE_UNOBSERVED'; self.last=out; return out
        target=best['instance']; fit=best['fit']; points=np.asarray(target.get('clean_points',target['points']))
        s=geometry(points); out['target']=dict(id=best['id'],camera=best['camera'],center=s['center'].tolist(),
            extent=s['extent'].tolist(),visible_z_min=float(s['lo'][2]),visible_z_max=float(s['hi'][2]),
            measured_long_axis_world=s['axes'][:,0].tolist(),
            measured_long_axis_angle_from_vertical_deg=float(np.degrees(np.arccos(np.clip(abs(s['axes'][2,0]),0,1)))))
        hold='UNKNOWN'; previous=self.previous; now=int(scene['native_step'])
        grip=scene['gripper']; tool=np.asarray(scene['eef'])
        closed=bool(scene.get('gripper_command_closed'))
        if not closed:
            hold='OPEN_COMMAND_NO_VERIFIED_HOLD';self.motion_hold_offset=None
        if closed and grip.get('width_m',.08)<.0018:
            hold='EMPTY_GRASP'
        if previous is not None and now>previous['step']:
            delta=s['center']-previous['center']; dt=tool-previous['tool']
            out['progress']=dict(target_displacement_m=float(np.linalg.norm(delta)),tool_displacement_m=float(np.linalg.norm(dt)),
                follows_tool_residual_m=float(np.linalg.norm(delta-dt)),elapsed_native_steps=now-previous['step'])
            near_tool=np.linalg.norm(s['center']-tool)<.30
            
            
            if closed and .0018<grip.get('width_m',0)<.075 and near_tool:
                ref_extent=out.get('initial_target',{}).get('extent',s['extent'])
                conservative_radius=.5*float(np.linalg.norm(np.maximum(s['extent'],ref_extent)))
                clear_of_initial_support=s['center'][2]-conservative_radius>float(self.table)+.015
                rigid_transport=(np.linalg.norm(dt)>.012 and np.linalg.norm(delta)>.010 and
                    np.linalg.norm(delta-dt)<.010 and clear_of_initial_support and
                    previous.get('identity_status')=='LIKELY_TARGET')
                if ((delta[2]>.015 and dt[2]>.015 and np.linalg.norm(delta-dt)<.018) or rigid_transport):
                    hold=('HOLD_VERIFIED_BY_MOTION' if identity['status']=='LIKELY_TARGET'
                          else 'CANDIDATE_FOLLOWS_TOOL_IDENTITY_UNCERTAIN')
                    if identity['status']=='LIKELY_TARGET':self.motion_hold_offset=s['center']-tool
                elif np.linalg.norm(dt)>.025 and np.linalg.norm(delta)<.008:
                    hold='CONTACT_WITHOUT_OBJECT_MOTION'
                    self.motion_hold_offset=None
                elif (self.motion_hold_offset is not None and identity['status']=='LIKELY_TARGET' and
                      np.linalg.norm(dt)>.012 and np.linalg.norm(delta-dt)>.025 and
                      np.linalg.norm((s['center']-tool)-self.motion_hold_offset)>.04):
                    hold='CONTACT_WITHOUT_OBJECT_MOTION'
                    self.motion_hold_offset=None
        if (closed and hold=='UNKNOWN' and self.motion_hold_offset is not None and
                np.linalg.norm((s['center']-tool)-self.motion_hold_offset)<.018):
            hold='HOLD_VERIFIED_BY_MOTION'
        out['holding']=dict(status=hold,gripper=grip,effort_is_force_measurement=False,
            measured_object_to_tool_offset_world=(s['center']-tool).tolist(),
            offset_valid_for_transport=hold=='HOLD_VERIFIED_BY_MOTION')
        if hold in ('EMPTY_GRASP','CONTACT_WITHOUT_OBJECT_MOTION'):
            out['contradictions'].append(hold)
        component=getattr(self,'receiver_component',None)
        if component is not None and roles.get('relation') in ('on','in'):
            region=reference_receiver(component['points'],roles.get('relation','on'),self.reference_context)
            q=region['points']; receiver_center=region['center']
            receiver_candidates=semantic.get('receiver',[])
            if region['visible_central_surface_z'] is None and region['relation']=='in':
                source_tree=cKDTree(points)
                floors=[]
                for current in receiver_candidates:
                    rp=np.asarray(current['points'])
                    if np.linalg.norm(np.asarray(current.get('clean_center',current['center']))[:2]-receiver_center[:2])>.09:continue
                    distances,_=source_tree.query(rp)
                    rp=rp[distances>.007]
                    measured=reference_receiver(q,'in',rp)
                    f=measured['visible_central_surface_z']
                    if f is not None and f<region['rim_z']-.025:floors.append(f)
                if floors:
                    region['visible_central_surface_z']=float(np.median(floors))
                    region['floor_observation_source']='current receiver masks, source points removed, depth from same frames'
            if receiver_candidates:
                candidate=min(receiver_candidates,key=lambda m:np.linalg.norm(np.asarray(m.get('clean_center',m['center']))[:2]-receiver_center[:2]))
                
                shift=np.asarray(candidate.get('clean_center',candidate['center']))[:2]-receiver_center[:2]
                initial_extent=geometry(component['points'])['extent']
                current_extent=np.asarray(candidate.get('clean_extent',candidate['extent']))
                compatible=np.all(np.abs(current_extent-initial_extent)<np.maximum(.015,.25*initial_extent))
                if np.linalg.norm(shift)<.04 and compatible:
                    q=q+np.r_[shift,0.]; receiver_center=receiver_center+np.r_[shift,0.]
            ref=np.asarray(self.reference_target['points'])
            predicted=(ref-fit['reference_center'])@fit['rotation']+fit['center']
            
            ref_s=geometry(ref); floor_ref=ref[np.argsort(ref[:,2])[:max(30,len(ref)//8)]].copy()
            floor_ref[:,2]=float(self.table)
            base=(floor_ref-fit['reference_center'])@fit['rotation']+fit['center']
            extent=np.vstack([predicted,base]); lo,hi=np.quantile(extent,[.01,.99],axis=0)
            try:
                footprint=hull_margins(predicted[:,:2],q[:,:2])
                margin=region['interior_margin_m']
                out['placement']=dict(relation=region['relation'],receiver_center=receiver_center.tolist(),
                    receiver_extent=region['extent'].tolist(),visible_central_surface_z=region['visible_central_surface_z'],
                    floor_observation_source=region.get('floor_observation_source','historical unoccluded depth'),
                    rim_z=region['rim_z'],required_boundary_margin_m=margin,footprint=footprint,
                    target_envelope_lo=lo.tolist(),target_envelope_hi=hi.tolist(),
                    base_is_inferred_from_initial_support=True,support_contact_proven=False,
                    registration_reliable=bool(fit['reliable']),
                    suggested_centering_delta_xy=(receiver_center[:2]-s['center'][:2]).tolist())
                if footprint['q02_m']<margin-.002:
                    out['contradictions'].append('FULL_FOOTPRINT_OUTSIDE_SUPPORT_OR_OPENING')
                floor=region['visible_central_surface_z']
                if floor is not None:
                    gap=float(lo[2]-floor);out['placement']['inferred_base_gap_m']=gap
                    if gap>.025 and fit['reliable']:
                        out['contradictions'].append('INFERRED_RIM_SUPPORT_OR_SUSPENSION')
                released=bool(not closed and float(grip.get('width_m',0))>=.025)
                tool_clearance=float(np.linalg.norm(np.maximum(np.maximum(lo-tool,tool-hi),0.)))
                detached=bool(released and tool_clearance>=.025)
                support_consistent=bool(floor is not None and abs(lo[2]-floor)<.018)
                stable=bool(released and previous is not None and previous.get('released',False)
                            and previous.get('identity_status')=='LIKELY_TARGET' and now-previous['step']>=4 and
                            np.linalg.norm(s['center']-previous['center'])<.004)
                out['placement'].update(stable_across_distinct_steps=stable,
                    footprint_within_boundary=bool(footprint['q02_m']>=margin),
                    support_geometry_consistent=support_consistent,
                    released=released,detached_from_tool=detached,tool_clearance_m=tool_clearance,
                    required_tool_clearance_m=.025,required_stable_step_gap=4)
                if (identity['status']=='LIKELY_TARGET' and not out['contradictions'] and fit['reliable']
                        and stable and detached and support_consistent and footprint['q02_m']>=margin):
                    out['status']='GEOMETRY_CONSISTENT';out['completion_verified']=True
            except Exception as exc:
                out['placement_error']=type(exc).__name__+': '+str(exc)
        if out['contradictions']:
            out['status']='EVIDENCE_CONTRADICTS_COMPLETION'
        self.previous=dict(step=now,center=s['center'].copy(),extent=s['extent'].copy(),tool=tool.copy(),id=best['id'],
                           closed_command=closed,released=bool(not closed and float(grip.get('width_m',0))>=.025),
                           holding_status=hold,identity_status=identity['status'])
        self.history.append(dict(step=now,target_id=best['id'],center=s['center'].tolist(),status=out['status']))
        self.last=out
        return out

    def grasp_candidate(self, target_id):
        
        if self.last is None or self.reference_target is None:
            raise ValueError('verify() first; measured initial target required')
        item=self.instances.get(str(target_id))
        if item is None:
            raise ValueError('unknown current target id')
        ref=np.asarray(self.reference_target['points']); rs=geometry(ref)
        fit=register_shape(ref,item.get('clean_points',item['points']))
        if fit is None or not fit['reliable']:
            raise ValueError('current pose registration uncertain; use measured native helpers instead')
        history=getattr(self.g,'_native_command_history',[])
        closes=[x for x in history if x['op']=='grip' and x['width']<.025]
        closes=[x for x in closes if np.linalg.norm(np.asarray(x['release_eef'])[:2]-rs['center'][:2])<.12]
        if not closes:
            raise ValueError('native close intent does not match initial target; do not replay it')
        close=closes[0]; old=np.asarray(close['release_eef'])
        xyz=(old-fit['reference_center'])@fit['rotation']+fit['center']
        rotation=fit['rotation'].T@np.asarray(close['rotation'])
        return dict(target_id=str(target_id),xyz=xyz.tolist(),rotation=rotation.tolist(),
            reference_close_rotation=np.asarray(close['rotation']).tolist(),
            reference_close_xyz=old.tolist(),registration_residual_m=fit['residual_m'],
            source='transformed native close using measured source shape; candidate, not guaranteed grasp')
