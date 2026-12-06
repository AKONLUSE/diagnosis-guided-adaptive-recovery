
import contextlib
import copy
import builtins
import base64
import importlib.util
import inspect
import io
import json
import math
import os
from pathlib import Path
import signal
import time
import traceback
from types import SimpleNamespace
import numpy as np
from . import sensor_frontend as sensor
from .agent_contract import MAX_ROUNDS,MAX_COMMANDS,DENIED_ATTRS,validate_reply,transport_roles
from .budget import RecoveryFailed,RecoveryBudgetExceeded
from .evidence_verifier import EvidenceVerifier,enrich_instance
from .episodic_memory import EpisodeMemory
from .target_matching import primitive_upper_steps
from .execution_supervisor import ActionPostconditionFailed,ProgressSupervisor,motion_postcondition,motion_profile
from .grasp_geometry import top_down_pinch
from .attachment_state import AttachmentState
from .skill_runtime import SkillRuntime
from .plan_state import reset_transient_namespace


MAX_SEGMENT_CALLS_PER_ROUND=8
MAX_ZERO_PROGRESS_ROUNDS=3


def emit(g,code,**values):
    g._log('[ENCORE_AGENT] '+json.dumps(dict(code=code,native_step=int(g.api.steps()),**values),allow_nan=False))


def fatal_execution_error(exc):
    
    
    return isinstance(exc,RecoveryFailed) and not isinstance(exc,RecoveryBudgetExceeded)


def public_hasattr(value,name):
    return isinstance(name,str) and not name.startswith('_') and name not in DENIED_ATTRS and hasattr(value,name)


def public_dir(value=None):
    if value is None:
        caller=inspect.currentframe().f_back
        names=set(caller.f_globals)|set(caller.f_locals)
        return sorted(name for name in names
                      if not name.startswith('_') and name not in DENIED_ATTRS)
    return sorted(name for name in dir(value) if not name.startswith('_') and name not in DENIED_ATTRS)


def public_globals():
    
    caller=inspect.currentframe().f_back
    return {name:value for name,value in caller.f_globals.items()
            if not name.startswith('_') and name not in DENIED_ATTRS}


class ObservationBoundary(Exception):
    
    pass


class SensorFrame:
    
    def __init__(self,source):self._source=source
    def __getattr__(self,name):return getattr(self._source,name)
    def deproject(self,u,v):
        u,v=np.broadcast_arrays(np.asarray(u),np.asarray(v))
        if u.ndim==0:return self._source.deproject(int(u),int(v))
        points=[self._source.deproject(int(x),int(y)) for x,y in zip(u.flat,v.flat)]
        return np.asarray([np.full(3,np.nan) if p is None else p for p in points]).reshape(u.shape+(3,))


def component_summary(c,index):
    p=np.asarray(c['points'],float);colors=np.asarray(c.get('colors',[]),float)
    lo,hi=np.quantile(p,.01,axis=0),np.quantile(p,.99,axis=0)
    eig,vec=np.linalg.eigh(np.cov(p[:,:2].T))
    return dict(id=index,center=((lo+hi)/2).tolist(),top=float(c['top']),support=float(c['top']-c['h']),
                support_is_assumed_table=True,visible_z_min=float(lo[2]),
                extent=(hi-lo).tolist(),point_count=len(p),rgb_mean=colors.mean(0).tolist() if len(colors) else None,
                xy_long_axis=vec[:,-1].tolist(),xy_eigenvalues=eig.tolist())


def observe(g,camera='cam_high'):
    frame=SensorFrame(g.api.capture(camera))
    table,raw=sensor.clusters_from_frame(frame,'pose',cell_xy=.006,cell_z=.0125)
    clusters=[]
    for c in raw:
        if 'points' not in c or c['h']>.5 or max(c['dx'],c['dy'])>.6 or len(c['points'])<30:continue
        item=dict(c);item.update(component_summary(c,len(clusters)));clusters.append(item)
    rgb,valid,x,y,z=sensor._deproject_all(frame)
    return dict(frame=frame,table=float(table),clusters=clusters,rgb=rgb,valid=valid,X=x,Y=y,Z=z)


def compact_reference(c):
    if c is None:return None
    return {k:float(c[k]) for k in ('cx','cy','dx','dy','top','h','blue') if k in c}


def numerical_import(name,globals=None,locals=None,fromlist=(),level=0):
    if level or not (name=='math' or name=='numpy' or name.startswith('numpy.')):
        raise ImportError('only numpy/math imports supported')
    return builtins.__import__(name,globals,locals,fromlist,level)


class AgentApi:
    
    def __init__(self,g):
        self._g=g;self._commands=[];self._physical=0;self._table=None
        self._segment_calls=0
        self._monitor_queries=0;self._automatic_semantics=False
        self._instance_serial=0;self._manual_instances={};self._information=set()
        self._motion_failure=None;self._motion_samples=[];self._last_motion=None
        for command in getattr(g,'_native_command_history',[]):
            if command.get('actual_eef') is not None:
                self._motion_samples.append(dict(step=command.get('end_step'),
                    xyz=command['actual_eef'],rotation=command.get('actual_rotation')))
        
        
        
        self._pregrasp_moves=0
        self._segmentation_stats=dict(attempted=0,successful_responses=0,found_responses=0,
                                      masks_returned=0,filtered_masks=0,errors=0)
        self._round_segmentation_start=dict(self._segmentation_stats)
        self._semantic=None;self._verification=None;self._verifier=EvidenceVerifier(g)
        self._memory=EpisodeMemory()
        self._stage_boundaries=False;self._close_pose=None;self._needs_lift_observation=False
        self._verified_holding=False;self._placement_goal_xy=None;self._placement_radius=.09
        self._placement_surface_z=None;self._object_tool_offset=np.zeros(3)
        self._attachment=AttachmentState();self._skills=SkillRuntime(self)
        self.cameras=list(g.api.cameras)
    def begin_round(self):
        
        self._segment_calls=0
        self._monitor_queries=0
        self._round_segmentation_start=dict(self._segmentation_stats)
    def segmentation_stats(self):
        start=self._round_segmentation_start
        delta={k:int(self._segmentation_stats.get(k,0)-start.get(k,0))
               for k in self._segmentation_stats}
        delta['calls_this_round']=int(self._segment_calls)
        delta['automatic_queries_this_round']=int(self._monitor_queries)
        delta['total_calls']=int(self._segmentation_stats['attempted'])
        return delta
    def capture(self,camera='cam_high'):return SensorFrame(self._g.api.capture(camera))
    def observe(self,camera='cam_high'):return observe(self._g,camera)
    def eef(self):return self._g.api.eef()
    def tool_rotation(self):return self._g.api.tool_rotation()
    def gripper(self):return self._g.api.gripper()
    def proprio(self):return self._g.api.proprio()
    def steps(self):return self._g.api.steps()
    def instruction(self):return getattr(self._g,'_instruction','')
    def log(self,*parts,sep=' ',end='\n'):print(sep.join(map(str,parts))[:3000],end=end)
    def _segment_request(self,op,**kwargs):
        self._segmentation_stats['attempted']+=1
        try:
            reply,arrays=self._g.api._call(op,**kwargs)
        except Exception:
            self._segmentation_stats['errors']+=1
            raise
        self._segmentation_stats['successful_responses']+=1
        instances=reply.get('segmentation',{}).get('instances',[])
        self._segmentation_stats['found_responses']+=int(bool(instances))
        self._segmentation_stats['masks_returned']+=len(instances)
        return reply,arrays
    def segment(self,query,camera='cam_high',role=None):
        automatic=self._automatic_semantics
        if (self._monitor_queries>=48 if automatic else self._segment_calls>=MAX_SEGMENT_CALLS_PER_ROUND):
            raise ValueError('per-round segmentation budget exhausted; use current semantic evidence or act')
        if automatic:self._monitor_queries+=1
        else:self._segment_calls+=1
        reply,arrays=self._segment_request('agent_segment',query=str(query),camera=str(camera))
        found=self._decode_instances(reply,arrays,camera,int(self.steps()))
        self._information.add(('segment',int(self.steps()),str(camera),str(query)))
        return self._register_instances(found,role)
    def segment_point(self,u,v,camera='cam_high',role=None):
        if self._segment_calls>=MAX_SEGMENT_CALLS_PER_ROUND:
            raise ValueError('per-round segmentation budget exhausted')
        self._segment_calls+=1
        point=[int(u),int(v)]
        reply,arrays=self._segment_request('agent_segment',query='',camera=str(camera),point_uv=point)
        found=self._decode_instances(reply,arrays,camera,int(self.steps()),point_uv=point)
        self._information.add(('point',int(self.steps()),str(camera),int(u)//16,int(v)//16))
        return self._register_instances(found,role)
    def _register_instances(self,found,role=None):
        if role not in (None,'target','receiver'):raise ValueError('role must be target, receiver or None')
        for item in found:
            key='S'+str(self._instance_serial);self._instance_serial+=1
            item['id']=key
            self._manual_instances[key]=copy.deepcopy(item)
            if role is not None:
                if self._semantic is None or self._semantic['native_step']!=int(self.steps()):
                    raise ValueError('refresh verify() before adding a role proposal')
                self._semantic[role].append(copy.deepcopy(item))
                self._verification=None
        return found
    def _lookup_instance(self,instance_id):
        key=str(instance_id)
        manual=self._manual_instances.get(key)
        if manual is not None and manual['native_step']!=int(self.steps()):
            raise ValueError('STALE_INSTANCE: capture and segment again after physical motion')
        if manual is None:self.verify()
        item=manual if manual is not None else self._verifier.instances.get(key)
        if item is None:raise ValueError('unknown current instance id; use api.schema()')
        self._information.add(('inspect',int(self.steps()),key))
        return item
    def schema(self):
        self._information.add(('schema',))
        return dict(clusters='list[dict]: clusters[0], iterate directly; no .items()',
                    tool_frame='eef() position is grip_site; tool_rotation() is robot hand body-to-world. In this exposed orientation frame, closing/opening direction is rotation[:,1] (local Y); approach is rotation[:,2] (local Z). Do not interchange hand and gripper-site axes.',
                    semantic="dict: semantic['target'] and semantic['receiver'] are lists",
                    grasp_candidates="dict: grasp_candidates['candidates'] is a list",
                    segmentation="segment()/segment_point() return list[dict]. Unique id works with inspect/points/grasp_candidate at this physical step. role='target' or 'receiver' adds evidence for verify(), not a forced identity.",
                    motion='api.move checks position AND orientation. Failure interrupts snippet. Ordinary close requires a subsequent arrived move; grasp_contact requires measured capture-volume occupancy, and contact_clearance requires no possible cargo in a non-transport interaction.',
                    profiles="api.move(...,profile='free'|'approach'|'lift'|'carry'|'placement'|'contact'). retreat has a 3 mm tolerance plus measured displacement. Carry is speed-limited and checks payload during and between segments.",
                    skills="api.skill(name,**args), api.set_plan([{'skill':name,'args':{}}]), api.run_next(), api.plan_status(). Skills: observe, verify_hold, regrasp, close_lift, carry, place, release_verify, contact_escape, retreat. One skill returns before the next subgoal.",
                    contact="api.grasp_capture(target_id=None) measures current fingertip-volume occupancy, not holding. close_lift(accept_contact=True,target_id=...) can close after contact-limited approach only when this check passes. contact_escape(grip_mode='narrow') can reduce the finger silhouette without possible cargo; verify_hold(distance=.02) remeasures possible cargo with a bounded probe.",
                    retreat='api.retreat(direction=None,distance=.03,release_contact=False): reverse measured recent approach or explicit observed direction, preserve current orientation, max 4 cm. No automatic release.',
                    done='Unavailable, including inside native helpers. Use steps and measured sensors for bounded loops.')
    def _decode_instances(self,reply,arrays,camera,native_step,point_uv=None):
        from PIL import Image
        rgb,depth,intr,tbc=arrays
        frame=SimpleNamespace(rgb=rgb,depth=depth,intrinsics=intr,t_base_cam=tbc)
        _,valid,x,y,z=sensor._deproject_all(frame)
        results=[]
        image_area=float(valid.size)
        for m in reply['segmentation'].get('instances',[]):
            mask=np.asarray(Image.open(io.BytesIO(base64.b64decode(m['mask_png_base64']))))>0
            if mask.shape!=valid.shape:raise ValueError('SAM3 mask and captured depth shape mismatch')
            if float(mask.sum())/image_area>.35:
                self._segmentation_stats['filtered_masks']+=1
                continue
            if point_uv is not None:
                u,v=point_uv;ys,xs=np.nonzero(mask)
                if not len(xs) or float(np.min((xs-u)**2+(ys-v)**2))>15.**2:
                    self._segmentation_stats['filtered_masks']+=1
                    continue
            keep=mask&valid;points=np.column_stack((x[keep],y[keep],z[keep]))
            if len(points)<30:
                self._segmentation_stats['filtered_masks']+=1
                continue
            lo,hi=np.quantile(points,[.01,.99],axis=0)
            
            
            bounds=m.get('box')
            if bounds is None:
                ys,xs=np.nonzero(keep)
                bounds=[int(xs.min()),int(ys.min()),int(xs.max())+1,int(ys.max())+1]
            results.append(enrich_instance(dict(score=m.get('score'),box=bounds,mask=mask,points=points,colors=rgb[keep],
                                center=(lo+hi)/2,extent=hi-lo,z_min=float(lo[2]),top=float(hi[2]),camera=camera,
                                native_step=int(native_step))))
        results.sort(key=lambda r:-float(r['score']))
        for i,r in enumerate(results):r['id']='S'+str(i)
        return results
    def prepare_reference(self):
        clean=getattr(self._g,'_pose_clean_observation',None)
        roles=transport_roles(self._g._instruction)
        if clean is None or roles is None or os.environ.get('GD_AGENT_SAM3')!='1':return
        f=clean[0];buf=io.BytesIO()
        np.savez_compressed(buf,rgb=np.asarray(f.rgb),depth=np.asarray(f.depth),
                            intrinsics=np.asarray(f.intrinsics),t_base_cam=np.asarray(f.t_base_cam))
        encoded=base64.b64encode(buf.getvalue()).decode()
        reference=dict(roles=roles,native_step=getattr(self._g,'_pose_clean_step',12),target=[],receiver=[],errors=[])
        for role in ('target','receiver'):
            try:
                reply,arrays=self._segment_request('agent_segment_reference',query=roles[role+'_query'],
                    frame_npz_b64=encoded,reference_step=reference['native_step'])
                found=self._decode_instances(reply,arrays,'cam_high',reference['native_step'])
                if role=='target' and not found and self._verifier.reference_target is not None:
                    
                    
                    p=np.asarray(self._verifier.reference_target['points'])
                    seed=p[np.argmin(np.linalg.norm(p-np.median(p,axis=0),axis=1))]
                    cam=np.linalg.inv(np.asarray(f.t_base_cam))@np.r_[seed,1.]
                    pixel=np.asarray(f.intrinsics)@cam[:3];uv=pixel[:2]/pixel[2]
                    point=uv.astype(int).tolist()
                    reply,arrays=self._segment_request('agent_segment_reference',query='',point_uv=point,
                        frame_npz_b64=encoded,reference_step=reference['native_step'])
                    found=self._decode_instances(reply,arrays,'cam_high',reference['native_step'],point_uv=point)
                for i,m in enumerate(found):m['id']='INITIAL_'+role.upper()+str(i)
                reference[role]=found
            except Exception as exc:reference['errors'].append(dict(role=role,error=str(exc)[:500]))
        self._reference_semantic=reference
        self._verifier.bind_reference(reference)
    def verify(self):
        
        if self._semantic is None or self._semantic['native_step']!=int(self.steps()):
            self._semantic=semantic_observation(self,self._g._instruction)
            self._verification=None
        if self._verification is None:
            obs=observe(self._g);scene=build_scene(self._g,obs,self)
            if not self._semantic.get('target'):
                self._semantic['target']=self._verifier.geometric_proposals(obs,scene)
                if self._semantic['target'] and os.environ.get('GD_AGENT_SAM3')=='1':
                    candidate=self._semantic['target'][0]
                    p=np.asarray(candidate['clean_points'])
                    seed=p[np.argmin(np.linalg.norm(p-np.median(p,axis=0),axis=1))]
                    f=obs['frame'];cam=np.linalg.inv(np.asarray(f.t_base_cam))@np.r_[seed,1.]
                    pixel=np.asarray(f.intrinsics)@cam[:3];uv=pixel[:2]/pixel[2]
                    try:
                        masks=self.segment_point(int(uv[0]),int(uv[1]),'cam_high')
                        for i,m in enumerate(masks):
                            if max(m['clean_extent'])>.25:continue
                            m['id']='P'+str(i);m['proposal_source']='SIGNATURE_SEEDED_POINT_MASK_UNCONFIRMED'
                            self._semantic['target'].append(m)
                    except Exception as exc:
                        self._semantic['errors'].append(dict(role='target_point_refinement',error=str(exc)[:500]))
            self._verification=self._verifier.measure(self._semantic,scene)
            self._verified_holding=(self._verification.get('holding',{}).get('status')=='HOLD_VERIFIED_BY_MOTION')
            attachment=self._attachment.update(self._verification,self.eef(),self.tool_rotation(),self._g.api.closed_command)
            self._verification['attachment']=attachment
            if self._verified_holding:
                self._object_tool_offset=np.asarray(self._verification['holding'].get(
                    'measured_object_to_tool_offset_world',[0.,0.,0.]),float)
            self._memory.observe(self._verification)
        return copy.deepcopy(self._verification)
    def skill(self,name,**args):return self._skills.execute(str(name),**args)
    def set_plan(self,steps,reason='model replacement'):return self._skills.replace(steps,str(reason))
    def run_next(self):return self._skills.run_next()
    def plan_status(self):return self._skills.plan.snapshot()
    def _carrying(self):return self._verified_holding or self._attachment.snapshot()['possible']
    def completion_status(self):
        





        evidence=self.verify()
        roles=(self._semantic or {}).get('roles') or transport_roles(self.instruction()) or {}
        relation=roles.get('relation')
        required=relation in ('in','on')
        if not required:
            return dict(version=1,status='NOT_APPLICABLE',verified=False,
                        verification_required=True,task_class='non_transport',
                        relation=relation,target_identity=evidence.get('identity',{}),
                        official_check_success='NOT_EXPOSED',
                        missing=['independent_task_completion_evidence'],
                        limitation='Transport placement evidence does not verify this task class.')
        placement=evidence.get('placement') or {}
        identity=evidence.get('identity') or {}
        full_footprint_inside=bool(placement.get('footprint_within_boundary',False))
        floor=placement.get('visible_central_surface_z')
        gap=placement.get('inferred_base_gap_m')
        support_contact=bool(placement.get('support_geometry_consistent',False))
        detached=bool(placement.get('detached_from_tool',False))
        released=bool(placement.get('released',False))
        stable=bool(placement.get('stable_across_distinct_steps',False))
        target_in_receiver=full_footprint_inside and support_contact
        missing=[]
        if identity.get('status')!='LIKELY_TARGET':missing.append('target_identity')
        if not full_footprint_inside:missing.append('fit_full_footprint')
        if floor is None:missing.append('measure_receiver_support_surface')
        elif not support_contact:
            missing.append('lower_until_support_contact' if gap is not None and gap>0
                           else 'reposition_to_support_surface')
        if not released:missing.append('release')
        if not detached:missing.append('retreat')
        if not stable:missing.append('verify_stability')
        if not placement.get('registration_reliable',False):missing.append('reobserve_target_geometry')
        fresh=evidence.get('native_step')==int(self.steps())
        if not fresh:missing.append('refresh_evidence')
        evidence_verified=bool(evidence.get('completion_verified',False))
        verified=bool(evidence_verified and not missing)
        if not verified and not missing:missing.append('independent_completion_evidence')
        return dict(version=1,status='COMPLETE' if verified else 'INCOMPLETE',
                    verified=verified,verification_required=True,
                    evidence_completion_verified=evidence_verified,
                    task_class='transport',relation=relation,
                    target_identity=dict(status=identity.get('status','UNKNOWN'),
                                         selected_id=evidence.get('target',{}).get('id')),
                    target_in_receiver=target_in_receiver,
                    full_footprint_inside=full_footprint_inside,
                    support_contact=support_contact,
                    support_evidence='INFERRED_RGBD_GEOMETRY',
                    support_contact_proven=bool(placement.get('support_contact_proven',False)),
                    released=released,
                    detached_from_tool=detached,
                    stable_across_distinct_steps=stable,
                    official_check_success='NOT_EXPOSED',missing=missing,
                    contradictions=list(evidence.get('contradictions',[])),
                    measured_evidence=dict(status=evidence.get('status'),
                                           inferred_base_gap_m=gap,
                                           required_boundary_margin_m=placement.get('required_boundary_margin_m'),
                                           tool_clearance_m=placement.get('tool_clearance_m'),
                                           required_tool_clearance_m=placement.get('required_tool_clearance_m'),
                                           required_stable_step_gap=placement.get('required_stable_step_gap')))
    def _placement_geometry(self):
        component=getattr(self._verifier,'receiver_component',None)
        if component is not None and 'points' in component:
            points=np.asarray(component['points'],float)
            lo,hi=np.quantile(points,[.02,.98],axis=0)
            center=np.median(points[:,:2],axis=0)
            radius=max(.07,.5*float(max(hi[0]-lo[0],hi[1]-lo[1]))+.035)
            return center,float(np.quantile(points[:,2],.1)),radius
        placement=getattr(getattr(self._g,'_recovery',None),'placement',None)
        if placement is not None:
            goal=np.asarray(placement.goal_xyz,float)
            return goal[:2],float(goal[2]),.08
        return None,None,.09
    def _completion_reserve(self,op,requested=None,pregrasp=False):
        roles=transport_roles(self.instruction())
        if self._released_at_receiver() and op in ('move','settle'):
            return 0
        if not self._carrying() and roles is None:
            return 0
        if not self._carrying():
            
            
            
            
            short_move=primitive_upper_steps('move',.25)
            release_and_retreat=20+short_move
            descent_release_retreat=short_move+release_and_retreat
            intermediate=short_move+descent_release_retreat
            if self._needs_lift_observation:
                if op=='move' and requested is not None and self._close_pose is not None:
                    p=np.asarray(requested,float)
                    if p[2]-float(self._close_pose[2])>.025:
                        return descent_release_retreat
                return intermediate
            if op=='grip' and requested is not None and float(requested)<.025:
                
                
                return intermediate
            
            
            
            extra_approach=short_move if pregrasp and self._pregrasp_moves==0 else 0
            return 20+intermediate+extra_approach
        short_move=primitive_upper_steps('move',.25)
        release_and_retreat=20+short_move
        descent_release_retreat=short_move+release_and_retreat
        intermediate=short_move+descent_release_retreat
        center,surface,radius=self._placement_geometry()
        if op=='move' and requested is not None and center is not None:
            p=np.asarray(requested,float)
            goal_tool_xy=np.asarray(center,float)-self._object_tool_offset[:2]
            if np.linalg.norm(p[:2]-goal_tool_xy)<=radius:
                return release_and_retreat if p[2] <= surface+.045 else descent_release_retreat
            return short_move+descent_release_retreat
        if op=='grip' and requested is not None and float(requested)>=.025:
            return short_move
        if op=='settle':
            return self._completion_reserve('move',self.eef())
        return descent_release_retreat
    def _released_at_receiver(self):
        placement=(self._verification or {}).get('placement',{})
        return bool(not self._g.api.closed_command and placement.get('released')
                    and placement.get('footprint_within_boundary')
                    and placement.get('support_geometry_consistent'))
    def _max_move_seconds(self,reserve):
        remaining=int(self._g.api.available_steps())
        usable=remaining-max(0,int(reserve))-12
        if usable<40:return 0.
        return math.floor(min(1.5,usable/120.)*100)/100.
    def budget_guidance(self):
        remaining=int(self._g.api.available_steps())
        common=dict(**self._g.api.budget_snapshot(),remaining_steps=remaining,
            move_seconds_range=[.15,1.5],
            move_upper_steps='max(40, ceil(120*seconds)) + 12',grip_upper_steps=20,
            settle_upper_steps='max(1, ceil(60*seconds))',holding_verified=self._verified_holding,
            attachment=self._attachment.snapshot(self.eef()))
        if self._released_at_receiver():
            common.update(completion_reserve=dict(retreat_or_verify=0),
                max_move_seconds=dict(retreat_or_verify=self._max_move_seconds(0)),
                pending_stage='RELEASED_REQUIRES_RETREAT_AND_STABILITY',
                instruction='The released target fits the receiver support geometry. Retreat if needed and verify across distinct physical steps; a new grasp reserve is not charged for retreat or stability checks.')
        elif self._carrying() and transport_roles(self.instruction()) is not None:
            short_move=primitive_upper_steps('move',.25)
            release_reserve=20+short_move
            finish_reserve=short_move+release_reserve
            intermediate_reserve=short_move+finish_reserve
            common.update(completion_reserve=dict(near_receiver=finish_reserve,
                at_release_height=release_reserve,intermediate=intermediate_reserve),
                max_move_seconds=dict(near_receiver=self._max_move_seconds(finish_reserve),
                    intermediate=self._max_move_seconds(intermediate_reserve)),
                instruction='Every primitive is preflighted against its upper step cost plus the remaining transport/place/release/retreat reserve. If no legal duration remains, do not start an incomplete phase.')
        elif self._needs_lift_observation and transport_roles(self.instruction()) is not None:
            short_move=primitive_upper_steps('move',.25)
            release_reserve=20+short_move
            finish_reserve=short_move+release_reserve
            intermediate_reserve=short_move+finish_reserve
            common.update(completion_reserve=dict(after_lift=finish_reserve,
                before_lift=intermediate_reserve),
                max_move_seconds=dict(after_lift=self._max_move_seconds(finish_reserve),
                    before_lift=self._max_move_seconds(intermediate_reserve)),
                pending_stage='CLOSE_REQUIRES_LIFT_REOBSERVATION',
                instruction='A close command is not yet a verified hold. The next lift or wait is preflighted with carry/place/release/retreat reserve; perform a short lift and reobserve before transport.')
        elif transport_roles(self.instruction()) is not None:
            short_move=primitive_upper_steps('move',.25)
            release_reserve=20+short_move
            finish_reserve=short_move+release_reserve
            intermediate_reserve=short_move+finish_reserve
            pregrasp_reserve=20+intermediate_reserve
            approach_reserve=pregrasp_reserve+(short_move if self._pregrasp_moves==0 else 0)
            common.update(completion_reserve=dict(before_close=pregrasp_reserve,
                first_approach=pregrasp_reserve+short_move,
                later_approach=pregrasp_reserve,
                after_close=intermediate_reserve),
                max_move_seconds=dict(before_close=self._max_move_seconds(approach_reserve),
                    after_close=self._max_move_seconds(intermediate_reserve)),
                pregrasp_moves=int(self._pregrasp_moves),
                pending_stage='SEARCH_OR_REGRASP',
                instruction='No verified hold exists. The first approach preserves one extra short measured re-alignment move; later approaches use the normal reserve. Use the supplied measured grasp candidate, then close and verify immediately after lift.')
        else:
            common.update(max_move_seconds=self._max_move_seconds(0),
                instruction='Budget preflight rejection advances zero physical steps; shorten the primitive and replan.')
        return common
    def recall(self):
        evidence=self.verify()
        roles=self._semantic.get('roles') or {}
        return self._memory.summary(evidence,roles.get('relation'))
    def remember(self,key,note):
        self._memory.remember(key,note)
        return dict(recorded=True,kind='model_hypothesis')
    def inspect(self,instance_id):
        item=self._lookup_instance(instance_id)
        return dict(id=item['id'],camera=item['camera'],point_count=item['point_count'],
            clean_point_count=item['clean_point_count'],center=item['clean_center'].tolist(),
            extent=item['clean_extent'].tolist(),z_min=item['clean_z_min'],top=item['clean_top'],
            retained_fraction=item['retained_fraction'],native_step=item['native_step'])
    def points(self,instance_id):
        item=self._lookup_instance(instance_id)
        return item['clean_points'].copy()
    def grasp_candidate(self,instance_id):
        self.verify()
        item=self._lookup_instance(instance_id)
        self._verifier.instances[str(instance_id)]=item
        return self._verifier.grasp_candidate(instance_id)
    def grasp_candidate_summary(self):
        
        self.verify()
        identity=(self._verification or {}).get('identity') or {}
        selected=identity.get('selected_id')
        rows=[]
        for item in (self._semantic or {}).get('target',[]):
            target_id=str(item.get('id'))
            measured=None
            try:
                measured=self.grasp_candidate(target_id)
            except Exception as exc:
                rows.append(dict(target_id=target_id,preferred=False,status='UNAVAILABLE',reason=str(exc)[:300]))
                closes=[c for c in getattr(self._g,'_native_command_history',[])
                        if c.get('op')=='grip' and c.get('width',.08)<.025 and c.get('rotation') is not None]
                rotation=closes[0]['rotation'] if closes else np.asarray(self.tool_rotation()).tolist()
                independent=top_down_pinch(item.get('clean_points',item['points']),self._table,rotation)
                if independent is not None:
                    independent.update(target_id=target_id,preferred=target_id==selected,
                                       status='MEASURED_CROSS_SECTION_WITHOUT_POSE_REGISTRATION')
                    rows.append(independent)
                continue
            downward=top_down_pinch(item.get('clean_points',item['points']),self._table,
                                   measured['reference_close_rotation']) if self._table is not None else None
            edge=None if downward is not None else self._edge_grasp_candidate(item,measured)
            if downward is not None:
                downward.update(target_id=target_id,preferred=target_id==selected,
                                status='MEASURED_TOP_DOWN_PINCH_CANDIDATE')
                rows.append(downward)
            if edge is not None:
                edge.update(target_id=target_id,preferred=target_id==selected,
                            status='MEASURED_EDGE_GRASP_CANDIDATE')
                rows.append(edge)
            measured.update(target_id=target_id,preferred=(target_id==selected and edge is None and downward is None),
                            status='MEASURED_NATIVE_CLOSE_CANDIDATE')
            rows.append(measured)
        return dict(selected_target_id=selected,candidates=rows,
                    instruction='xyz is the measured TCP close pose; rotation is the measured proper TCP rotation. '
                                'Use the preferred candidate when available, then stage approach, close, lift and verify. '
                                'Edge candidates are derived from the current shallow-object outer profile and preserve '
                                'the historical contact direction.')
    def _edge_grasp_candidate(self,item,measured):
        
        points=np.asarray(item.get('clean_points',item.get('points',[])),float)
        if points.ndim!=2 or points.shape[1]!=3 or len(points)<40 or self._table is None:
            return None
        extent=np.asarray(item.get('clean_extent',item.get('extent',[0.,0.,0.])),float)
        if extent.shape!=(3,) or not np.isfinite(extent).all():return None
        
        
        if not (0.055<=min(extent[:2])<=.25 and max(extent[:2])<=.25 and extent[2]<=.08):
            return None
        center=np.asarray(item.get('clean_center',item.get('center')),float)
        direction=np.asarray(measured['xyz'][:2],float)-center[:2]
        norm=float(np.linalg.norm(direction))
        if not np.isfinite(norm) or norm<.018:
            direction=np.array([0.,1.]);norm=1.
        direction=direction/norm
        top=float(item.get('clean_top',item.get('top')))
        
        
        pinch_z=max(float(self._table)+.035,top-.006)
        tip_z=pinch_z-.012
        band=np.abs(points[:,2]-tip_z)<=.010
        if int(band.sum())<20:
            band=np.abs(points[:,2]-tip_z)<=.016
        radial=(points[band,:2]-center[:2])@direction if int(band.sum()) else np.empty(0)
        radial=radial[np.isfinite(radial)&(radial>.010)]
        if len(radial)<12:return None
        outer=float(np.quantile(radial,.90))
        if not .025<outer<.14:return None
        tcp_xy=center[:2]+direction*(outer-.003)
        rotation=measured.get('reference_close_rotation')
        if rotation is None:rotation=np.asarray(self._g.api.tool_rotation(),float).tolist()
        return dict(xyz=[float(tcp_xy[0]),float(tcp_xy[1]),float(pinch_z)],
                    rotation=rotation,radial_extent_m=outer,
                    source='current measured outer profile at TCP fingertip height',
                    base_candidate_xyz=measured['xyz'])
    def _before(self,op,**requested):
        if self._physical>=MAX_COMMANDS:raise ValueError('snippet physical command limit reached; inspect feedback next round')
        self._physical+=1
        item=dict(op=op,requested=requested,start_step=int(self.steps()),eef_before=np.asarray(self.eef()).tolist())
        self._commands.append(item);return item
    def _after(self,item,**values):
        item.update(end_step=int(self.steps()),eef_after=np.asarray(self.eef()).tolist(),gripper=self.gripper(),**values)
        self._memory.executed(dict(commands=[item]))
        print('ACTION_FEEDBACK '+json.dumps(item,allow_nan=False))
    def move(self,xyz,rotation=None,seconds=.6,arm=None,profile=None):
        p=np.asarray(xyz,float)
        if p.shape!=(3,) or not np.isfinite(p).all():raise ValueError('finite xyz[3] required')
        if self._table is None:raise ValueError('measured table unavailable')
        if (np.abs(p[:2])>.55).any() or not self._table+.004<=p[2]<=self._table+.68:
            raise ValueError('move outside measured workspace/support bounds')
        seconds=float(seconds)
        if not .15<=seconds<=1.5:raise ValueError('seconds must be in [.15,1.5]')
        rot=None if rotation is None else np.asarray(rotation,float)
        if rot is not None and (rot.shape!=(3,3) or not np.isfinite(rot).all() or
                np.linalg.norm(rot.T@rot-np.eye(3))>.01 or abs(np.linalg.det(rot)-1)>.01):
            raise ValueError('proper orthonormal rotation[3,3] required')
        pregrasp=(not self._carrying() and not self._g.api.closed_command
                  and not self._needs_lift_observation)
        start_pose=np.asarray(self.eef(),float)
        distance=float(np.linalg.norm(p-start_pose))
        profile=profile or ('carry' if self._carrying() else 'lift' if self._needs_lift_observation else 'free')
        contract=motion_profile(profile,distance)
        carrying=self._attachment.snapshot()['possible']
        if carrying and not self._attachment.snapshot()['carry_allowed'] and distance>.025:
            raise ActionPostconditionFailed(dict(code='PAYLOAD_UNCERTAIN',reached=False,
                instruction='Attachment evidence expired. Preserve grip and obtain a closer observation before more transport.'))
        item=self._before('move',xyz=p.tolist(),rotation=rot.tolist() if rot is not None else None,seconds=seconds,profile=profile)
        self._g.api._check('move',seconds,reserve=self._completion_reserve('move',p,pregrasp=pregrasp))
        if self._stage_boundaries:
            count=max(1,int(np.ceil(distance/.04))) if carrying else 1
            chunk_seconds=max(.5 if carrying else .15,seconds/count)
            upper=count*primitive_upper_steps('move',chunk_seconds)+self._completion_reserve('move',p,pregrasp=pregrasp)
            if upper>self._g.api.available_steps():
                raise RecoveryBudgetExceeded('monitored segments plus completion reserve exceed available physical steps')
            parts=[]
            for i in range(1,count+1):
                waypoint=start_pose+(p-start_pose)*float(i)/count
                control=dict(contract['control'],payload_guard=carrying)
                if carrying:control['max_translation_step_m']=min(.012,control['max_translation_step_m'])
                part=self._g.api.move_checked(waypoint,rotation=rot,seconds=chunk_seconds,arm=arm,control=control)
                parts.append(part)
                if part['status'] in ('PAYLOAD_LOST','PAYLOAD_SLIP'):
                    self._attachment.lost(part['status']);self._verified_holding=False;break
                measured=motion_postcondition(waypoint,np.asarray(self.eef()),start_pose,rot,
                    np.asarray(self.tool_rotation()),part['status'],contract)
                if not measured['reached']:break
                if carrying:
                    self.verify()
                    if self._attachment.status in ('LOST','UNKNOWN','UNCERTAIN'):
                        part['status']='PAYLOAD_LOST' if self._attachment.status=='LOST' else 'PAYLOAD_UNCERTAIN'
                        break
            controller=dict(parts[-1],segments=parts,native_steps=sum(c.get('native_steps',0) for c in parts),
                            samples=[s for c in parts for s in c.get('samples',[])])
        else:
            controller=dict(residual=float(self._g.api.move(p,rotation=rot,seconds=seconds,arm=arm)),status='LEGACY_ADAPTER')
        residual=float(controller['residual'])
        if pregrasp:self._pregrasp_moves+=1
        post=motion_postcondition(p,np.asarray(self.eef()),np.asarray(item['eef_before']),rot,
                                   np.asarray(self.tool_rotation()),controller.get('status'),contract)
        self._last_motion=dict(requested=p.tolist(),before=item['eef_before'],after=np.asarray(self.eef()).tolist(),postcondition=post)
        self._motion_samples.extend(controller.get('samples',[]));self._motion_samples=self._motion_samples[-100:]
        self._after(item,residual=residual,postcondition=post,controller=controller)
        if not post['reached']:
            self._motion_failure=post
            raise ActionPostconditionFailed(post)
        self._motion_failure=None
        if self._stage_boundaries and self._g.api.closed_command:
            achieved=np.asarray(self.eef())
            if (self._needs_lift_observation and self._close_pose is not None and
                    achieved[2]-self._close_pose[2]>.025):
                self._needs_lift_observation=False
                if self._skills.active is None:raise ObservationBoundary('LIFT_COMPLETE_REOBSERVE_BEFORE_CARRY')
            if self._skills.active is None and np.linalg.norm(achieved[:2]-np.asarray(item['eef_before'])[:2])>.08:
                raise ObservationBoundary('TRANSPORT_COMPLETE_REOBSERVE_BEFORE_RELEASE')
        return residual
    def grasp_capture(self,target_id=None):
        
        evidence=self.verify()
        target_id=target_id or evidence.get('identity',{}).get('selected_id')
        item=self._lookup_instance(target_id)
        points=np.asarray(item.get('clean_points',item['points']),float)
        tool=np.asarray(self.eef(),float);r=np.asarray(self.tool_rotation(),float)
        local=(points-tool)@r;width=float(self.gripper().get('width_m',0.))
        
        inside=(np.abs(local[:,0])<=.011)&(np.abs(local[:,1])<=width/2-.002)&(local[:,2]>=-.014)&(local[:,2]<=.007)
        corners=np.array([[x,y,z] for x in (-.008,.008) for y in (-width/2,width/2)
                          for z in (-.0116,.0044)])@r.T+tool
        supported=float(corners[:,2].min())>=float(self._table)+.002
        feasible=bool(width>=.012 and int(inside.sum())>=12 and supported)
        return dict(feasible=feasible,source_id=str(target_id),points_in_capture=int(inside.sum()),
                    pad_clear_of_support=supported,identity=evidence.get('identity',{}).get('status'),
                    source='current RGB-D and native robot fingertip geometry; closure feasibility, not holding evidence')
    def grip(self,width_m,arm=None,intent='grasp',target_id=None):
        w=float(width_m)
        if not np.isfinite(w) or not 0<=w<=.085:raise ValueError('gripper width outside [0,.085]')
        if intent not in ('grasp','grasp_contact','contact_clearance'):raise ValueError('unknown gripper intent')
        clearance=intent=='contact_clearance'
        if clearance and (transport_roles(self.instruction()) is not None or self._attachment.snapshot()['possible']):
            raise ValueError('contact clearance requires a non-transport interaction without possible cargo')
        if w<.025 and self._motion_failure is not None:
            capture=self.grasp_capture(target_id) if intent=='grasp_contact' else None
            if not clearance and not (capture and capture['feasible']):
                raise ActionPostconditionFailed(dict(self._motion_failure,
                    instruction='Close blocked after failed motion. Correct the motion, or use close_lift(accept_contact=True) only when current RGB-D verifies the target in the fingertip capture volume.'))
            self._g._log('[SKILL_CAPTURE] '+json.dumps(dict(intent=intent,capture=capture)))
        item=self._before('grip',width_m=w,intent=intent)
        current=float(self.gripper().get('width_m',0.))
        if (self._stage_boundaries and w>=.025 and not self._g.api.closed_command
                and current>=.070):
            self._after(item,skipped='already_open')
            self._pregrasp_moves=0
            return
        self._g.api._check('grip',reserve=self._completion_reserve('grip',w))
        self._g.api.grip(w,arm=arm);self._after(item)
        if w>=.025:
            self._verified_holding=False
            self._attachment.update(dict(native_step=self.steps(),holding=dict(status='OPEN_COMMAND_NO_VERIFIED_HOLD')),
                                    self.eef(),self.tool_rotation(),False)
            self._pregrasp_moves=0
        if self._stage_boundaries:
            self._needs_lift_observation=w<.025 and not clearance
            self._close_pose=np.asarray(self.eef()).copy() if w<.025 and not clearance else None
            if w<.025 and not clearance:
                
                
                self.verify()
    def retreat(self,direction=None,distance=.03,release_contact=False):
        distance=float(distance)
        if not .005<=distance<=.04:raise ValueError('retreat distance must be 5 to 40 mm')
        current=np.asarray(self.eef(),float)
        if direction is None:
            prior=next((np.asarray(s['xyz']) for s in reversed(self._motion_samples)
                        if .005<np.linalg.norm(np.asarray(s['xyz'])-current)<.12),None)
            if prior is None:raise ValueError('no measured recent approach; provide a direction justified by current contact geometry')
            direction=prior-current
        vector=np.asarray(direction,float)
        if vector.shape!=(3,) or not np.isfinite(vector).all() or np.linalg.norm(vector)<1e-6:
            raise ValueError('finite nonzero retreat direction required')
        if release_contact:
            evidence=self.verify()
            hold=evidence.get('holding',{}).get('status','UNKNOWN')
            if self._verified_holding or (transport_roles(self.instruction()) is not None and
                    self._g.api.closed_command and hold not in ('CONTACT_WITHOUT_OBJECT_MOTION','EMPTY_GRASP')):
                raise ValueError('cargo held or uncertain: retreat preserves grip; explicit contact release refused')
            self.grip(.08)
        target=current+vector/np.linalg.norm(vector)*distance
        
        
        return self.move(target,rotation=np.asarray(self.tool_rotation()),seconds=.3,profile='retreat')
    def settle(self,seconds=.2):
        seconds=float(seconds)
        if not np.isfinite(seconds) or not .01<=seconds<=.6:raise ValueError('settle seconds outside [.01,.6]')
        item=self._before('settle',seconds=seconds)
        self._g.api._check('settle',seconds,reserve=self._completion_reserve('settle'))
        self._g.api.settle(seconds);self._after(item)
    def move_path(self,points,rotation=None,seconds=1.2,arm=None):
        pts=list(points)
        if not 1<=len(pts)<=4:raise ValueError('one to four path points required')
        result=0.
        for p in pts:result=self.move(p,rotation=rotation,seconds=max(.15,float(seconds)/len(pts)),arm=arm)
        return result
    def graspvla(self,text,hint_xyz=None,max_native_steps=200):
        if hint_xyz is not None:
            hint=np.asarray(hint_xyz,float)
            if hint.shape!=(3,) or not np.isfinite(hint).all():raise ValueError('bad measured grasp hint')
        item=self._before('graspvla',text=str(text),hint_xyz=None if hint_xyz is None else hint.tolist(),max_native_steps=int(max_native_steps))
        reply=self._g.api.graspvla_bounded(str(text),hint_xyz=hint_xyz,max_native_steps=min(260,max(120,int(max_native_steps))))
        self._after(item,reply=reply);return reply


def semantic_observation(api,instruction):
    roles=transport_roles(instruction)
    result=dict(roles=roles,native_step=int(api.steps()),target=[],receiver=[],errors=[])
    if roles is None or os.environ.get('GD_AGENT_SAM3')!='1':return result
    previous=api._automatic_semantics;api._automatic_semantics=True
    try:
        for role in ('target','receiver'):
            for camera in api.cameras:
                try:
                    with contextlib.redirect_stdout(io.StringIO()):
                        found=api.segment(roles[role+'_query'],camera)
                        for m in found:
                            m['id']=role[0].upper()+str(len(result[role]));result[role].append(m)
                except Exception as exc:result['errors'].append(dict(role=role,camera=camera,error=str(exc)[:1200]))
    finally:api._automatic_semantics=previous
    return result


def semantic_summary(data):
    result={k:v for k,v in data.items() if k not in ('target','receiver')}
    for role in ('target','receiver'):
        result[role]=[dict(id=m['id'],score=m['score'],box=m['box'],
                          center=np.asarray(m['center']).tolist(),extent=np.asarray(m['extent']).tolist(),
                          z_min=m['z_min'],top=m['top'],point_count=len(m['points']),camera=m['camera'],native_step=m['native_step'],
                          clean_center=m['clean_center'].tolist(),clean_extent=m['clean_extent'].tolist(),
                          clean_z_min=m['clean_z_min'],clean_top=m['clean_top'],clean_point_count=m['clean_point_count'],
                          retained_fraction=m['retained_fraction'])
                      for i,m in enumerate(data[role])]
        for compact,item in zip(result[role],data[role]):
            if item.get('proposal_source'):compact['proposal_source']=item['proposal_source']
    result['warning']='Query-based proposals, not verified identities. Visible bounds are not contact/support or full object bounds.'
    return result


def build_scene(g,obs,api):
    comps=[]
    for c in obs['clusters']:
        if 'points' not in c or c['h']>.5 or max(c['dx'],c['dy'])>.6 or len(c['points'])<30:continue
        comps.append(component_summary(c,len(comps)))
    api._table=obs['table'];placement=g._recovery.placement;grasp=g._recovery.grasp
    hints=dict(old_target_anchor=compact_reference(g._target.anchor),old_target_current=compact_reference(g._target.current),
               old_identity_verdict=g._target.verdict.code,old_receiver_anchor=compact_reference(g._goal.anchor),
               warning='Old tracks can be wrong/stale, particularly an intermediate waypoint mistaken for receiver.')
    if placement is not None:hints['recorded_placement_xyz']=np.asarray(placement.goal_xyz).tolist()
    if grasp is not None:
        hints['recorded_grasp_xyz']=None if grasp.close_eef is None else np.asarray(grasp.close_eef).tolist()
        hints['recorded_grasp_center']=None if grasp.center is None else np.asarray(grasp.center).tolist()
    release=next((x for x in reversed(getattr(g,'_native_command_history',[]))
                  if x['op']=='grip' and x['width']>=.025),None)
    fit=g._pose_fit_at_close
    if (release is not None and fit is not None and g._pose_grasp_eef is not None
            and g._pose_grasp_rotation is not None):
        offset=np.asarray(fit['center'])-np.asarray(g._pose_grasp_eef)
        consistent=np.linalg.norm(offset[:2])<=.14
        if consistent:
            target=np.asarray(release['release_eef'])+offset@np.asarray(g._pose_grasp_rotation)@np.asarray(release['rotation']).T
            hints['last_released_target_prediction']=dict(center=target.tolist(),
                source='measured close-frame object-to-tool offset propagated through actual release pose',
                observed=False,uncertainty_m=.06,gripper_before_release=release.get('gripper_before'),
                note='Identity hypothesis only; remeasure around it. Relational target description refers to initial scene, not current scene.')
        else:hints['last_grasp_identity_inconsistent']=True
    budget=api.budget_guidance()
    return dict(version=2,instruction=g._instruction,native_step=int(api.steps()),remaining_physical_steps=budget['remaining_steps'],
                budget=budget,budget_guidance=budget,
                eef=np.asarray(api.eef()).tolist(),rotation=np.asarray(api.tool_rotation()).tolist(),gripper=api.gripper(),
                proprio=api.proprio(),table_z=obs['table'],components=comps,legacy_hints=hints,
                last_diagnosis=g._last_diagnosis.as_dict() if g._last_diagnosis is not None else None,
                segmentation_stats=api.segmentation_stats(),
                capabilities=dict(images=True,rgbd_python=True,native_api=True,ground=False,vqa=False,
                                  sam3=os.environ.get('GD_AGENT_SAM3')=='1',legacy_identity_veto=False),
                native_command_history=getattr(g,'_native_command_history',[])[-30:],
                gripper_command_closed=bool(g.api.closed_command),
                bounds=dict(xy=[-.55,.55],z=[obs['table']+.004,obs['table']+.68]))


def stop_completion_allowed(admitted,completion):
    
    if admitted.get('decision')!='STOP':return False
    if admitted.get('outcome','unresolved')!='complete':return True
    return bool(completion.get('verified',False))


def expose_evidence(scene,evidence):
    
    scene['independent_evidence']=copy.deepcopy(evidence)
    scene['identity']=copy.deepcopy(evidence.get('identity') or dict(status='UNKNOWN'))
    scene['target']=copy.deepcopy(evidence.get('target') or dict(observed=False,status='SOURCE_UNOBSERVED'))
    scene['holding']=copy.deepcopy(evidence.get('holding') or dict(status='UNKNOWN',
        gripper=scene.get('gripper',{}),measured_object_to_tool_offset_world=None,offset_valid_for_transport=False))
    scene['placement']=copy.deepcopy(evidence.get('placement') or {})
    return scene


def run_agent(g):
    if os.environ.get('GD_LLM_FINAL_ENABLED','1')!='1':emit(g,'DISABLED');return
    if getattr(g,'_llm_final_called',False):return
    g._llm_final_called=True
    if g.api.physical_stopped:emit(g,'SKIPPED',reason='native physical stream stopped');return
    if g.api.budget_snapshot()['total_remaining_steps']<80:
        emit(g,'SKIPPED',reason='total remaining budget below80');return
    if g.api.phase=='native':g.api.enter_llm_phase()
    if g._budget_left()<80:emit(g,'SKIPPED',reason='LLM total remaining budget below80');return
    path=Path(os.environ['GD_GUARD_FROZEN']);source=path.read_text()
    spec=importlib.util.spec_from_file_location('native_agent_reference',path)
    native=importlib.util.module_from_spec(spec);spec.loader.exec_module(native)
    api=AgentApi(g)
    api.prepare_reference()
    api._stage_boundaries=True
    safe={name:value for name,value in vars(__import__('builtins')).items() if name in
          ('print','len','range','min','max','sorted','sum','enumerate','zip','float','int','str','bool','dict','list','tuple','set',
           'abs','round','all','any','isinstance','Exception','ValueError','RuntimeError','map','filter','reversed')}
    safe['__import__']=numerical_import
    safe['hasattr']=public_hasattr
    safe['dir']=public_dir
    namespace=dict(__builtins__=safe,np=np,math=math,api=api,native=native,observe=lambda camera='cam_high':observe(g,camera),
                   eef=api.eef,tool_rotation=api.tool_rotation,capture=api.capture,
                   gripper=api.gripper,proprio=api.proprio,steps=api.steps,
                   remember=api.remember,recall=api.recall,verify=api.verify,
                   completion_status=api.completion_status,
                   inspect=api.inspect,points=api.points,grasp_candidate=api.grasp_candidate,segment=api.segment,segment_point=api.segment_point,log=api.log,
                   globals=public_globals)
    native_symbols={}
    for name,value in vars(native).items():
        if name.startswith('__') or name in namespace or name=='run':continue
        function=inspect.isfunction(value) and value.__module__==native.__name__
        if function or isinstance(value,(int,float,str,list,tuple,dict,np.ndarray)):
            namespace[name]=value
            if function:native_symbols[name]=str(inspect.signature(value))[:300]
    clean=g._pose_clean_observation
    if clean is not None:
        namespace['reference']=dict(frame=clean[0],table=clean[1],clusters=clean[2],
            target=api._verifier.reference_target,receiver=getattr(api._verifier,'receiver_component',None))
    base_namespace_names=set(namespace)
    previous=g._origin;g._origin='ENCORE_AGENT';feedback=None;begin=int(api.steps());rounds=0;end_reason='ROUND_LIMIT';stop_reviews=0;api_failures=0;zero_progress_rounds=0
    supervisor=ProgressSupervisor();contact_stop_review=False;skill_stop_review=False
    try:
        emit(g,'START',budget=g._budget_left(),physical_budget=g.api.budget_snapshot(),
             round_limit=MAX_ROUNDS,legacy_identity_veto=False)
        with g.api.recovery(reserve=0,cap=g._budget_left()):
            for turn in range(1,MAX_ROUNDS+1):
                if g.api.physical_stopped or g._budget_left()<40:end_reason='PHYSICAL_BUDGET_OR_STOP';break
                api.begin_round()
                obs=observe(g)
                namespace.update({k:obs[k] for k in ('frame','rgb','valid','X','Y','Z','table','clusters')})
                namespace['frames']={camera:api.capture(camera) for camera in api.cameras}
                verification=api.verify();semantics=api._semantic
                completion=api.completion_status()
                namespace['semantic']=semantics
                namespace['verification']=verification
                namespace['completion']=completion
                grasp_candidates=api.grasp_candidate_summary()
                namespace['grasp_candidates']=grasp_candidates
                scene=build_scene(g,obs,api);scene['semantic_instances']=semantic_summary(semantics)
                expose_evidence(scene,verification)
                scene['completion']=completion
                scene['grasp_candidates']=grasp_candidates
                namespace['current_scene']=scene
                scene['initial_semantic_reference']=semantic_summary(api._reference_semantic) if hasattr(api,'_reference_semantic') else None
                scene['budget_guidance']=api.budget_guidance()
                scene['segmentation_stats']=api.segmentation_stats()
                scene['episodic_memory']=api.recall()
                namespace['memory']=scene['episodic_memory']
                scene['native_symbols']=native_symbols
                scene['api_schema']=api.schema()
                scene['last_motion']=api._last_motion
                scene['motion_failure']=api._motion_failure
                scene['skill_runtime']=api._skills.recommendations(verification)
                scene['attachment']=api._attachment.snapshot(api.eef())
                namespace.update(holding=scene['holding'],attachment=scene['attachment'],placement=scene['placement'])
                scene['pending_plan']=api.plan_status()
                scene['contact_recovery']=dict(
                    available=api._motion_failure is not None,
                    release_attempted=not bool(g.api.closed_command),
                    cargo_verified=api._verified_holding,
                    grip_width_m=api.gripper().get('width_m'),
                    modes=['preserve','open','narrow'] if transport_roles(g._instruction) is None and not api._attachment.snapshot()['possible'] else ['preserve'],
                    instruction='Choose an explicit contact_escape grip_mode: preserve, open (80 mm), or narrow (0 mm, only non-transport without cargo). Then test a measured short retreat. A narrow command is not an opening; default release_contact=True opens again, so pass grip_mode=narrow to test narrow and retreat together.')
                scene['python_names']=sorted(k for k in namespace if not k.startswith('__'))[:180]
                request=dict(scene=scene,feedback=feedback)
                if turn==1:
                    request['program_source']=source
                    reference=g._pose_clean_observation
                    if reference is not None:
                        from PIL import Image
                        buf=io.BytesIO();Image.fromarray(reference[0].rgb).save(buf,format='PNG')
                        request['reference_png_b64']=base64.b64encode(buf.getvalue()).decode()
                        request['reference_components']=[component_summary(c,i) for i,c in enumerate(reference[2])
                                                        if 'points' in c and len(c['points'])>=30]
                        arrays=dict(rgb=np.asarray(reference[0].rgb),depth=np.asarray(reference[0].depth),
                            intrinsics=np.asarray(reference[0].intrinsics),t_base_cam=np.asarray(reference[0].t_base_cam))
                        for i,c in enumerate(reference[2]):
                            if 'points' in c:
                                arrays['cluster_%03d_points'%i]=np.asarray(c['points'])
                                arrays['cluster_%03d_colors'%i]=np.asarray(c['colors'])
                        buf=io.BytesIO();np.savez_compressed(buf,**arrays)
                        request['reference_geometry_b64']=base64.b64encode(buf.getvalue()).decode()
                reply,_=g.api._call('agent_plan',**request);result=reply['planning'];rounds=turn
                if result.get('native_stream_stopped'):end_reason='NATIVE_STREAM_STOP';break
                emit(g,'MODEL_RETURNED',turn=turn,http_ok=result.get('http_ok'),code_valid=result.get('code_valid'),
                     latency_s=result.get('latency_s'),decision=result.get('decision'),reason=result.get('reason'),error=result.get('error'))
                if not result.get('code_valid'):
                    feedback=dict(error=result.get('error'),executed=False)
                    if not result.get('http_ok'):
                        api_failures+=1
                        transient=result.get('error_type') in ('URLError','TimeoutError','ConnectionError') or result.get('http_status') in (429,502,503,504)
                        if not transient or result.get('transport_retries_exhausted') or api_failures>=3:end_reason='API_ERROR';break
                        time.sleep(.5)
                    continue
                api_failures=0
                admitted=validate_reply(result)
                if admitted['decision']=='STOP':
                    if (admitted['outcome']=='unresolved' and api._motion_failure is not None
                            and g.api.closed_command and transport_roles(g._instruction) is None
                            and not contact_stop_review and g._budget_left()>100):
                        contact_stop_review=True
                        feedback=dict(failure_report=api._motion_failure,
                            request='Several translations failed while fingers remained closed. Contact release has NOT been tried. There is no transported-object task. Consider api.retreat(distance=.03,release_contact=True) using recorded actual approach; remeasure after release. If geometry makes release unsafe, STOP unresolved with that evidence. No need to repeat blocked closed-gripper moves.')
                        emit(g,'CONTACT_RELEASE_REVIEW',turn=turn)
                        g.api._call('agent_feedback',feedback=feedback)
                        continue
                    if (admitted['outcome']=='unresolved' and not skill_stop_review
                            and g._pose_clean_observation is not None and g._budget_left()>180):
                        skill_stop_review=True
                        feedback=dict(request='Before stopping unresolved, audit the remaining feasible recovery skills. '
                            'If source/support evidence is missing, obtain a new measured view or refine a source mask. '
                            'If a measured grasp is defensible, use regrasp or close_lift, then carry/place as separate skills. '
                            'You may still STOP unresolved with the concrete missing precondition; do not force an unsafe action.',
                            completion=completion,skill_runtime=scene['skill_runtime'])
                        g.api._call('agent_feedback',feedback=feedback)
                        emit(g,'SKILL_STOP_REVIEW',turn=turn)
                        continue
                    accepted=stop_completion_allowed(admitted,completion)
                    if not accepted and stop_reviews<2:
                        stop_reviews+=1
                        feedback=dict(stop_proposal=admitted['reason'],verification_required=True,
                            independent_evidence=verification,
                            completion=completion,
                            request='Completion is NOT verified. Read the independent contradictions and identity candidates. Repeating a visual assertion is not evidence. Use the other camera/source signature, inspect()/points()/grasp_candidate(), then execute a bounded corrective grasp or placement when defensible. If no safe defensible correction exists, return STOP with outcome="unresolved" and state the missing evidence.')
                        emit(g,'STOP_REJECTED',turn=turn,claimed_outcome=admitted['outcome'],
                             missing=completion['missing'])
                        g.api._call('agent_feedback',feedback=feedback)
                        continue
                    if not accepted:end_reason='COMPLETION_NOT_VERIFIED'
                    elif admitted['outcome']=='complete':end_reason='GEOMETRY_CONSISTENT_STOP'
                    else:end_reason='UNRESOLVED_STOP'
                    feedback=dict(completion=completion,independent_evidence=verification,
                                  claimed_outcome=admitted['outcome'],stop_accepted=accepted,
                                  final_outcome=admitted['outcome'] if accepted else 'unresolved',
                                  end_reason=end_reason)
                    g.api._call('agent_feedback',feedback=feedback)
                    emit(g,'STOP_EVIDENCE',completion=completion,
                         completion_verified=completion.get('verified',False),stop_accepted=accepted,
                         claimed_outcome=admitted['outcome'],final_outcome=feedback['final_outcome'])
                    break
                output=io.StringIO();api._physical=0;api._commands=[];error=None;fatal=False
                start=time.monotonic();step=int(api.steps());boundary=None;failure=None;skill_start=len(api._skills.events)
                def timeout(signum,stack):raise TimeoutError('snippet45second wall limit')
                old_handler=signal.signal(signal.SIGALRM,timeout)
                try:
                    signal.alarm(45)
                    with contextlib.redirect_stdout(output):
                        if admitted.get('plan'):
                            api.set_plan(admitted['plan'],admitted['reason'])
                            api.run_next()
                        else:exec(compile(admitted['code'],'<agent_turn_%02d>'%turn,'exec'),namespace)
                except ObservationBoundary as exc:
                    boundary=str(exc)
                except ActionPostconditionFailed as exc:
                    failure=exc.report;error=str(exc)
                except Exception as exc:
                    error=''.join(traceback.format_exception_only(type(exc),exc)).strip();fatal=fatal_execution_error(exc)
                finally:
                    signal.alarm(0);signal.signal(signal.SIGALRM,old_handler)
                after=api.verify() if not fatal and not g.api.physical_stopped else (api._verification or verification)
                if failure:
                    retired=api._skills.plan.invalidate(failure['code'])
                else:retired=[]
                feedback=dict(turn=turn,stdout=output.getvalue()[-11000:],error=error,commands=api._commands,
                              consumed=int(api.steps())-step,wall_s=round(time.monotonic()-start,3),
                              remaining_steps=g._budget_left(),
                              physical_budget=g.api.budget_snapshot(),
                              segmentation_stats=api.segmentation_stats(),
                              memory=api._memory.summary(after,(semantics.get('roles') or {}).get('relation')),
                              skills=copy.deepcopy(api._skills.events[skill_start:]),retired_plan_steps=retired,
                              after_evidence=after,pending_plan=api.plan_status())
                progress=supervisor.update(api._commands,api._information,error,failure,
                                           verification,after,api._skills.events[skill_start:])
                feedback['progress_guard']=progress
                feedback['failure_report']=failure
                zero_progress_rounds=progress['idle_rounds']
                if progress['replan']:
                    retired=api._skills.plan.invalidate('GLOBAL_REPLAN_REQUIRED')
                    removed=reset_transient_namespace(namespace,base_namespace_names)
                    api._manual_instances.clear()
                    emit(g,'GLOBAL_REPLAN_REQUIRED',turn=turn,progress=progress)
                    feedback['replan_context']=dict(original_goal=g._instruction,
                        actual_pose=np.asarray(api.eef()).tolist(),schema=api.schema(),
                        retired_plan_steps=retired,cleared_python_names=removed,plan_revision=api._skills.plan.revision,
                        instruction=progress['instruction'])
                if boundary:
                    feedback['observation_boundary']=boundary
                    feedback['continuation']='The logged commands completed. Remaining code was NOT executed. Read fresh holding evidence and object/tool offset before planning the next phase; keep gripping if the object followed the tool even when proxy effort is small.'
                if error and 'RecoveryBudgetExceeded' in error:
                    feedback['budget_retry']='The rejected command executed zero steps. Replan shorter primitives within remaining_steps; stop unresolved if insufficient for a defensible correction.'
                g.api._call('agent_feedback',feedback=feedback)
                emit(g,'EXECUTED',turn=turn,physical_commands=len(api._commands),consumed=feedback['consumed'],
                     consecutive_zero_progress=zero_progress_rounds,error=error)
                if fatal:end_reason='BUDGET_OR_NATIVE_STOP';break
                if progress['stop']:
                    end_reason='REPEATED_FAILURE_AFTER_REPLAN';emit(g,'PROGRESS_GUARD_STOP',progress=progress);break
    except Exception as exc:
        end_reason='AGENT_ERROR';emit(g,'ERROR',error_type=type(exc).__name__,reason=str(exc))
    finally:
        g._agent_result=dict(reason=end_reason,rounds=rounds,physical_steps=int(api.steps())-begin)
        g._origin=previous;emit(g,'END',rounds=rounds,physical_steps=int(api.steps())-begin,reason=end_reason,
                                 physical_budget=g.api.budget_snapshot(),
                                 segmentation_stats=api._segmentation_stats)
