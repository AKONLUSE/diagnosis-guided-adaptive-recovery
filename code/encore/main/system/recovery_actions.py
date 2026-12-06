from contextlib import contextmanager
from dataclasses import dataclass,field
import json
import numpy as np
from pose_support import yaw_for_grasp
from generic_release import release_plan
from recovery_budget import RecoveryBudgetExceeded


@dataclass
class GraspTemplate:
    segment:list=field(default_factory=list)
    center:object=None
    shape:object=None
    width:float=0.
    rotation:object=None
    close_eef:object=None


@dataclass
class PlacementTemplate:
    segment:list=field(default_factory=list)
    goal_xyz:object=None
    source_xy:object=None


def translate_segment(segment,delta_xy,delta_z=0.):
    output=[]
    for item in segment:
        p=dict(item)
        if 'xyz' in p:
            xyz=np.asarray(p['xyz'],float).copy();xyz[:2]+=np.asarray(delta_xy);xyz[2]+=delta_z
            p['xyz']=xyz.tolist()
        output.append(p)
    return output


class RecoveryActions:
    FAULTS={'EMPTY_GRASP','OBJECT_SLIPPED','CONTACT_WITHOUT_LIFT',
            'TARGET_IDENTITY_DRIFT','HOLD_LOST_AFTER_VERIFIED','GRASP_CONTACT_LOST'}
    def __init__(self,owner):
        self.g=owner;self.active=False;self.attempts=0;self.transactions=0
        self.grasp=None;self.placement=None;self.events=[]
        self.resume_target=None
        self.current_method=None;self.hold_method=None
    def emit(self,code,**data):
        row=dict(code=code,native_step=int(self.g.api.steps()),**data)
        self.events.append(row);self.g._log('[recovery] '+json.dumps(row))
    @contextmanager
    def transaction(self,kind,cap=450):
        old=self.g._origin;was_active=self.active;self.active=True;self.g._origin='RECOVERY';self.transactions+=1
        self.emit('RECOVERY_BEGIN',kind=kind,transaction=self.transactions)
        try:
            with self.g.api.recovery(reserve=150,cap=cap):yield
        except BaseException:
            raise
        else:
            if kind!='GMO_COLLISION_ALARM':
                self.g._maybe_online_handoff('RECOVERY_COMPLETED_WITH_UNRESOLVED_FAULT')
        finally:
            self.g._origin=old;self.active=was_active if self.g.api.collision_enabled else False
            self.emit('RECOVERY_END',kind=kind,verified_hold=bool(self.g._holding_evidence))
    def seal_grasp(self,segment,width,fit):
        center=(np.asarray(fit['center'],float).copy() if fit is not None else None)
        if center is None and self.g._target.current is not None:
            p=self.g._target.current;center=np.array([p['cx'],p['cy'],p['top']-p['h']/2])
        self.grasp=GraspTemplate([dict(c) for c in segment],center,fit,float(width),
                                  np.asarray(self.g.api.tool_rotation(),float).copy())
        last=next((c for c in reversed(segment) if 'xyz' in c),None)
        if last is not None and center is not None and np.linalg.norm(np.asarray(last['xyz'])[:2]-center[:2])>.10:
            self.grasp.segment=[]
            self.emit('GRASP_TEMPLATE_IDENTITY_REJECTED',reason='recorded command is outside locked source footprint')
        self.emit('GRASP_TEMPLATE_SEALED',commands=len(segment),target_observed=center is not None)
    def seal_placement(self,segment,source_xy):
        xyz=[i for i,c in enumerate(segment) if 'xyz' in c]
        if not xyz:return
        final=segment[xyz[-1]]['xyz']
        first=next((i for i in xyz if np.linalg.norm(np.asarray(segment[i]['xyz'])[:2]-source_xy)>.08),None)
        if first is None:return
        self.placement=PlacementTemplate([dict(c) for c in segment[first:]],list(final),list(source_xy))
        self.emit('PLACEMENT_TEMPLATE_SEALED',commands=len(self.placement.segment),goal_xyz=list(final),
                  held_at_seal=bool(self.g._holding_evidence))
    def _hold(self):
        v=self.g._measure_hold()
        if v is not None and v.code=='HOLD_VERIFIED':
            self.g._holding_evidence=True;self.g._ever_held=True;self.g.state='HOLDING'
            self.hold_method=self.current_method
            self.g._attachment_recovered=self.current_method!='template'
            self.g.recoveries+=1;self.emit('RECOVERY_HOLD_VERIFIED');return True
        self.emit('RECOVERY_HOLD_NOT_VERIFIED',diagnosis=v.code if v is not None else 'HOLD_UNOBSERVABLE')
        return False
    def _lift_and_verify(self,fit,rotation):
        e=np.asarray(self.g.api.eef(),float)
        self.g.api.move([e[0],e[1],max(e[2]+.07,fit['top']+.10)],rotation=rotation,seconds=.6)
        return self._hold()
    def _grasp_replay(self,fit):
        if getattr(self.g,'_ablation_layer','')=='l2':return False
        tmpl=self.grasp
        if tmpl is None or tmpl.center is None or not tmpl.segment:return False
        if tmpl.shape is not None:
            if abs(tmpl.shape['height']-fit['height'])>.025:return False
            old=sorted([tmpl.shape['length'],tmpl.shape['width'],tmpl.shape['height']])
            new=sorted([fit['length'],fit['width'],fit['height']])
            if any(abs(a-b)>max(.025,.30*max(a,b)) for a,b in zip(old,new)):return False
        delta=np.asarray(fit['center'])[:2]-np.asarray(tmpl.center)[:2]
        dz=fit['support']-(tmpl.shape['support'] if tmpl.shape is not None else fit['support'])
        if np.linalg.norm(delta)>.22 or abs(dz)>.035:return False
        segment=translate_segment(tmpl.segment,delta,dz)
        first=next((p for p in segment if 'xyz' in p),None)
        if first is None:return False
        self.emit('TRANSLATED_GRASP_REPLAY',delta_xy=delta.tolist(),delta_z=float(dz))
        self.g.api.grip(.08);self.g._pose_open=True
        e=np.asarray(self.g.api.eef(),float)
        clearance=max(e[2],fit['top']+.09,first['xyz'][2])
        if self.g.api.move([e[0],e[1],clearance],seconds=.5)>.035:return False
        if self.g.api.move([first['xyz'][0],first['xyz'][1],clearance],
                           rotation=first.get('rotation'),seconds=.5)>.035:return False
        for p in segment:
            if 'settle' in p:self.g.api.settle(min(p['settle'],.3));continue
            residual=self.g.api.move(p['xyz'],rotation=p.get('rotation'),seconds=min(p.get('seconds',1.),.7))
            if residual>.035 and p['xyz'][2]>fit['support']+.012:return False
        self.g._set_close_fit(fit)
        self.g.api.grip(tmpl.width);self.g._pose_open=False
        return self._lift_and_verify(fit,tmpl.rotation)
    def _geometry_regrasp(self,fit):
        if getattr(self.g,'_ablation_layer','')=='l1':return False
        if fit['width']>.071 or fit['height']<.012:return False
        r=yaw_for_grasp(self.g.api.tool_rotation(),fit['long'])
        center=np.asarray(fit['center']);hover=fit['top']+.10
        e=np.asarray(self.g.api.eef(),float)
        self.emit('CURRENT_GEOMETRY_REGRASP',center=center.tolist(),
                  dimensions=[fit['length'],fit['width'],fit['height']])
        self.g.api.grip(.08);self.g._pose_open=True
        if self.g.api.move([e[0],e[1],max(e[2],hover)],seconds=.5)>.035:return False
        if self.g.api.move([center[0],center[1],hover],rotation=r,seconds=.6)>.035:return False
        z=max(fit['support']+.018,fit['top']-.60*fit['height'])
        if self.g.api.move([center[0],center[1],z],rotation=r,seconds=.6)>.025:return False
        self.g._set_close_fit(fit);self.g.api.grip(0.);self.g._pose_open=False
        return self._lift_and_verify(fit,r)
    def _vla_regrasp(self,fit):
        if getattr(self.g,'_ablation_layer','')=='l1':return False
        if not self.g._vla_enabled or self.g._budget_left()<420:return False
        center=np.asarray(fit['center'],float)
        self.emit('BOUNDED_MODEL_GRASP_BEGIN',hint_xyz=center.tolist())
        self.g._set_close_fit(fit)
        try:
            reply=self.g.api.graspvla_bounded(self.g._grasp_instruction(),hint_xyz=center.tolist(),max_native_steps=280)
        except RuntimeError as exc:
            self.emit('MODEL_GRASP_UNAVAILABLE',reason=str(exc));return False
        closed=bool(reply.get('gripper_command_closed',False))
        self.g.api.closed_command=closed;self.g._pose_open=not closed
        if not closed:return False
        return self._hold()
    def _retry_regrasp(self):
        if self.attempts>=3:return False
        self.g._holding_evidence=False
        layer=getattr(self.g,'_ablation_layer','')
        methods={'l1':('template',),'l2':('geometry','model')}.get(layer,('template','geometry','model'))
        for method in methods:
            fit=self.g._observe_target_fit(allow_wide=True)
            if fit is None:
                self.emit('TARGET_REOBSERVATION_REQUIRED')
                e=np.asarray(self.g.api.eef(),float)
                if self.g.api.move([e[0],e[1],e[2]+.08],seconds=.5)>.035:return False
                fit=self.g._observe_target_fit(allow_wide=True,refine=True)
                if fit is None:return False
            if self.attempts>=3:return False
            self.attempts+=1
            self.current_method=method
            self.emit('REGRASP_ATTEMPT',number=self.attempts,method=method)
            if method=='template' and self._grasp_replay(fit):return True
            if method=='geometry' and self._geometry_regrasp(fit):return True
            if method=='model' and self._vla_regrasp(fit):return True
        self.g.state='IDLE';return False
    def recover(self,diagnosis,resume=None,rotation=None):
        if self.active or not self.g._actions_enabled or self.g._budget_left()<250:return False
        try:
            with self.transaction(diagnosis.code):
                held=self._retry_regrasp()
                if not held:return False
                if resume is not None:
                    goal=self.g._reanchor_command(resume)
                    e=np.asarray(self.g.api.eef(),float)
                    clearance=max(e[2],goal[2])+.05
                    if self.g.api.move([e[0],e[1],clearance],rotation=rotation,seconds=.5)>.035:return False
                    if self.g.api.move([goal[0],goal[1],clearance],rotation=rotation,seconds=.6)>.035:return False
                    if self.g.api.move(goal,rotation=rotation,seconds=.6)>.035:return False
                    self.emit('PROGRAM_MOVE_RESUMED',xyz=np.asarray(goal).tolist())
                    self.resume_target=np.asarray(goal,float).copy()
                return True
        except RecoveryBudgetExceeded:
            self.emit('RECOVERY_DEFERRED_FOR_COMPLETION_BUDGET');return False
    def _retry_placement(self,assume_held=False,release=True):
        if getattr(self.g,'_ablation_layer','')=='l2':return False
        if self.active or not self.g._actions_enabled or self.placement is None:return False
        if self.g._budget_left()<230:return False
        try:
            with self.transaction('PLACEMENT_RETRY',cap=500):
                if not assume_held and not self._retry_regrasp():return False
                fit=self.g._pose_fit_at_close
                region=self.g._refresh_goal(self.placement.goal_xyz)
                if fit is None:
                    self.emit('PLACEMENT_RETRY_UNOBSERVABLE');return False
                r0=self.g._pose_grasp_rotation;r=np.asarray(self.g.api.tool_rotation(),float)
                offsets=(fit['corners']-self.g._pose_grasp_eef)@r0@r.T
                calibrated=(self.hold_method=='template' or (assume_held and not self.g._pose_active
                             and not self.g._attachment_recovered))
                if getattr(self.g,'_ablation_layer','')=='l1' and not calibrated:
                    self.emit('PLACEMENT_RETRY_REQUIRES_TEMPLATE_CALIBRATION');return False
                if calibrated:
                    target=np.asarray(self.placement.goal_xyz,float).copy()
                    target[:2]+=self.g._goal.delta
                    grasp=self.grasp
                    if grasp is not None and grasp.close_eef is not None and grasp.center is not None:
                        original_offset=np.asarray(grasp.close_eef)-np.asarray(grasp.center)
                        current_offset=self.g._pose_grasp_eef-np.asarray(fit['center'])
                        correction=current_offset-original_offset
                        if np.linalg.norm(correction)<.06:target+=correction
                    plan=dict(xyz=target,mode='CALIBRATED_TEMPLATE_RELEASE')
                else:
                    plan=release_plan(offsets,region,r@r0.T@fit['long']) if region is not None else None
                if plan is None:
                    self.emit('PLACEMENT_RETRY_GEOMETRY_UNSUPPORTED');return False
                e=np.asarray(self.g.api.eef(),float)
                cruise=max(e[2],float(plan['xyz'][2])+.08)
                if self.g.api.move([e[0],e[1],cruise],seconds=.5)>.035:return False
                segment=self.placement.segment
                last=max(i for i,c in enumerate(segment) if 'xyz' in c)
                self.emit('PLACEMENT_TEMPLATE_REANCHORED',delta_xy=self.g._goal.delta.tolist(),
                          final_xyz=np.asarray(plan['xyz']).tolist(),mode=plan['mode'])
                for i,c in enumerate(segment):
                    if 'settle' in c:self.g.api.settle(min(c['settle'],.3));continue
                    target=(np.asarray(plan['xyz']) if i==last else self.g._goal.translate(c['xyz']))
                    if i!=last:target[2]=max(target[2],cruise)
                    if self.g.api.move(target,rotation=c.get('rotation'),seconds=min(c.get('seconds',1.),.7))>.035:
                        self.emit('PLACEMENT_REPLAY_ARRIVAL_REJECTED');return False
                gap=float(self.g.api.gripper()['width_m'])
                if not self.g._holding_evidence or not .003<gap<.070:
                    self.emit('PLACEMENT_REPLAY_HOLD_LOST');return False
                self.g._release_region=region;self.g._release_history=[]
                if not release:
                    self.emit('PLACEMENT_REPLAY_READY_FOR_PROGRAM_OPEN');return True
                self.g.api.grip(.08);self.g._pose_open=True
                self.g._holding_evidence=False;self.g.state='IDLE'
                self.g.api.settle(.3);self.g._verify_release(allow_retry=False)
                self.emit('PLACEMENT_REPLAY_RELEASED');return True
        except RecoveryBudgetExceeded:
            self.emit('PLACEMENT_RETRY_BUDGET_RESERVED');return False
