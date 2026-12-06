import os
import json
import numpy as np
import unified_adapter as base
from diagnostic_core import Context,ObjectEvidence,CollisionEvidence
from pose_support import shape_from_points
from generic_release import relation_from_intent
from target_matching import translate_stale_command,MotionVerdict,placement_intent,composite_articulation
from scene_tracking import TargetMemory,GoalMemory
from recovery_budget import BudgetApi,RecoveryFailed,RecoveryBudgetExceeded
from recovery_actions import RecoveryActions
from recovery_handoff import OnlineRecoveryHandoff,handoff_required
from budget_config import budget_from_environment


class Guardian(base.Guardian):
    def __init__(self,api,log):
        settings=budget_from_environment()
        self.HORIZON=settings['native_horizon']
        llm_extra=settings['llm_extra_steps']
        self._ablation_layer=os.environ.get('GD_ABLATION_LAYER','').strip().lower()
        if self._ablation_layer not in ('','l1','l2'):
            raise ValueError('GD_ABLATION_LAYER must be l1 or l2')
        if self._ablation_layer and os.environ.get('GD_LLM_FINAL_ENABLED','0')=='1':
            raise ValueError('L3 must be disabled for layer ablation')
        self._actions_enabled=os.environ.get('GD_GENERIC_ACTIONS','1')=='1'
        self._vla_enabled=(getattr(self,'_ablation_layer','')!='l1' and os.environ.get('GD_BOUNDED_VLA','1')=='1')
        self.api=BudgetApi(api,self.HORIZON,log,extra_horizon=llm_extra);self._log=log
        self._instruction=str(api.instruction());self._origin='PROGRAM';self.state='IDLE'
        self._t0_early=None;self._t0_clusters=None;self._holding_evidence=False
        self._ever_held=False;self._cycle_cmds=[];self._bound=None;self.sig=None;self.recoveries=0
        self._release_region=None;self._release_history=[];self._pose_init()
        self._target=TargetMemory();self._goal=GoalMemory();self._recovery=RecoveryActions(self)
        self._grasp_segment=[];self._record_grasp=True;self._pending_lift=False
        self._empty_rounds=0;self._last_program_move=None
        self._source_program_xy=None;self._source_delta=None;self._last_lateral_alignment=None
        self._last_diagnosis=None;self._last_hold=None;self._last_release=None
        self._release_retry_used=False;self._suppress_release_verify=False
        self._program_captures=0
        self._composite=composite_articulation(self._instruction)
        self._free_object_transport=placement_intent(self._instruction) is not None
        self._transport_phase=self._free_object_transport and not self._composite
        self._close_native=None;self._max_rise=0.
        self._attachment_recovered=False
        self._finger_gap_at_close=None
        self._online_handoff_reason=None
        self._motion_stall_count=0
        if self.api.collision_enabled:
            from collision_recovery import CollisionSkill
            self._collision=CollisionSkill(self)
            self.api.collision_handler=self._collision.handle
            self.api.payload_reset=self._collision.clear
            self.api.collision_observer=self._observe_collision
        self._log('[unified-recovery] shared diagnosis -> replay / current geometry / goal reanchor')
        if self._ablation_layer:
            self._log('[ablation] layer=%s; native horizon=%d; L3 disabled' % (self._ablation_layer,self.HORIZON))

    def _budget_left(self):return self.api.remaining()

    def _diagnose_collision(self,event):
        phase='GRASP' if event['phase']=='open' else 'TRANSPORT'
        d=self._diagnoser.diagnose(Context(event['native_step'],self.HORIZON,phase,
                                          collision=CollisionEvidence(**event)))
        self._last_diagnosis=d
        self._log('[diagnostic] '+json.dumps(d.as_dict(),sort_keys=True))
        return d

    def _observe_collision(self,event):
        diagnosis=self._diagnose_collision(event)
        self._log('[collision-policy] '+json.dumps(dict(code='RECOVERY_DISABLED_BY_GROUP',
            event_id=event['event_id'],recommendation=diagnosis.action,
            alarm_step=event['native_step'],diagnosed_step=int(self.api.steps()))))

    def _diagnose(self,phase,**measurements):
        measurements.setdefault('previous_hold_verified',self._holding_evidence and not measurements.get('released',False))
        measurements.setdefault('finger_gap_at_close',self._finger_gap_at_close)
        measurements.setdefault('lift_attempted',self._pending_lift)
        if phase=='TRANSPORT' and measurements.get('target_now') is not None and self._goal.current is not None:
            measurements.setdefault('goal',self._goal.current)
        d=self._diagnoser.diagnose(Context(int(self.api.steps()),self.HORIZON,phase,**measurements))
        self._last_diagnosis=d
        if phase=='VERIFY':self._last_release=d
        self._log('[diagnostic] '+json.dumps(d.as_dict(),sort_keys=True));return d

    def _maybe_t0_early(self):
        if self._t0_early is None:
            self._pose_clean_step=int(self.api.steps())
            self._pose_clean_observation=self._pose_observe()
            self._t0_early=self._pose_clean_observation[2];self._t0_clusters=self._t0_early
            self._log('[unified-recovery] clean reference at native_step=%d'%int(self.api.steps()))

    def log(self,msg):
        if self._origin=='PROGRAM':self._maybe_t0_early()
        return self.api.log(msg)

    def capture(self,camera='cam_high'):
        if self._origin=='PROGRAM':self._program_captures+=1;self._maybe_t0_early()
        return self.api.capture(camera)

    def _select_target_component(self,scene):
        if self._target.anchor is None and self._pose_anchor is not None:
            self._target.anchor=self._pose_anchor;self._target.reference=self._pose_anchor
            self._target.current=self._pose_anchor;self._target.clean=list(self._t0_early or [])
        return self._target.observe(scene,after_verified_transport=self._ever_held).target

    def _observe_target_fit(self,allow_wide=False,refine=False):
        fit=self._pose_fit(refine=refine)
        if fit is not None:return self._complete_rigid_extent(fit)
        if not allow_wide:return None
        observation=self._pose_observe(refine=True);component=self._select_target_component(observation[2])
        if component is None:return None
        fit=shape_from_points(component['points'],component['top']-component['h'])
        if fit is None or fit['width']>.20:return None
        fit['blob']=component;fit['color']=np.asarray(component['colors']).mean(0)
        return self._complete_rigid_extent(fit)

    def _complete_rigid_extent(self,fit):
        prior=self._target.anchor
        if prior is None or fit['height']>=.87*prior['h']:return fit
        length=max(prior['dx'],prior['dy'],prior['h'])
        if length<=fit['length']:return fit
        out=dict(fit);out['length']=float(length)
        direction=np.asarray(fit['long'])[:2];side=np.array([-direction[1],direction[0]])
        center=np.asarray(fit['center'])[:2]
        out['corners']=np.array([np.r_[center+a*direction+b*side,z]
             for a in [-length/2,length/2] for b in [-fit['width']/2,fit['width']/2]
             for z in [fit['support'],fit['top']]])
        self._recovery.emit('RIGID_EXTENT_CONSERVATIVE_COMPLETION',observed_length=fit['length'],prior_extent=length)
        return out

    def _set_close_fit(self,fit):
        if fit is None:return
        if self.api.collision_enabled:self._collision.clear('GRASP_GEOMETRY_UPDATED')
        self._pose_shape=fit;self._pose_fit_at_close=fit
        self._pose_grasp_eef=np.asarray(self.api.eef(),float)
        self._pose_grasp_rotation=np.asarray(self.api.tool_rotation(),float)
        b=fit['blob'];self._bound=dict(blue=b['blue'],h=b['h'],foot=max(b['dx'],b['dy']))
        self._target.learn_current_reference(b)

    def _prepare_target_command(self,xyz):
        out=np.asarray(xyz,float).copy();self._maybe_t0_early()
        if not self._transport_phase:return out
        if not self._actions_enabled or not self._pose_open or self.state!='IDLE':return out
        if self._release_region is not None:return out
        p=self._target.bind(self._t0_early or [],out)
        if p is None:return out
        if self._pose_anchor is None:self._pose_anchor=dict(p)
        if self._source_program_xy is None:self._source_program_xy=out[:2].copy()
        v=self._target.observe(self._pose_observe()[2],after_verified_transport=self._ever_held)
        if v.target is not None:
            delta=np.array([v.target['cx']-p['cx'],v.target['cy']-p['cy']])
            if np.linalg.norm(delta)>.025:self._source_delta=delta
            elif v.code=='TARGET_AT_REFERENCE':self._source_delta=None
        if self._source_delta is None or np.linalg.norm(out[:2]-self._source_program_xy)>.025:return out
        if getattr(self,'_ablation_layer','')=='l2':return out
        target=self._target.current
        if target is None:return out
        adjusted,changed=translate_stale_command(out,p,
            MotionVerdict('MATCHED_XY_DISPLACEMENT',tuple(self._source_delta),target))
        if not changed:return out
        adjusted=np.asarray(adjusted,float);e=np.asarray(self.api.eef(),float)
        support=p['top']-p['h'];clearance=max(p['top'],target['top'])+.04
        repeated=self._last_lateral_alignment is not None and np.linalg.norm(adjusted[:2]-self._last_lateral_alignment)<.01
        if not repeated and e[2]<clearance and np.linalg.norm(e[:2]-adjusted[:2])>.025:return out
        if not repeated and adjusted[2]<=support+.015 and e[2]>=clearance:
            try:
                with self.api.recovery(reserve=150,cap=80):
                    if self.api.move([adjusted[0],adjusted[1],e[2]],seconds=.5)>.025:return out
            except RecoveryBudgetExceeded:return out
        self._last_lateral_alignment=adjusted[:2].copy()
        self._recovery.emit('LOCKED_GRASP_TRANSLATED',original=out.tolist(),executed=adjusted.tolist(),delta_xy=self._source_delta.tolist())
        return adjusted

    def _refresh_goal(self,declared):
        self._maybe_t0_early();relation=relation_from_intent(self._instruction)
        self._goal.bind(self._pose_clean_observation,declared,relation)
        if self._goal.anchor is None:return None
        region=self._goal.observe(self._pose_observe(),int(self.api.steps()))
        if region is not None and np.linalg.norm(self._goal.delta)>.025:
            self._diagnose('PLACE',goal=region,goal_before=self._goal.initial)
        return region

    def _reanchor_command(self,xyz):
        out=np.asarray(xyz,float).copy()
        if getattr(self,'_ablation_layer','')=='l2':return out
        if self._pose_grasp_eef is None:return out
        if np.linalg.norm(out[:2]-self._pose_grasp_eef[:2])>.08:
            self._refresh_goal(out);moved=self._goal.translate(out)
            if np.linalg.norm(moved-out)>.025:
                self._recovery.emit('PROGRAM_PLACEMENT_REANCHORED',original=out.tolist(),executed=moved.tolist())
            return moved
        return out

    def _measure_hold(self):
        gap=float(self.api.gripper()['width_m'])
        if gap<=.003 or gap>=.070:
            return self._diagnose('TRANSPORT',gripper_closed_command=True,finger_gap=gap)
        verdict=self._pose_hold_feedback()
        if verdict is not None and verdict.code=='HOLD_VERIFIED':return verdict
        v=self._target.observe(self._pose_observe()[2],after_verified_transport=self._ever_held)
        if v.target is not None:
            c=v.target;e=np.asarray(self.api.eef(),float)
            if e[2]>c['top']+.04 and self._pose_grasp_eef is not None:
                supported=ObjectEvidence([c['cx'],c['cy'],c['top']-c['h']/2],
                                         [c['dx'],c['dy'],c['h']],supported=True,follows_tool=False)
                return self._diagnose('TRANSPORT',gripper_closed_command=True,finger_gap=gap,target_now=supported)
        return verdict or self._diagnose('TRANSPORT',gripper_closed_command=True,finger_gap=gap)

    def _grasp_instruction(self):
        intent=placement_intent(self._instruction)
        return 'pick up the '+intent['subject'] if intent is not None else self._instruction

    def _pose_adjust_descent(self,xyz,rotation,seconds):
        if not self._transport_phase:return xyz,rotation,seconds
        return super()._pose_adjust_descent(xyz,rotation,seconds)

    def move(self,xyz,rotation=None,seconds=2.,arm=None):
        if self._budget_left()==0:raise RecoveryFailed('native physical control budget exhausted')
        original=np.asarray(xyz,float).copy();self._last_program_move=original.copy()
        was_held=self._holding_evidence
        if self._pose_open:adjusted=self._prepare_target_command(original)
        else:
            adjusted=original.copy()
            if (self._actions_enabled and getattr(self,'_ablation_layer','')!='l2' and self._pending_lift and
                    self._source_delta is not None and self._source_program_xy is not None):
                if np.linalg.norm(adjusted[:2]-self._source_program_xy)<.025:adjusted[:2]+=self._source_delta
            if self._holding_evidence and self._actions_enabled:adjusted=self._reanchor_command(adjusted)
        eef_before=np.asarray(self.api.eef(),float).copy();native_before=int(self.api.steps())
        result=super().move(adjusted,rotation=rotation,seconds=seconds,arm=arm)
        if self._origin=='PROGRAM':
            moved=float(np.linalg.norm(np.asarray(self.api.eef())-eef_before))
            stalled=(int(self.api.steps())>native_before and float(result)>.035 and moved<.01)
            self._motion_stall_count=self._motion_stall_count+1 if stalled else 0
        if self._record_grasp and self._cycle_cmds:self._grasp_segment.append(dict(self._cycle_cmds[-1]))
        if self._close_native is not None:self._max_rise=max(self._max_rise,float(self.api.eef()[2]-self._close_native[2]))
        if not self._transport_phase:
            self._maybe_online_handoff('REPEATED_UNREACHED_NATIVE_MOTION');return result
        if self._pose_open:
            self._maybe_online_handoff('REPEATED_UNREACHED_NATIVE_MOTION');return result
        verdict=self._measure_hold();self._last_hold=verdict
        if verdict is not None and verdict.code=='HOLD_VERIFIED':
            self._holding_evidence=True;self._ever_held=True;self.state='HOLDING';self._empty_rounds=0
        fault=verdict is not None and verdict.code in self._recovery.FAULTS
        if fault and self._transport_phase and not self._recovery.active:
            self._holding_evidence=False
            if self._pending_lift and not was_held:
                self._empty_rounds+=1
                pose_grace_blocked=self._pose_active and getattr(self,'_ablation_layer','')!='l1'
                if self._empty_rounds<=1 and not pose_grace_blocked and verdict.code!='GRASP_CONTACT_LOST':
                    self._recovery.emit('PROGRAM_FIRST_REGRASP_GRACE',round=self._empty_rounds);self.state='IDLE'
                elif self._recovery.recover(verdict,resume=adjusted,rotation=rotation):
                    result=float(np.linalg.norm(np.asarray(self.api.eef())-self._recovery.resume_target))
            elif was_held and self._recovery.recover(verdict,resume=adjusted,rotation=rotation):
                result=float(np.linalg.norm(np.asarray(self.api.eef())-self._recovery.resume_target))
        self._pending_lift=False
        self._maybe_online_handoff('REPEATED_UNREACHED_NATIVE_MOTION');return result

    def _reset_transport_role(self):
        if self.api.collision_enabled:self._collision.clear('TRANSPORT_ROLE_RESET')
        self._target=TargetMemory();self._goal=GoalMemory();self._pose_anchor=None
        self._pose_shape=None;self._pose_fit_at_close=None;self._pose_active=False
        self._source_program_xy=None;self._source_delta=None;self._last_lateral_alignment=None
        self._holding_evidence=False;self._ever_held=False;self._transport_phase=True
        self._pose_grasp_eef=None;self._pose_grasp_rotation=None
        self._release_region=None;self._release_history=[]
        self._recovery.grasp=None;self._recovery.placement=None;self._empty_rounds=0
        self._recovery.emit('ARTICULATION_CYCLE_COMPLETE')

    def grip(self,width_m,arm=None):
        self._maybe_t0_early()
        if width_m<.025:
            close_eef=np.asarray(self.api.eef(),float).copy()
            close_rotation=np.asarray(self.api.tool_rotation(),float).copy()
            fit=self._pose_shape
            if fit is None and self._target.current is not None and 'points' in self._target.current:
                c=self._target.current
                fit=shape_from_points(c['points'],c['top']-c['h'])
                if fit is not None:
                    fit['blob']=c;fit['color']=np.asarray(c['colors']).mean(0)
            self._recovery.seal_grasp(self._grasp_segment,width_m,fit)
            self._finger_gap_at_close=None
            result=super().grip(width_m,arm=arm)
            if fit is not None:self._set_close_fit(fit)
            else:
                if self.api.collision_enabled:self._pose_fit_at_close=None
                self._pose_grasp_eef=np.asarray(self.api.eef(),float)
                self._pose_grasp_rotation=np.asarray(self.api.tool_rotation(),float)
            self._pose_grasp_eef=close_eef;self._pose_grasp_rotation=close_rotation
            self._recovery.grasp.close_eef=close_eef.copy()
            self._attachment_recovered=False
            self._finger_gap_at_close=float(self.api.gripper()['width_m'])
            self._record_grasp=False;self._pending_lift=True
            self._close_native=np.asarray(self.api.eef(),float);self._max_rise=0.;self._release_retry_used=False
            return result
        e=np.asarray(self.api.eef(),float)
        articulation=(self._composite and not self._transport_phase and self._close_native is not None
                      and np.linalg.norm(e[:2]-self._close_native[:2])>.06 and self._max_rise<.04)
        carried=(self._pose_grasp_eef is not None and np.linalg.norm(e[:2]-self._pose_grasp_eef[:2])>.08)
        if articulation:self._reset_transport_role();carried=False
        if carried and self._transport_phase:
            self._recovery.seal_placement(self._cycle_cmds,self._pose_grasp_eef[:2])
            declared=self._last_program_move if self._last_program_move is not None else e
            self._refresh_goal(declared);gap=float(self.api.gripper()['width_m'])
            if getattr(self,'_ablation_layer','')!='l2' and self._actions_enabled and self._recovery.placement is not None:
                if self._holding_evidence and np.linalg.norm(self._goal.delta)>.025:
                    self._recovery._retry_placement(assume_held=True,release=False)
                elif gap<=.003 and not self._holding_evidence:
                    self._recovery._retry_placement(assume_held=False,release=False)
        self._suppress_release_verify=True
        try:result=super().grip(width_m,arm=arm)
        finally:self._suppress_release_verify=False
        if carried and self._goal.current is not None:self._release_region=self._goal.current
        if carried:self._verify_release()
        self._grasp_segment=[];self._record_grasp=True;self._pending_lift=False
        return result

    def settle(self,seconds=.5):
        if self._origin=='PROGRAM' and self._record_grasp:self._grasp_segment.append({'settle':float(seconds)})
        if self._origin=='PROGRAM':self._cycle_cmds.append({'settle':float(seconds)})
        return super().settle(seconds)

    def _verify_release(self,allow_retry=True):
        if self._suppress_release_verify:return
        super()._verify_release();verdict=self._last_release
        identified=False
        if verdict is not None and verdict.code=='PLACED_OUTSIDE_REGION':
            identified=self._target.observe(self._pose_observe()[2],after_verified_transport=self._ever_held).target is not None
        if (getattr(self,'_ablation_layer','')!='l2' and allow_retry and identified and not self._recovery.active and not self._release_retry_used
                and verdict is not None and verdict.code in ('PLACED_OUTSIDE_REGION','RELEASE_NOT_COMPLETED')):
            self._release_retry_used=True;self._recovery._retry_placement(assume_held=self._holding_evidence)

    def _maybe_online_handoff(self,trigger):
        if not getattr(self,'_actions_enabled',True):return
        if getattr(self,'_ablation_layer',''):return
        fault=getattr(self._last_hold,'code',None)
        release=getattr(self._last_release,'code',None)
        if not handoff_required(enabled=os.environ.get('GD_LLM_FINAL_ENABLED','0')=='1',
                already_called=getattr(self,'_llm_final_called',False),
                physical_stopped=self.api.physical_stopped,remaining=self._budget_left(),
                verified_hold=self._holding_evidence,fault_code=fault,
                release_code=release,attempts=self._recovery.attempts,
                stalled_moves=self._motion_stall_count,
                recovery_boundary=trigger!='REPEATED_UNREACHED_NATIVE_MOTION'):return
        self._online_handoff_reason=trigger
        self._recovery.emit('ONLINE_RECOVERY_HANDOFF',trigger=trigger,remaining=self._budget_left(),
                            fault=fault,release=release,attempts=self._recovery.attempts,
                            consecutive_stalled_moves=self._motion_stall_count)
        raise OnlineRecoveryHandoff('unresolved recovery; preserve remaining online-planning budget')

    def final_check(self,force=True):
        if self.api.physical_stopped:return
        try:
            if self._budget_left()>0 and self._online_handoff_reason is None and self._release_region is not None:self._verify_release()
            if (getattr(self,'_ablation_layer','')!='l2' and self._budget_left()>0 and self._online_handoff_reason is None and not self._holding_evidence and self._recovery.placement is not None
                    and self._target.anchor is not None and not self._release_retry_used):
                gap=float(self.api.gripper()['width_m'])
                if self._last_hold is not None and self._last_hold.code in self._recovery.FAULTS and gap<=.003:
                    self._release_retry_used=True;self._recovery._retry_placement()
        except OnlineRecoveryHandoff:
            pass
        if getattr(self,'_ablation_layer','') or not getattr(self,'_actions_enabled',True):return
        try:
            from llm_fallback import final_llm_fallback
            final_llm_fallback(self)
        except Exception as _e:
            self._log("[gd] LLM_FINAL hook failed %r" % (_e,))


def wrap(api,log=None):return Guardian(api,log or api.log)
