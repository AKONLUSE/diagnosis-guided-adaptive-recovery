
from functools import wraps
from math import isfinite
import numpy as np

POSITION_TOLERANCE = .012  
MIN_TOOL_LIFT = .04
MIN_OBJECT_LIFT = .025
FOLLOW_TOLERANCE = .04
ORIGINALS = {}


def point(value):
    try:
        array = np.asarray(value, float)
        return array if array.shape == (3,) and np.isfinite(array).all() else None
    except (TypeError, ValueError):
        return None


def _observed(evidence):
    return (evidence is not None and getattr(evidence, 'observed', True)
            and point(getattr(evidence, 'center', None)) is not None)


def checked_move(guardian, xyz, gripper, phase, **kwargs):
    target = point(xyz)
    if target is None or guardian.terminated():
        guardian._log('RECOVERY_MOTION_RESULT', phase=phase, success=False,
                      reason='INVALID_TARGET_OR_NATIVE_STOP')
        return False
    report = guardian.prim.move_to(target.tolist(), gripper=gripper, **kwargs)
    actual = point(guardian.eef())
    residual = float(np.linalg.norm(target-actual)) if actual is not None else None
    reported = report.get('final_dist_m') if isinstance(report, dict) else None
    try:
        reported_ok = reported is None or (isfinite(float(reported))
                      and float(reported) <= POSITION_TOLERANCE)
    except (TypeError, ValueError):
        reported_ok = False
    ok = (not guardian.terminated() and residual is not None
          and residual <= POSITION_TOLERANCE and reported_ok)
    guardian._log('RECOVERY_MOTION_RESULT', phase=phase, success=bool(ok),
                  target=target.tolist(), measured_eef=None if actual is None else actual.tolist(),
                  residual_m=residual, reported_residual_m=reported,
                  reason='ARRIVED' if ok else 'MOTION_NOT_REACHED_OR_STOP')
    return bool(ok)


def resume(self, target_xyz):
    if target_xyz is None or self.terminated():
        return False
    ok = checked_move(self, target_xyz, 1., 'resume')
    if ok and getattr(self, '_local_hold_context', None) is not None:
        from guardian_runtime.local_target import reobserve_transport
        reobserve_transport(self)
    target = point(target_xyz)
    actual = point(self.eef())
    residual = float(np.linalg.norm(target-actual)) if target is not None and actual is not None else None
    self._log('RESUME_MOVE', target=None if target is None else target.tolist(),
              residual=residual, success=ok)
    return ok


def geometry_grasp(self):
    
    from guardian_runtime.local_target import MIN_SUPPORT_CLEARANCE, observe_hold, refresh_transport_reference

    self.hold_verified = False
    fit = getattr(self,'_geometry_source_fit',None)
    if self.terminated() or fit is None:
        self._log('GEOMETRY_GRASP_RESULT',success=False,reason='LOCKED_TARGET_UNOBSERVABLE')
        return False
    check = observe_hold(self,fit,None,None,lifting=False)
    if not check['verified']:
        self._log('GEOMETRY_GRASP_RESULT',success=False,reason='LOCKED_TARGET_UNOBSERVABLE')
        return False
    offset = float(getattr(self.prim, 'offset', 0.))
    center = point(check['center']) + [0., 0., offset]
    support = fit['support'] + offset
    top = fit['top'] + offset
    hover = top + .10
    grasp_z = max(support + MIN_SUPPORT_CLEARANCE, support + .40*(top-support))
    self._log('GEOMETRY_GRASP_BEGIN', center=center.tolist(), source='LOCKED_TARGET',
              support_z=support, grasp_z=grasp_z)
    self.prim.set_gripper(gripper=-1.,steps=4)
    eef = point(self.eef())
    if eef is None:
        return False

    def move(xyz, grip, phase):
        ok = checked_move(self, xyz, grip, phase)
        if not ok:
            self._log('GEOMETRY_GRASP_RESULT',success=False,reason=phase.upper()+'_NOT_REACHED_OR_STOP')
        return ok

    if not move([eef[0],eef[1],max(eef[2],hover)],-1.,'clearance'):
        return False
    if not move([center[0],center[1],hover],-1.,'hover'):
        return False
    if not move([center[0],center[1],grasp_z],-1.,'descent'):
        return False
    close = observe_hold(self,fit,None,None,lifting=False)
    if not close['verified']:
        self._log('GEOMETRY_GRASP_RESULT',success=False,reason='LOCKED_PRE_CLOSE_TARGET_UNOBSERVABLE')
        return False
    self.prim.set_gripper(gripper=1.,steps=8)
    if not move([center[0],center[1],grasp_z+.10],1.,'lift'):
        return False
    report=observe_hold(self,fit,close['tool'],close['rotation'],lifting=True)
    self.hold_verified=bool(report['verified'])
    if self.hold_verified:
        self.pick_fail_streak=0
        refresh_transport_reference(self,fit,close['rotation'],close['native_step'],report)
    self._log('GEOMETRY_GRASP_RESULT',success=self.hold_verified,gap=self.gap(),
              reason=report['reason'],object_lift_m=report.get('object_lift_m'),
              following_error_m=report.get('following_error_m'))
    return self.hold_verified


def lift_evidence(self,before,tool_before,after,tool_after,following_tolerance=FOLLOW_TOLERANCE):
    gap = self.gap()
    metrics = {}
    reason = 'POST_LIFT_TARGET_UNOBSERVABLE'
    ok = False
    if _observed(after) and tool_after is not None:
        delta_object = point(after.center)-point(before.center)
        delta_tool = tool_after-tool_before
        mismatch = float(np.linalg.norm(delta_object-delta_tool))
        metrics = dict(object_lift_m=float(delta_object[2]),tool_lift_m=float(delta_tool[2]),
                       following_error_m=mismatch)
        try:
            gap_ok = (gap is not None and isfinite(float(gap))
                      and self.limits.finger_empty < float(gap) < self.limits.finger_open)
        except (TypeError, ValueError):
            gap_ok = False
        ok = bool(gap_ok and delta_tool[2] >= MIN_TOOL_LIFT
                  and delta_object[2] >= MIN_OBJECT_LIFT and mismatch <= following_tolerance
                  and getattr(after, 'follows_tool', None) is True
                  and getattr(after, 'supported', None) is False)
        reason = 'OBSERVED_LIFT_VERIFIED' if ok else 'ATTACHMENT_NOT_VERIFIED'
    return ok,reason,metrics


def replay_plan(self):
    steps = [step for step,prompt in getattr(self,'_original_pick_records',[])
             if prompt==self.pick_prompt]
    if not steps:
        return dict(reason='NO_ORIGINAL_PICK_CLIP')
    try:
        return self.prim.env._client.call('env.terminal_agent',
            kwargs=dict(op='local_grasp_replay',query=self._seg_prompt(),pick_end_steps=steps),
            timeout_s=90)['data']
    except (RuntimeError, ValueError, OSError) as exc:
        self._log('GRASP_REPLAY_OBSERVATION_ERROR',reason=str(exc)[:200])
        return dict(reason='REPLAY_OBSERVATION_UNAVAILABLE')


def geometry_observation(guardian):
    try:
        return guardian.prim.env._client.call('env.terminal_agent',
            kwargs=dict(op='local_geometry_target'), timeout_s=90)['data']
    except (RuntimeError, ValueError, OSError):
        return dict(reason='GEOMETRY_OBSERVATION_UNAVAILABLE')


def may_restart_grasp(guardian):
    gap=guardian.gap()
    if gap is not None and np.isfinite(gap) and gap<=guardian.limits.finger_empty:
        return True
    try:
        info=guardian.prim.env._client.call('env.terminal_agent',
            kwargs=dict(op='public'),timeout_s=30)['data']
    except (RuntimeError,ValueError,OSError):
        return False
    return info.get('closed_command') is False


def observe_initial_hold(guardian,step):
    from guardian_runtime.local_target import refresh_transport_reference
    try:
        report=guardian.prim.env._client.call('env.terminal_agent',
            kwargs=dict(op='local_initial_hold',pick_end_step=step),timeout_s=80)['data']
    except (RuntimeError,ValueError,OSError):
        return False
    if not report.get('verified'):
        guardian._log('INITIAL_HOLD_UNCONFIRMED', native_step=step, reason=report.get('reason'),
                      observation_steps=report.get('hold_observation_steps', []))
        return False
    guardian._locked_reference=report['target_reference']
    refresh_transport_reference(guardian,report['fit'],report.get('fit_rotation',report['close_rotation']),
                                report['close_step'],report)
    guardian.hold_verified=True
    guardian.pick_fail_streak=0
    guardian._log('INITIAL_HOLD_VERIFIED_BY_POSE', native_step=step, reason=report['reason'],
                  camera=report.get('camera'), witness_step=report.get('witness_step'),
                  following_error_m=report['following_error_m'],
                  binding=report.get('binding'))
    guardian._log('DIAGNOSIS', point='after_pick_pose_hold', diag='HOLD_VERIFIED',
                  gap=guardian.gap(), following_error_m=report['following_error_m'])
    return True


def regrasp(self, reason, max_regrasps):
    from guardian_runtime.grasp_replay import after_close_failure

    if self.terminated():
        return False
    if self.regrasps >= max_regrasps:
        self._log('REGRASP_BUDGET_EXHAUSTED',regrasps=self.regrasps,reason=reason)
        self._log('LOCAL_REGRASP_CHAIN_EXHAUSTED',reason=reason)
        return False
    if not may_restart_grasp(self):
        self._log('LOCAL_GRASP_RESTART_BLOCKED',reason='HOLD_UNCONFIRMED_KEEP_GRIP')
        self._log('LOCAL_REGRASP_CHAIN_EXHAUSTED',reason=reason)
        return False
    self.hold_verified = False
    plan = replay_plan(self)
    if plan.get('target_reference') is not None:
        self._locked_reference=plan['target_reference']
    outcome = plan.get('reason')
    if 'path' in plan:
        self.regrasps += 1
        self._log('REGRASP_BEGIN',attempt=self.regrasps,reason=reason,strategy='template_replay',
                  close_step=plan['close_step'],delta=plan['delta'],binding=plan.get('binding'))
        try:
            outcome = execute_replay(self,plan)
        except (RuntimeError, ValueError, OSError) as exc:
            self._log('GRASP_REPLAY_ACTION_ERROR',reason=str(exc)[:200])
            outcome = after_close_failure(self,'REPLAY_ACTION_ERROR')
        self._log('GRASP_REPLAY_RESULT',success=outcome=='VERIFIED',reason=outcome)
        if outcome=='VERIFIED':
            return True
    else:
        self._log('GRASP_REPLAY_SKIPPED',reason=plan['reason'],binding=plan.get('binding'))
    if (not self.terminated() and self.regrasps < max_regrasps
            and outcome not in ('POSSIBLE_CURRENT_HOLD','REPLAY_HOLD_UNCERTAIN',
                                'CURRENT_MULTIPLE_PLAUSIBLE_TARGETS') and may_restart_grasp(self)):
        observed = plan
        if observed.get('target_fit') is None or observed.get('native_step') != self._steps():
            observed = geometry_observation(self)
        if (observed.get('target_fit') is not None and observed.get('native_step') == self._steps()
                and not self.terminated() and may_restart_grasp(self)):
            self.regrasps += 1
            self._log('REGRASP_BEGIN',attempt=self.regrasps,reason=reason,strategy='geometry_scripted',
                      binding=observed.get('binding'))
            if observed.get('target_reference') is not None:
                self._locked_reference=observed['target_reference']
            self._geometry_source_fit=observed['target_fit']
            try:
                if self._geometry_grasp():
                    return True
            except (RuntimeError,ValueError,OSError) as exc:
                self._log('GEOMETRY_GRASP_RESULT',success=False,reason='OBSERVATION_OR_ACTION_ERROR',
                          detail=str(exc)[:200])
            finally:
                self._geometry_source_fit=None
        else:
            self._log('GEOMETRY_GRASP_SKIPPED',reason=observed.get('reason','STALE_OR_UNSAFE_SOURCE'))
    self._log('LOCAL_REGRASP_CHAIN_EXHAUSTED',reason=reason)
    return False


def execute_replay(guardian, plan):
    from guardian_avoidance_rpent import manager_for
    from guardian_runtime.grasp_replay import execute

    manager = manager_for(guardian.prim)
    
    
    original = guardian.__dict__.get('_seg_prompt')
    guardian._seg_prompt=lambda:plan['observation_query']
    try:
        with manager.budget():
            return execute(guardian,plan,manager=manager)
    finally:
        if original is None:
            del guardian._seg_prompt
        else:
            guardian._seg_prompt=original


def install():
    if ORIGINALS:
        return
    import guardian_avoidance_rpent as entry
    legacy = entry.legacy_module()
    guardian = legacy.Guardian
    original_after_pick = guardian.after_pick
    original_deadzone = guardian._deadzone_check
    ORIGINALS.update(guardian=guardian,resume=guardian._resume,geometry=guardian._geometry_grasp,
                     regrasp=guardian._regrasp,after_pick=original_after_pick,deadzone=original_deadzone)

    @wraps(original_after_pick)
    def after_pick(self,result,toolname):
        if toolname=='pi0_pick' and isinstance(result,dict):
            self._local_hold_context=None
            self._locked_reference=None
            self.pick_prompt=result.get('instruction') or self.pick_prompt
            step=self._steps()
            recent=getattr(self,'_original_pick_records',[])
            self._original_pick_records=[(step,self.pick_prompt),*recent[:3]]
            if observe_initial_hold(self,step):
                return
        return original_after_pick(self,result,toolname)

    @wraps(original_deadzone)
    def deadzone(self,target_xyz):
        from guardian_runtime.local_target import reobserve_transport
        if reobserve_transport(self):
            return
        
        
        self._seg_target()
        self._log('DIAGNOSIS',point='after_move_reobserve',diag='HOLD_UNOBSERVABLE',gap=self.gap())

    def recover(self,reason,prefer_geometry=False):
        return regrasp(self,reason,legacy.MAX_REGRASPS)

    guardian._resume = resume
    guardian._geometry_grasp = geometry_grasp
    guardian._regrasp = recover
    guardian.after_pick = after_pick
    guardian._deadzone_check = deadzone


def uninstall():
    if not ORIGINALS:
        return
    ORIGINALS['guardian']._resume = ORIGINALS['resume']
    ORIGINALS['guardian']._geometry_grasp = ORIGINALS['geometry']
    ORIGINALS['guardian']._regrasp = ORIGINALS['regrasp']
    ORIGINALS['guardian'].after_pick = ORIGINALS['after_pick']
    ORIGINALS['guardian']._deadzone_check = ORIGINALS['deadzone']
    ORIGINALS.clear()
