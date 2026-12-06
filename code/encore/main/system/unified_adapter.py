import os
import json
import numpy as np
import sensor_frontend as diag
from diagnostic_core import Context, ObjectEvidence, GenericDiagnoser
from pose_support import PoseSupport
from generic_release import relation_from_intent, observed_region


class RecoveryFailed(Exception):
    pass


class BudgetApi:
    def __init__(self,api,horizon):
        self.api=api
        self.horizon=horizon
    def __getattr__(self,name): return getattr(self.api,name)
    def _check(self):
        if int(self.api.steps())>=self.horizon:
            raise RecoveryFailed("physical control budget exhausted")
    def move(self,xyz,**kwargs):
        self._check()
        before=int(self.api.steps())
        result=self.api.move(xyz,**kwargs)
        if int(self.api.steps())==before and result>.035:
            d=GenericDiagnoser().diagnose(Context(before,self.horizon,"TRANSPORT",
                movement_attempted=True,native_steps_advanced=0,
                desired_xyz=np.asarray(xyz,float).tolist(),
                achieved_xyz=np.asarray(self.api.eef(),float).tolist()))
            self.api.log("[diagnostic] "+json.dumps(d.as_dict()))
            raise RecoveryFailed("physical stream stopped; terminal reason belongs to offline evaluator")
        return result
    def grip(self,*args,**kwargs):
        self._check()
        return self.api.grip(*args,**kwargs)
    def settle(self,*args,**kwargs):
        self._check()
        return self.api.settle(*args,**kwargs)


class Guardian(PoseSupport):
    def __init__(self,api,log):
        self.HORIZON=int(os.environ.get("GD_HORIZON","1000"))
        self._actions_enabled=os.environ.get("GD_GENERIC_ACTIONS","1")=="1"
        self.api=BudgetApi(api,self.HORIZON)
        self._log=log
        self._instruction=str(api.instruction())
        self._origin="PROGRAM"
        self.state="IDLE"
        self._t0_early=None
        self._t0_clusters=None
        self._holding_evidence=False
        self._ever_held=False
        self._cycle_cmds=[]
        self._bound=None
        self.sig=None
        self.recoveries=0
        self._release_region=None
        self._release_history=[]
        self._pose_init()
        self._log("[diagnostic-adapter] independent generic v1; no legacy Guardian inheritance")

    def __getattr__(self,name): return getattr(self.api,name)

    def _budget_left(self): return max(0,self.HORIZON-int(self.api.steps()))

    def _maybe_t0_early(self):
        if self._t0_early is None:
            _,self._t0_early=diag.clusters(self.api,"generic-t0")
            self._t0_clusters=self._t0_early

    def move(self,xyz,rotation=None,seconds=2.,arm=None):
        if self._budget_left()==0:
            self._diagnose("TRANSPORT")
            raise RecoveryFailed("physical control budget exhausted")
        xyz,rotation,seconds=self._pose_adjust_descent(xyz,rotation,seconds)
        self._cycle_cmds.append(dict(xyz=np.asarray(xyz,float).tolist(),rotation=rotation,seconds=seconds))
        before=np.asarray(self.api.eef(),float)
        step=int(self.api.steps())
        result=self.api.move(xyz,rotation=rotation,seconds=seconds,arm=arm)
        achieved=np.asarray(self.api.eef(),float)
        self._diagnose("GRASP" if self._pose_open else "TRANSPORT",
            movement_attempted=True,native_steps_advanced=int(self.api.steps())-step,
            desired_xyz=np.asarray(xyz,float).tolist(),achieved_xyz=achieved.tolist(),
            tool_motion=float(np.linalg.norm(achieved-before)))
        if not self._pose_open and self._pose_fit_at_close is not None:
            verdict=self._pose_hold_feedback()
            if verdict and verdict.code=="HOLD_VERIFIED":
                self._holding_evidence=True
                self._ever_held=True
                self.state="HOLDING"
        if self._release_region is not None:
            self._verify_release()
        return result

    def grip(self,width_m,arm=None):
        if width_m<.025:
            self._cycle_cmds=[]
            self._pose_released=False
            self._release_region=None
            self._holding_evidence=False
            fit=self._pose_shape
            if fit is not None:
                self._pose_fit_at_close=fit
                self._pose_grasp_eef=np.asarray(self.api.eef(),float)
                self._pose_grasp_rotation=np.asarray(self.api.tool_rotation(),float)
                b=fit["blob"]
                self._bound=dict(blue=b["blue"],h=b["h"],foot=max(b["dx"],b["dy"]))
            result=self.api.grip(width_m,arm=arm)
            self._pose_open=False
            self.state="GRASPING"
            self._diagnose("TRANSPORT",gripper_closed_command=True,
                finger_gap=float(self.api.gripper()["width_m"]))
            return result
        carried=(self._pose_grasp_eef is not None and
            np.linalg.norm(np.asarray(self.api.eef())[:2]-self._pose_grasp_eef[:2])>.08)
        if carried:
            if self._actions_enabled:
                self._pose_before_open()
            relation=relation_from_intent(self._instruction)
            if relation is not None:
                command=next((c["xyz"] for c in reversed(self._cycle_cmds) if "xyz" in c),self.api.eef())
                self._release_region=observed_region(self._pose_clean_observation,np.asarray(command)[:2],relation)
                self._release_history=[]
        result=self.api.grip(width_m,arm=arm)
        self._pose_open=True
        self._holding_evidence=False
        self.state="IDLE"
        if carried:
            self._verify_release()
        return result

    def settle(self,seconds=.5):
        result=self.api.settle(seconds)
        if self._release_region is not None:
            self._verify_release()
        return result

    def _verify_release(self):
        region=self._release_region
        if region is None:
            return
        fit=self._pose_fit_at_close
        obj=None
        detached=None
        if fit is not None:
            _,_,_,arrays=self._pose_observe()
            rgb,valid,x,y,z=arrays
            size=np.asarray(region.size)
            radius=max(.12,float(np.max(size)))
            color=np.asarray(fit.get("color",[0,0,0]),float)
            mask=(valid & (np.hypot(x-region.center[0],y-region.center[1])<radius)
                  & (z>fit["support"]+.005) & (z<region.surface_z+.25)
                  & (np.linalg.norm(np.asarray(rgb,float)-color,axis=-1)<65.))
            if int(mask.sum())>=120:
                pts=np.column_stack((x[mask],y[mask],z[mask]))
                lo,hi=np.quantile(pts,[.02,.98],axis=0)
                if np.max(hi[:2]-lo[:2])<.22:
                    center=(lo+hi)/2
                    now=int(self.api.steps())
                    stable=None
                    if self._release_history:
                        old_step,old_center,old_tool=self._release_history[-1]
                        if now-old_step>=2:
                            stable=bool(np.linalg.norm(center-old_center)<.003)
                            tool=np.asarray(self.api.eef(),float)
                            hand_delta=tool-old_tool
                            object_delta=center-old_center
                            if np.linalg.norm(hand_delta)>.025:
                                if np.linalg.norm(object_delta-hand_delta)<.025:
                                    detached=False
                                elif np.linalg.norm(object_delta)<.008:
                                    detached=True
                    tool=np.asarray(self.api.eef(),float)
                    if np.linalg.norm(tool-center)>.12 and detached is None:
                        detached=True
                    self._release_history.append((now,center,tool))
                    obj=ObjectEvidence(center.tolist(),(hi-lo).tolist(),confidence=.7,supported=stable,
                                       follows_tool=False if detached else (True if detached is False else None))
        self._diagnose("VERIFY",goal=region,target_now=obj,released=True,release_verified=detached)

    def final_check(self,force=True):
        if self._release_region is not None:
            self._verify_release()
        elif self._budget_left()==0:
            self._diagnose("VERIFY")


def wrap(api,log=None): return Guardian(api,log or api.log)
