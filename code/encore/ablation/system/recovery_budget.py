from contextlib import contextmanager
import json
import numpy as np
from target_matching import primitive_upper_steps
from budget_config import budget_settings,physical_budget_snapshot


class RecoveryFailed(Exception):
    pass


class RecoveryBudgetExceeded(RecoveryFailed):
    pass


class BudgetApi:
    def __init__(self,api,horizon,log=None,extra_horizon=0):
        self.api=api
        settings=budget_settings(horizon,extra_horizon)
        self.native_horizon=settings['native_horizon']
        self.llm_extra_steps=settings['llm_extra_steps']
        self.total_horizon=settings['total_horizon']
        self.log=log or getattr(api,'log',lambda msg:None)
        self.horizon=self.native_horizon
        self.phase='native'
        self.phase_start_step=None
        self.ceiling=None;self.closed_command=False;self.physical_stopped=False
    def __getattr__(self,name):return getattr(self.api,name)
    def active_horizon(self):
        return self.total_horizon if self.phase=='llm' else self.native_horizon
    def remaining(self):return max(0,self.active_horizon()-int(self.api.steps()))
    def available_steps(self):
        ceiling=self.active_horizon() if self.ceiling is None else min(self.active_horizon(),self.ceiling)
        return max(0,ceiling-int(self.api.steps()))
    def native_remaining(self):return max(0,self.native_horizon-int(self.api.steps()))
    def budget_snapshot(self):
        return physical_budget_snapshot(self.native_horizon,self.llm_extra_steps,
                                        self.phase_start_step,int(self.api.steps()))
    def enter_llm_phase(self):
        if self.phase=='llm':return self.budget_snapshot()
        if self.physical_stopped:raise RecoveryFailed('physical stream stopped before LLM handoff')
        if self.ceiling is not None:raise RecoveryFailed('LLM handoff requires the native recovery context to exit')
        now=int(self.api.steps())
        rpc=getattr(self.api,'_call',None)
        if callable(rpc):
            reply,_=rpc('agent_enter_llm')
            server=reply['physical_budget']
            if (server['native_horizon']!=self.native_horizon or
                    server['total_horizon']!=self.total_horizon or server['physical_steps']!=now):
                raise RecoveryFailed('client and coordinator physical budgets disagree')
        self.phase='llm';self.phase_start_step=now;self.horizon=self.total_horizon
        snapshot=self.budget_snapshot()
        self.log('[recovery] '+json.dumps(dict(code='LLM_PHASE_ENTERED',**snapshot)))
        return snapshot
    def _check(self,op,seconds=0.,reserve=0):
        n=int(self.api.steps())
        active_horizon=self.active_horizon()
        if n>=active_horizon or self.physical_stopped:
            raise RecoveryFailed('native physical stream stopped or budget exhausted')
        required=primitive_upper_steps(op,seconds)+max(0,int(reserve))
        ceiling=active_horizon if self.ceiling is None else min(active_horizon,self.ceiling)
        if n+required>ceiling:
            self.log('[recovery] '+json.dumps(dict(code='RECOVERY_BUDGET_RESERVED',operation=op,
                      consumed=n,remaining=ceiling-n,required_steps=required,
                      action_upper_steps=primitive_upper_steps(op,seconds),completion_reserve_steps=max(0,int(reserve)),
                      ceiling=ceiling,budget_phase=self.phase,
                      native_horizon=self.native_horizon,llm_budget=self.llm_extra_steps,
                      total_horizon=self.total_horizon)))
            raise RecoveryBudgetExceeded('primitive plus remaining completion stages exceed available physical steps')
    @contextmanager
    def recovery(self,reserve=150,cap=400):
        old=self.ceiling
        ceiling=min(self.active_horizon()-int(reserve),int(self.api.steps())+int(cap))
        self.ceiling=min(old,ceiling) if old is not None else ceiling
        try:yield
        finally:self.ceiling=old
    def move(self,xyz,rotation=None,seconds=2.,arm=None):
        self._check('move',seconds)
        start=int(self.api.steps())
        result=self.api.move(xyz,rotation=rotation,seconds=seconds,arm=arm)
        if int(self.api.steps())==start and float(result)>.035:
            self.physical_stopped=True
            self.log('[diagnostic] '+json.dumps(dict(code='ENVIRONMENT_NOT_ADVANCING',
                     action='STOP',evidence=dict(residual_m=float(result),native_steps_advanced=0))))
            raise RecoveryFailed('motion produced no physical step; offline evaluator owns terminal reason')
        return result
    def grip(self,width_m,arm=None):
        self._check('grip');self.closed_command=width_m<.025
        return self.api.grip(width_m,arm=arm)
    def move_checked(self,xyz,rotation=None,seconds=.6,arm=None,control=None):
        self._check('move',seconds)
        rpc=getattr(self.api,'_call',None)
        if not callable(rpc):
            return dict(residual=self.move(xyz,rotation,seconds,arm),status='LEGACY_ADAPTER')
        reply,_=rpc('agent_checked_move',xyz=np.asarray(xyz).tolist(),
                    rotation=None if rotation is None else np.asarray(rotation).tolist(),
                    seconds=float(seconds),arm=arm or 'arm',control=control or {})
        report=reply['motion']
        if report['status']=='STREAM_NOT_ADVANCING':
            self.physical_stopped=True
            raise RecoveryFailed('checked motion stream did not advance; evaluator owns terminal reason')
        return report
    def settle(self,seconds=.5):
        self._check('settle',seconds);return self.api.settle(seconds)
    def graspvla_bounded(self,text,hint_xyz=None,max_native_steps=260):
        now=int(self.api.steps())
        end=min(self.horizon-150,self.ceiling if self.ceiling is not None else self.horizon-150)
        limit=min(int(max_native_steps),end-now)
        if limit<120:raise RecoveryBudgetExceeded('insufficient bounded model-grasp budget')
        reply,_=self.api._call('graspvla',text=text,hint_xyz=hint_xyz,max_native_steps=limit)
        self.log('[recovery] '+json.dumps(dict(code='BOUNDED_MODEL_GRASP_RETURNED',
                  requested_limit=limit,consumed=int(self.api.steps())-now,
                  reported_held=bool(reply.get('held')),budget_exhausted=reply.get('budget_exhausted',False))))
        return reply
