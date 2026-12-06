
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np


SCHEMA='bridge-exploratory-halfway-v1'


def digest_scene(scene):
    payload=dict(scene)
    payload.pop('sha256',None)
    return hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()


class HalfwayInjector:
    def __init__(self,robot,out,scenario,event):
        from collision_guardian.vendor.encore.tools.floating_board_scenarios import GeometryValidator
        from collision_guardian.vendor.encore.tools.task_preserving_injection import physical_model_signature
        if (scenario.get('schema')!=SCHEMA or scenario.get('status')!='EXPLORATORY_READY'
                or scenario.get('sha256')!=digest_scene(scenario)):
            raise ValueError('INVALID_UNCERTIFIED_HALFWAY_SCENE')
        self.robot,self.out,self.scenario,self.event=robot,Path(out),scenario,event
        initial=json.loads((self.out/'initial_pair.json').read_text())
        if initial['fingerprint']!=scenario['initial_fingerprint']:
            raise ValueError('HALFWAY_INITIAL_STATE_MISMATCH')
        self.validator=GeometryValidator(robot)
        self.validator.resize(scenario['board_size_m'])
        if physical_model_signature(self.validator.sim.model)!=scenario['physical_model_sha256']:
            raise ValueError('HALFWAY_PHYSICAL_MODEL_MISMATCH')
        self.status='ARMED'
        self.reason=None
        self.placed=False
        self.insertion_step=self.first_contact_step=None
        self.actual_center=None
        self.event('INJECTOR_ARMED',scenario_sha256=scenario['sha256'],
                   planned_command=scenario['reference']['command_id'],
                   planned_offset=scenario['reference']['command_step'],task_certified=False)

    def _fail(self,reason,**fields):
        from collision_guardian.vendor.encore.tools.floating_board_scenarios import PARK
        self.validator.pin(PARK,[1.,0.,0.,0.])
        self.status='INJECTION_FAILED'
        self.reason=reason
        self.event('INJECTION_FAILED',reason=reason,**fields)

    def before_step(self,current):
        if self.status!='ARMED' or current is None:
            return
        ctx=current['context']
        ref=self.scenario['reference']
        if ctx['command_id']<ref['command_id']:
            return
        if ctx['command_id']>ref['command_id']:
            self._fail('HALFWAY_COMMAND_MISSED')
            return
        if current['offset']<ref['command_step']:
            return
        p=np.asarray(self.robot.get_cartesian('arm'),float)
        if np.linalg.norm(p-np.asarray(ref['eef'],float))>.05:
            if current['offset']<=ref['command_step']+6:
                return
            self._fail('HALFWAY_REFERENCE_DIVERGED',command_step=current['offset'])
            return
        if not np.allclose(ctx['goal'],ref['goal'],atol=.01):
            self._fail('HALFWAY_COMMAND_GOAL_CHANGED')
            return
        center=np.asarray(self.scenario['center'],float)
        normal=np.asarray(self.scenario['normal'],float)
        direction=np.asarray(ctx['direction'],float)
        if direction.shape!=(3,) or np.linalg.norm(direction)<1e-8 or (
                float(normal@direction/np.linalg.norm(direction))<.42):
            self._fail('HALFWAY_DIRECTION_CHANGED')
            return
        size=np.asarray(self.scenario['board_size_m'],float)
        required=(self.validator.tool_ahead(p,normal,ref.get('carried_bodies',[]))
                  -.012/2+size[1]/2)
        ahead=float((center-p)@normal)
        if ahead<required:
            self._fail('HALFWAY_FORWARD_CLEARANCE',ahead_m=ahead,required_m=required)
            return
        self.validator.pin(center,self.scenario['quat_wxyz'])
        overlaps=self.validator.overlaps()
        if overlaps or not self.validator.check_center(center):
            self._fail('HALFWAY_OVERLAP_OR_BOUNDARY',overlaps=overlaps)
            return
        goal_hits=self.validator.goal_overlaps(ctx['goal'],p,ref.get('carried_bodies',[]),ctx['rotation'])
        if goal_hits:
            self._fail('HALFWAY_GOAL_VOLUME_BLOCKED',overlaps=goal_hits)
            return
        self.status='ACTIVATED'
        self.placed=True
        self.insertion_step=int(self.robot.sim_steps)
        self.actual_center=center.tolist()
        self.event('BOARD_INSERTED',center=self.actual_center,normal=self.scenario['normal'],
                   quat_wxyz=self.scenario['quat_wxyz'],board_size_m=self.scenario['board_size_m'],
                   command_id=ctx['command_id'],command_step=current['offset'],
                   interception_fraction=ref['intercept_fraction'],
                   activation_fraction=ref['activation_fraction'],
                   affects_next_control_step=self.robot.sim_steps+1,task_certified=False)

    def summary(self):
        return dict(status=self.status,reason=self.reason,placed=self.placed,
                    insertion_step=self.insertion_step,first_contact_step=self.first_contact_step,
                    center=self.actual_center,board_size_m=self.scenario['board_size_m'],
                    task_certified=False,exploratory=True,scenario_sha256=self.scenario['sha256'])
