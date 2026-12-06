
from __future__ import annotations
import numpy as np
from .object_trajectory import BOARD_SIZE, BOARD_SCHEMA, seal, state_row, pose_error


class ObjectBoardInjector:
    strict=False
    def __init__(self, robot, out, scenario, event):
        from .vendor.encore.tools.floating_board_scenarios import GeometryValidator
        from .vendor.encore.tools.task_preserving_injection import physical_model_signature
        from .common import read_json, digest
        from .transport_board_v3 import SCHEMA as V3_SCHEMA, SIZES
        is_v3=scenario.get('schema')==V3_SCHEMA
        if scenario.get('schema') not in (BOARD_SCHEMA,V3_SCHEMA) or scenario.get('sha256') != seal(scenario):
            raise ValueError('INVALID_OBJECT_BOARD_SCENE')
        if (not is_v3 and scenario['board_size_m'] != BOARD_SIZE) or (is_v3 and scenario['board_size_m'] not in SIZES):
            raise ValueError('OBJECT_BOARD_SIZE_MUST_BE_FIXED')
        for name in ('program','config','snapshot'):
            if digest(scenario['source'][name]) != scenario['source'][name+'_sha256']:
                raise ValueError('OBJECT_REFERENCE_CHANGED:'+name)
        if is_v3 and digest(scenario['derived_reference'])!=scenario['derived_reference_sha256']:
            raise ValueError('DERIVED_REFERENCE_CHANGED')
        self.robot,self.scenario,self.event=robot,scenario,event
        expected=read_json(scenario['source']['snapshot'])['fingerprint']
        if read_json(out/'initial_pair.json')['fingerprint']!=expected:
            raise ValueError('OBJECT_BOARD_INITIAL_STATE_MISMATCH')
        self.validator=GeometryValidator(robot);self.validator.resize(scenario['board_size_m'])
        if physical_model_signature(self.validator.sim.model)!=scenario['physical_model_sha256']:
            raise ValueError('OBJECT_BOARD_PHYSICAL_MODEL_MISMATCH')
        self.status='ARMED';self.reason=None;self.placed=False
        self.insertion_step=self.first_contact_step=None
        self.audit=None
        self.state_trigger=None
        self.trigger_decision=None
        self.geometry_rejections=0
        self.candidate_rejections={}
        self.selected_candidate=None
        self.activation_boundary_attempts=0
        self.insertion_clearance_min_m=None
        self.trigger_state=None
        if scenario.get('activation_policy') is not None:
            if not is_v3:raise ValueError('STATE_TRIGGER_REQUIRES_V3_SCENE')
            from .board_state_trigger import StateTrigger
            self.state_trigger=StateTrigger(scenario)
            from .board_activation_pool import checked_candidates
            self.activation_candidates=checked_candidates(scenario)
        if is_v3:
            from .board_substeps import BoardSubsteps
            self.audit=BoardSubsteps(robot,out,self)
        self.event('OBJECT_BOARD_ARMED',scenario_sha256=scenario['sha256'],activation_step=scenario['activation_step'])

    def fail(self, reason):
        from .vendor.encore.tools.floating_board_scenarios import PARK
        self.validator.pin(PARK,[1.,0.,0.,0.]);self.status='INJECTION_FAILED';self.reason=reason
        self.event('OBJECT_BOARD_REJECTED',reason=reason)

    def before_step(self, current):
        pass  

    def before_action(self, action, context):
        if self.status!='ARMED':return
        if getattr(self,'state_trigger',None) is not None:
            from .board_state_trigger import EARLY_MODE
            phase=context.get('recovery_phase','PROGRAM')
            if self.state_trigger.policy['mode']==EARLY_MODE and phase!='PROGRAM':
                self.trigger_decision=dict(ready=False,reason='RECOVERY_IN_PROGRESS',
                    recovery_phase=phase,native_step=int(self.robot.sim_steps))
                return
            return self._before_state_action(phase)
        expected=self.scenario['activation_step']
        if self.robot.sim_steps<expected:return
        if self.robot.sim_steps>expected:
            self.fail('ACTIVATION_STEP_MISSED');return
        actual=state_row(self.robot); reference=self.scenario['activation_state'];payload=self.scenario['payload']
        if not actual['hold_gt']['confirmed'] or payload not in actual['hold_gt']['bodies']:
            self.fail('TARGET_PAYLOAD_NOT_HELD');return
        for a,b in ((actual['eef_pose'],reference['eef_pose']),
                    (actual['object_poses'][payload],reference['object_poses'][payload])):
            distance,angle=pose_error(a,b)
            if distance>.02 or angle>np.deg2rad(10):
                self.fail('REFERENCE_POSE_DIVERGED');return
        self.validator.pin(self.scenario['center'],self.scenario['quat_wxyz'])
        if self.validator.overlaps(clearance=.01):
            self.fail('ACTIVATION_OVERLAP');return
        self.placed=True;self.status='ACTIVATED';self.insertion_step=int(self.robot.sim_steps)
        self.event('BOARD_INSERTED',center=self.scenario['center'],board_size_m=self.scenario.get('board_size_m',BOARD_SIZE),
                   affects_next_control_step=self.robot.sim_steps+1,task_certified=False)

    def _before_state_action(self, phase='PROGRAM'):
        from .vendor.encore.tools.floating_board_scenarios import PARK
        actual=state_row(self.robot)
        self.trigger_decision=self.state_trigger.observe(actual)
        if not self.trigger_decision['ready']:return
        self.activation_boundary_attempts=getattr(self,'activation_boundary_attempts',0)+1
        candidates=getattr(self,'activation_candidates',None) or [dict(id=0,center=self.scenario['center'],lateral_offset_m=0.)]
        selected=None
        for candidate in candidates:
            self.validator.pin(candidate['center'],self.scenario['quat_wxyz'])
            try:
                hits=self.validator.overlaps(clearance=.01)
            except BaseException:
                self.validator.pin(PARK,[1.,0.,0.,0.])
                raise
            if not hits:
                selected=candidate
                break
            
            self.validator.pin(PARK,[1.,0.,0.,0.])
            self.geometry_rejections+=1
            if hasattr(self,'candidate_rejections'):
                for hit in hits:
                    body=hit.get('body','unknown')
                    self.candidate_rejections[body]=self.candidate_rejections.get(body,0)+1
        if selected is None:
            self.trigger_decision.update(ready=False,reason='WAITING_FOR_INSERTION_CLEARANCE')
            return
        self.selected_candidate=selected
        if hasattr(self.validator,'distances'):
            self.insertion_clearance_min_m=min((d for _,d in self.validator.distances()),default=None)
        self.placed=True;self.status='ACTIVATED';self.insertion_step=int(self.robot.sim_steps)
        self.trigger_state=actual
        self.event('BOARD_INSERTED',center=selected['center'],board_size_m=self.scenario['board_size_m'],
                   activation_recovery_phase=phase,
                   selected_candidate_id=selected['id'],lateral_offset_m=selected['lateral_offset_m'],
                   vertical_offset_m=selected.get('vertical_offset_m',0.),
                   normal_offset_m=selected.get('normal_offset_m',0.),
                   insertion_clearance_min_m=getattr(self,'insertion_clearance_min_m',None),
                   activation_hold_gt=actual['hold_gt'],
                   activation_mode=self.state_trigger.policy['mode'],trigger=self.trigger_decision,
                   reference_activation_step=self.scenario['activation_step'],
                   affects_next_control_step=self.robot.sim_steps+1,task_certified=False)

    def finalize(self):
        if getattr(self,'state_trigger',None) is not None and self.status=='ARMED':
            self.status='NOT_TRIGGERED'
            self.reason=(self.trigger_decision or {}).get('reason','WAITING_FOR_TARGET_HOLD')
            self.event('OBJECT_BOARD_NOT_TRIGGERED',reason=self.reason)

    def summary(self):
        return dict(status=self.status,reason=self.reason,placed=self.placed,
                    insertion_step=self.insertion_step,first_contact_step=self.first_contact_step,
                    substep_audit=(self.audit.summary() if getattr(self,'audit',None) else None),
                    center=(getattr(self,'selected_candidate',None) or self.scenario)['center'] if self.placed else None,
                    reference_center=self.scenario['center'],
                    selected_candidate=getattr(self,'selected_candidate',None),
                    insertion_clearance_min_m=getattr(self,'insertion_clearance_min_m',None),
                    activation_boundary_attempts=getattr(self,'activation_boundary_attempts',0),
                    board_size_m=self.scenario.get('board_size_m',BOARD_SIZE),scenario_sha256=self.scenario['sha256'],task_certified=False,
                    activation_mode=(self.scenario.get('activation_policy') or {}).get('mode','reference-step'),
                    trigger=getattr(self,'trigger_decision',None),trigger_state=getattr(self,'trigger_state',None),
                    insertion_clearance_rejections=getattr(self,'geometry_rejections',0),
                    clearance_rejection_bodies=getattr(self,'candidate_rejections',{}))
