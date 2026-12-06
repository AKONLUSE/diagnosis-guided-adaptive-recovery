
import copy
import numpy as np


class AttachmentState:
    def __init__(self):
        self.status='NONE'
        self.last_confirmed=None
        self.current_step=None
        self.reason='no measured attachment'

    def update(self,evidence,tool,rotation,closed):
        step=int(evidence.get('native_step',0))
        self.current_step=step
        hold=evidence.get('holding') or {}
        status=hold.get('status','UNKNOWN')
        if not closed:
            self.status='RELEASED';self.last_confirmed=None
        elif status in ('EMPTY_GRASP','CONTACT_WITHOUT_OBJECT_MOTION','PAYLOAD_LOST','PAYLOAD_SLIP'):
            self.status='LOST';self.last_confirmed=None
        elif (status=='HOLD_VERIFIED_BY_MOTION' and not hold.get('visibility_limited',False)
              and evidence.get('identity',{}).get('status')=='LIKELY_TARGET'):
            offset=np.asarray(hold['measured_object_to_tool_offset_world'],float)
            self.last_confirmed=dict(step=step,tool=np.asarray(tool,float).tolist(),
                offset_local=(np.asarray(rotation,float).T@offset).tolist(),
                width_m=float(hold.get('gripper',{}).get('width_m',.0)))
            self.status='CONFIRMED'
        elif self.last_confirmed is not None:
            age=step-self.last_confirmed['step']
            travel=float(np.linalg.norm(np.asarray(tool)-self.last_confirmed['tool']))
            self.status='INFERRED' if age<=24 and travel<=.06 else 'UNCERTAIN'
        else:self.status='UNKNOWN'
        self.reason=status
        return self.snapshot(tool)

    def snapshot(self,tool=None):
        last=self.last_confirmed
        return dict(status=self.status,source_status=self.reason,
            confirmed=self.status=='CONFIRMED',possible=self.status in ('CONFIRMED','INFERRED','UNCERTAIN'),
            carry_allowed=self.status in ('CONFIRMED','INFERRED'),
            last_confirmed=copy.deepcopy(last),
            evidence_age_steps=None if last is None else self.current_step-last['step'],
            unobserved_travel_m=None if last is None or tool is None else float(np.linalg.norm(np.asarray(tool)-last['tool'])),
            instruction='Predicted attachment preserves grip but is not a new measurement. '
                        'Reobserve after 6 cm or 24 native steps without fresh object evidence.')

    def offset_world(self,rotation):
        if self.last_confirmed is None:raise ValueError('no measured object/tool transform')
        return np.asarray(rotation,float)@np.asarray(self.last_confirmed['offset_local'],float)

    def lost(self,reason):
        self.status='LOST';self.reason=reason;self.last_confirmed=None
