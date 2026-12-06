





import json
import os
from pathlib import Path
import numpy as np


class EpisodeMemory:
    def __init__(self):
        self.observations=[];self.actions=[];self.notes={};self.experiences=[]
        path=os.environ.get('GD_AGENT_EXPERIENCE_PATH')
        if path and os.environ.get('GD_AGENT_MEMORY','1')=='1':
            data=json.loads(Path(path).read_text())
            if data.get('schema')!=1:raise ValueError('unsupported experience schema')
            self.experiences=data.get('experiences',[])

    def observe(self,evidence):
        row=dict(native_step=evidence['native_step'],status=evidence['status'],
            identity=evidence.get('identity',{}),target=evidence.get('target'),
            holding=evidence.get('holding'),contradictions=evidence.get('contradictions',[]))
        if self.observations and self.observations[-1]['native_step']==row['native_step']:
            self.observations[-1]=row
        else:self.observations.append(row)

    def executed(self,feedback):
        for item in feedback.get('commands',[]):
            if item.get('end_step',item['start_step'])<=item['start_step']:continue
            row=dict(item)
            if row['op']=='grip' and row['requested']['width_m']<.025:
                grip=row.get('gripper',{})
                if grip.get('width_m',.08)<.003 and grip.get('effort',0)<1.:
                    row['measured_result']='EMPTY_GRASP'
                else:row['measured_result']='CONTACT_ONLY_LIFT_VERIFICATION_REQUIRED'
            if row['op']=='move' and row.get('residual',0)>.025:
                row['measured_result']='REQUESTED_POSE_NOT_REACHED'
            self.actions.append(row)

    def remember(self,key,note):
        if not isinstance(key,str) or not 0<len(key)<=60:raise ValueError('short memory key required')
        if not isinstance(note,str) or not 0<len(note)<=600:raise ValueError('note must be <=600 characters')
        if len(self.notes)>=12 and key not in self.notes:raise ValueError('12 model notes maximum')
        self.notes[key]=note

    def retrieve(self,evidence,relation):
        shape=evidence.get('initial_target',{}).get('extent')
        faults=set(evidence.get('contradictions',[]))
        if shape is None:return []
        shape=np.sort(np.maximum(shape,.006));matches=[]
        for item in self.experiences:
            dims=item.get('shape_sorted_m')
            if dims is None or item.get('relation')!=relation:continue
            distance=float(np.mean(np.abs(np.log(np.maximum(dims,.006)/shape))))
            overlap=bool(faults.intersection(item.get('diagnostics',[])))
            rank=distance-(.3 if overlap else 0.)
            if distance<.8:matches.append((rank,item))
        return [dict(item,retrieval_distance=round(rank,4)) for rank,item in sorted(matches,key=lambda t:(t[0],t[1]['id']))[:3]]

    def summary(self,evidence,relation):
        holds=[r for r in self.observations if (r.get('holding') or {}).get('status')=='HOLD_VERIFIED_BY_MOTION']
        failures=[r for r in self.actions if r.get('measured_result') in ('EMPTY_GRASP','REQUESTED_POSE_NOT_REACHED')]
        initial=self.observations[0] if self.observations else None
        return dict(version=1,observed_states=len(self.observations),executed_commands=len(self.actions),
            initial_recovery_state=initial,last_motion_verified_hold=holds[-1] if holds else None,
            failed_attempts=failures[-6:],recent_executed_commands=self.actions[-5:],
            model_notes=dict(self.notes),retrieved_experience=self.retrieve(evidence,relation),
            warning='Model notes are hypotheses. Past method outcomes are observable evidence, not current truth or official success. Remeasure all coordinates. Catalog frozen before this suite.')
