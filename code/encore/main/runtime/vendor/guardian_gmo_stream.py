from __future__ import annotations

from pathlib import Path
import json
import os
import time
import numpy as np

from .guardian_gmo import (GMOInputError, MomentumObserver, phase_name)
from .guardian_gmo_signals import MotorSignalTap
from .guardian_gmo_factory import calibration_version, load_calibration, make_alarm


class GMOStream:
    def __init__(self,robot,out,*,calibration=None,raw_only=False,enabled=lambda:True,
                 context=lambda:None,private_callback=lambda:None,expected_version=None):
        self.robot,self.out=robot,Path(out)
        self.enabled,self.context=enabled,context
        self.tap=MotorSignalTap(robot)
        self.observer=MomentumObserver(self.tap.dynamics)
        self.calibration=None if raw_only else load_calibration(calibration,expected_version)
        (self.out/'gmo_nominal.xml').write_text(self.tap.dynamics.xml)
        (self.out/'model_validation.json').write_text(json.dumps(dict(
            actual_nominal_sha256=self.tap.dynamics.sha256,
            expected_nominal_sha256=None if raw_only else self.calibration['nominal_sha256'],
            compatible=raw_only or self.calibration['nominal_sha256']==self.tap.dynamics.sha256,
            encoder_qpos_addresses=getattr(self.tap,'qadr',np.array([])).tolist(),
            encoder_velocity_addresses=getattr(self.tap,'vadr',np.array([])).tolist(),
            arm_actuator_indices=getattr(self.tap,'act',np.array([])).tolist()),indent=2)+'\n')
        if self.calibration and self.calibration['nominal_sha256']!=self.tap.dynamics.sha256:
            raise GMOInputError('robot model differs from calibration; see model_validation.json')
        self.reconfirm_mode = os.environ.get('GD_GMO_RECONFIRM', 'off')
        if self.reconfirm_mode not in ('off', 'v5'):
            raise GMOInputError('GD_GMO_RECONFIRM must be off or v5')
        if self.reconfirm_mode == 'v5':
            from .reconfirm_v5_bound import ALLOWED, canonical_calibration_sha256, _v5_source_ok
            if (not _v5_source_ok or self.calibration is None or
                    ALLOWED.get(canonical_calibration_sha256(self.calibration)) != self.tap.dynamics.sha256):
                raise GMOInputError('V5 rule/calibration binding mismatch')
        (self.out/'gmo_reconfirm.jsonl').touch()
        (self.out/'reconfirm_config.json').write_text(json.dumps(dict(
            mode=self.reconfirm_mode, history_samples=128,
            nominal_sha256=self.tap.dynamics.sha256,
            rule_sha256=__import__('hashlib').sha256(
                Path(__file__).with_name('reconfirm_v5.py').read_bytes()).hexdigest()),indent=2)+'\n')
        self.version=calibration_version(self.calibration) if self.calibration else 'gmo-v1'
        self.alarm=None if raw_only else make_alarm(self.calibration)
        self.records={key:[] for key in ('time_s','q','dq','torque_nm','residual_nm','phase',
                                       'score','alarm','latched','enabled','command_id','compute_s')}
        self.pending=[]
        self.last_enabled=None
        self.tap.install(self.observe,private_callback)

    def observe(self,sample):
        started=time.perf_counter()
        residual,reset=self.observer.update(sample['time_s'],sample['q'],sample['dq'],sample['torque_nm'])
        phase=phase_name(self.robot._grip_cmd,abs(sample['q'][-2]-sample['q'][-1]))
        enabled=bool(self.enabled())
        result=dict(score=np.nan,alarm=False,latched=False)
        if self.alarm is not None:
            if reset or enabled!=self.last_enabled:self.alarm.reset()
            result=self.alarm.update(sample['time_s'],residual,phase)
        self.last_enabled=enabled
        ctx=self.context()
        cid=-1 if ctx is None else int(ctx['command_id'])
        record=dict(**sample,residual_nm=residual,phase=phase,score=result['score'],
                    alarm=result['alarm'],latched=result['latched'],enabled=enabled,command_id=cid,
                    compute_s=time.perf_counter()-started)
        for key in self.records:self.records[key].append(record[key])
        if result['alarm'] and enabled:
            self.pending.append(dict(detector=self.version,internal_time_s=sample['time_s'],
                residual_nm=residual.tolist(),score=result['score'],phase=phase,command_id=None if cid<0 else cid))

    def pop(self):
        events,self.pending=self.pending,[]
        if not events:return events
        from .reconfirm_v5_bound import decide
        emitted=[]
        for event in events:
            count=len(self.records['time_s']);start=max(0,count-128)
            arr=lambda k:np.asarray(self.records[k][start:count])
            boundary=(float(self.robot.env.env.sim.data.time) if self.reconfirm_mode=='v5'
                      else float(self.records['time_s'][-1]))
            result=(decide(times=arr('time_s'),residual_nm=arr('residual_nm'),
                phase=arr('phase'),enabled=arr('enabled'),command_id=arr('command_id'),
                alarm_time=float(event['internal_time_s']),boundary_time=boundary,
                calibration=self.calibration,model_sha256=self.tap.dynamics.sha256,
                alarm_phase=event['phase'],alarm_command_id=-1 if event['command_id'] is None else event['command_id'],
                alarm_present=True) if self.reconfirm_mode=='v5' else dict(decision='BYPASS',reason='V5_DISABLED'))
            suppressed=result['decision']=='SUPPRESS'
            with (self.out/'gmo_reconfirm.jsonl').open('a') as f:
                f.write(json.dumps(dict(mode=self.reconfirm_mode,warning_time_s=event['internal_time_s'],
                    boundary_s=boundary,phase=event['phase'],command_id=event['command_id'],
                    result=result,suppressed=suppressed))+'\n')
            if not suppressed:emitted.append(event)
        return emitted

    def close(self):
        self.tap.close()
        arrays={key:np.asarray(value) for key,value in self.records.items()}
        arrays['nominal_sha256']=np.asarray(self.tap.dynamics.sha256)
        np.savez_compressed(self.out/'motor_trace.npz',**arrays)
        return dict(version=self.version,samples=len(arrays['time_s']),nominal_sha256=self.tap.dynamics.sha256,
            observer_compute_s=float(arrays['compute_s'].sum()),
            calibration_threshold=None if self.calibration is None else self.calibration['threshold'])
