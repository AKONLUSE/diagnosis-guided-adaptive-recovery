
from __future__ import annotations

from pathlib import Path
import time
import numpy as np

from .guardian_gmo import (GMOInputError, MomentumObserver, phase_name)
from .guardian_gmo_signals import MotorSignalTap
from .guardian_gmo_factory import calibration_version, load_calibration, make_alarm


class GMOStream:
    def __init__(self,robot,out,*,calibration=None,raw_only=False,enabled=lambda:True,
                 context=lambda:None,private_callback=lambda:None,expected_version=None,
                 progress_callback=None,progress_every=100):
        self.robot,self.out=robot,Path(out)
        self.enabled,self.context=enabled,context
        self.progress_callback=progress_callback
        self.progress_every=max(1,int(progress_every))
        self.tap=MotorSignalTap(robot)
        self.observer=MomentumObserver(self.tap.dynamics)
        self.calibration=None if raw_only else load_calibration(calibration,expected_version)
        if self.calibration and self.calibration['nominal_sha256']!=self.tap.dynamics.sha256:
            raise GMOInputError('robot model differs from calibration')
        self.version=calibration_version(self.calibration) if self.calibration else 'gmo-v1'
        self.alarm=None if raw_only else make_alarm(self.calibration)
        self.records={key:[] for key in ('time_s','q','dq','torque_nm','residual_nm','phase',
                                       'score','alarm','latched','enabled','command_id','compute_s',
                                       'sample_index','control_step','reset')}
        self.pending=[]
        self.last_enabled=None
        self._closed_result=None
        (self.out/'gmo_nominal.xml').write_text(self.tap.dynamics.xml)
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
                    compute_s=time.perf_counter()-started,
                    sample_index=len(self.records['time_s']),
                    control_step=int(getattr(self.robot,'sim_steps',0)),
                    reset=bool(reset))
        for key in self.records:self.records[key].append(record[key])
        if self.progress_callback is not None and len(self.records['time_s']) % self.progress_every == 0:
            self.progress_callback(dict(
                sample_count=len(self.records['time_s']),
                sim_time_s=float(sample['time_s']),
                control_step=int(getattr(self.robot,'sim_steps',0)),
            ))
        if result['alarm'] and enabled:
            self.pending.append(dict(detector=self.version,internal_time_s=sample['time_s'],
                residual_nm=residual.tolist(),score=result['score'],phase=phase,command_id=None if cid<0 else cid))

    def pop(self):
        events,self.pending=self.pending,[]
        return events

    def close(self):
        if self._closed_result is not None:
            return dict(self._closed_result)
        self.tap.close()
        arrays={key:np.asarray(value) for key,value in self.records.items()}
        arrays['nominal_sha256']=np.asarray(self.tap.dynamics.sha256)
        target=self.out/'motor_trace.npz'
        pending=target.with_name(target.name+'.pending')
        with pending.open('wb') as stream:
            np.savez_compressed(stream,**arrays)
            stream.flush()
            import os
            os.fsync(stream.fileno())
        pending.replace(target)
        self._closed_result=dict(version=self.version,samples=len(arrays['time_s']),nominal_sha256=self.tap.dynamics.sha256,
            observer_compute_s=float(arrays['compute_s'].sum()),
            calibration_threshold=None if self.calibration is None else self.calibration['threshold'])
        return dict(self._closed_result)
