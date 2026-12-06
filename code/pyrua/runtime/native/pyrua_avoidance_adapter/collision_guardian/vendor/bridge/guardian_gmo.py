




from __future__ import annotations

from collections import deque
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

GAIN = 20.0
PERSIST_S = .010
RELEASE_S = .050
SCALE_FLOOR_NM = .05
THRESHOLD_MULTIPLIERS = (.25, .5, .75, 1., 1.25, 1.5, 2., 3., 4.)


class GMOInputError(ValueError):
    def __init__(self, detail):
        super().__init__('GMO_INPUT_UNAVAILABLE: '+detail)


class NominalDynamics:
    def __init__(self, xml, arm_names):
        import mujoco
        self.mj = mujoco
        root = ET.fromstring(xml)
        
        for geom in root.findall('.//geom'):
            geom.set('contype', '0'); geom.set('conaffinity', '0')
        sensors = root.find('sensor')
        if sensors is not None:root.remove(sensors)
        self.xml = ET.tostring(root, encoding='unicode')
        self.sha256 = hashlib.sha256(self.xml.encode()).hexdigest()
        self.model = mujoco.MjModel.from_xml_string(self.xml)
        self.data = mujoco.MjData(self.model)
        self.names = [self.model.joint(i).name for i in range(self.model.njnt)]
        if self.model.nq != self.model.nv or any(
                not name.startswith(('robot0_', 'gripper0_')) for name in self.names):
            raise GMOInputError('nominal model must contain robot hinge/slide joints only')
        self.arm = np.array([self.model.joint(name).dofadr[0] for name in arm_names], int)
        if len(self.arm) != 7:raise GMOInputError('expected seven arm joints')
        self.mass = np.zeros((self.model.nv, self.model.nv))

    def _mass(self, q, velocity):
        self.data.qpos[:] = q; self.data.qvel[:] = velocity
        self.mj.mj_forward(self.model, self.data)
        self.mj.mj_fullM(self.model, self.mass, self.data.qM)
        return self.mass.copy()

    def terms(self, q, velocity):
        q, velocity = np.asarray(q, float), np.asarray(velocity, float)
        if q.shape != (self.model.nq,) or velocity.shape != (self.model.nv,):
            raise GMOInputError('encoder shape')
        if not np.isfinite(q).all() or not np.isfinite(velocity).all():
            raise GMOInputError('nonfinite encoder')
        mass = self._mass(q, velocity)
        bias = self.data.qfrc_bias.copy()
        passive = self.data.qfrc_passive.copy()
        
        eps = 1e-5 / max(1., float(np.linalg.norm(velocity)))
        derivative = (self._mass(q+eps*velocity, velocity) -
                      self._mass(q-eps*velocity, velocity))/(2*eps)
        momentum = (mass@velocity)[self.arm]
        drift = (derivative@velocity-bias+passive)[self.arm]
        return momentum, drift


class MomentumObserver:
    def __init__(self, dynamics, gain=GAIN):
        self.dynamics, self.gain = dynamics, float(gain)
        self.previous = None
        self.residual = np.zeros(7)

    def reset(self):
        self.previous = None
        self.residual[:] = 0.

    def update(self, t, q, velocity, torque):
        torque = np.asarray(torque, float)
        if torque.shape != (7,) or not np.isfinite(torque).all() or not np.isfinite(t):
            raise GMOInputError('invalid torque / timestamp')
        momentum, drift = self.dynamics.terms(q, velocity)
        if not np.isfinite(momentum).all() or not np.isfinite(drift).all():
            raise GMOInputError('nonfinite nominal dynamics')
        reset = self.previous is None
        if self.previous is not None:
            old_t, old_p, old_u = self.previous
            dt = float(t-old_t)
            if dt < -1e-10:
                self.reset(); reset = True
            elif dt <= 0 or dt > .01:
                raise GMOInputError('missing or nonmonotonic motor samples')
            else:
                self.residual = (self.residual+self.gain*(momentum-old_p-dt*old_u))/(1+self.gain*dt)
        self.previous = (float(t), momentum.copy(), (torque+drift).copy())
        return self.residual.copy(), reset


def phase_name(grip_command, aperture):
    return 'closed' if grip_command > 0 and aperture > .0025 else 'open'


def normalized_score(residual, phase, calibration):
    item = calibration['phases'][phase]
    return float(np.max(np.abs(np.asarray(residual)-item['bias_nm']) / item['scale_nm']))


class GMOAlarm:
    def __init__(self, calibration, multiplier=1.):
        self.calibration = calibration
        self.threshold = float(calibration['threshold'])*multiplier
        self.reset()

    def reset(self):
        self.above = self.below = None
        self.latched = False
        self.phase = None

    def update(self, t, residual, phase):
        score = normalized_score(residual, phase, self.calibration)
        if phase != self.phase:
            self.above = self.below = None
            self.phase = phase
        alarm = False
        if not self.latched:
            self.above = (t if self.above is None else self.above) if score > self.threshold else None
            if self.above is not None and t-self.above >= PERSIST_S-1e-9:
                self.latched = alarm = True
        else:
            self.below = (t if self.below is None else self.below) if score < .8*self.threshold else None
            if self.below is not None and t-self.below >= RELEASE_S-1e-9:
                self.latched = False; self.above = self.below = None
        return dict(score=score, alarm=alarm, latched=self.latched)


def sustained_peak(times, scores, phases):
    
    window=deque(); left=0; peak=0.
    for i,(t,score) in enumerate(zip(times,scores)):
        if i and (phases[i] != phases[i-1] or t-times[i-1] > .01):
            window.clear(); left=i
        while window and scores[window[-1]] >= score:window.pop()
        window.append(i)
        while left < i and t-times[left+1] >= PERSIST_S-1e-9:
            left += 1
        while window and window[0] < left:window.popleft()
        if t-times[left] >= PERSIST_S-1e-9:peak=max(peak,float(scores[window[0]]))
    return peak


def calibrate(paths, *, expected_cases=20):
    paths=list(map(Path,paths))
    if len(paths) != expected_cases:raise GMOInputError('incomplete clean calibration set')
    records=[]; hashes=set()
    for path in paths:
        with np.load(path,allow_pickle=False) as data:
            records.append({k:data[k].copy() for k in ('time_s','residual_nm','phase')})
            hashes.add(str(data['nominal_sha256']))
    if len(hashes) != 1:raise GMOInputError('nominal model changed during calibration')
    groups={}
    for phase in ('open','closed'):
        values=np.concatenate([r['residual_nm'][r['phase']==phase] for r in records])
        if len(values)<100:raise GMOInputError('insufficient '+phase+' calibration samples')
        bias=np.median(values,axis=0)
        scale=np.maximum(1.4826*np.median(np.abs(values-bias),axis=0),SCALE_FLOOR_NM)
        groups[phase]=dict(bias_nm=bias.tolist(),scale_nm=scale.tolist(),samples=len(values))
    result=dict(schema='encore-gmo-calibration-v1',gain_s_inv=GAIN,phases=groups,
                nominal_sha256=hashes.pop(),persistence_s=PERSIST_S,release_s=RELEASE_S,
                calibration_seed=0,calibration_cases=len(paths),threshold=1.,input_sha256={
                    str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
    peaks=[]
    for r in records:
        scores=np.array([normalized_score(v,str(p),result) for v,p in zip(r['residual_nm'],r['phase'])])
        peaks.append(sustained_peak(r['time_s'],scores,r['phase']))
    
    result['threshold']=max(1.,float(np.nextafter(sorted(peaks)[-2],np.inf)))
    result['clean_sustained_peaks']=peaks
    result['calibration_alarm_cases']=sum(p>result['threshold'] for p in peaks)
    return result


def load_calibration(path):
    if not path or not Path(path).is_file():raise GMOInputError('calibration file required')
    result=json.loads(Path(path).read_text())
    if result.get('schema')!='encore-gmo-calibration-v1' or result.get('gain_s_inv')!=GAIN:
        raise GMOInputError('calibration schema / gain')
    return result
