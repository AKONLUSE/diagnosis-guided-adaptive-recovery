




from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from .guardian_gmo import (GAIN, GMOInputError, PERSIST_S, RELEASE_S,
                               SCALE_FLOOR_NM, sustained_peak)

SCHEMA = 'encore-gmo-consensus-v2'
DEFAULT_RANKS = dict(open=3, closed=2)


def joint_components(residual, phase, calibration):
    item = calibration['phases'][phase]
    residual=np.asarray(residual,float)
    if residual.shape!=(7,) or not np.isfinite(residual).all():
        raise GMOInputError('invalid consensus torque residual')
    return np.abs(residual-item['bias_nm']) / item['scale_nm']


def consensus_score(residual, phase, calibration):
    item = calibration['phases'][phase]
    values = joint_components(residual, phase, calibration)
    rank = item['rank']
    evidence = float(np.partition(values, -rank)[-rank])
    return evidence/item['threshold']


class GMOConsensusAlarm:
    def __init__(self, calibration, multiplier=1.):
        validate_calibration(calibration)
        self.calibration = calibration
        if not np.isfinite(multiplier) or multiplier<=0:raise GMOInputError('invalid consensus threshold multiplier')
        self.threshold = float(calibration['threshold'])*multiplier
        self.reset()

    def reset(self):
        self.above = self.below = self.phase = None
        self.latched = False

    def update(self, t, residual, phase):
        if phase not in self.calibration['phases']:
            raise GMOInputError('unknown gripper phase')
        score = consensus_score(residual, phase, self.calibration)
        if not np.isfinite(score) or not np.isfinite(t):
            raise GMOInputError('nonfinite consensus score or time')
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
                self.latched = False
                self.above = self.below = None
        return dict(score=score, alarm=alarm, latched=self.latched)


def validate_calibration(calibration):
    if calibration.get('schema') != SCHEMA or calibration.get('gain_s_inv') != GAIN:
        raise GMOInputError('consensus calibration schema / observer gain')
    if not np.isfinite(calibration.get('threshold', np.nan)) or calibration['threshold'] <= 0:
        raise GMOInputError('invalid consensus alarm threshold')
    for phase in ('open', 'closed'):
        item = calibration.get('phases', {}).get(phase, {})
        bias = np.asarray(item.get('bias_nm', []), float)
        scale = np.asarray(item.get('scale_nm', []), float)
        if (bias.shape != (7,) or scale.shape != (7,) or not np.isfinite(bias).all() or
                not np.isfinite(scale).all() or np.any(scale <= 0) or
                item.get('rank') not in (1, 2, 3, 4, 5, 6, 7) or
                not np.isfinite(item.get('threshold', np.nan)) or item.get('threshold', 0) <= 0):
            raise GMOInputError('invalid '+phase+' consensus background')


def calibrate_consensus(training_paths, calibration_paths, *, alarm_case_budget=0, ranks=None,
                        training_seeds=(0,54), calibration_seeds=(55,)):
    training_paths = list(map(Path, training_paths))
    calibration_paths = list(map(Path, calibration_paths))
    if len(training_paths) != 40 or len(calibration_paths) != 20:
        raise GMOInputError('requires 40 training and 20 independent clean calibration cases')
    if {p.resolve() for p in training_paths} & {p.resolve() for p in calibration_paths}:
        raise GMOInputError('training / calibration data overlap')
    if not 0 <= alarm_case_budget < len(calibration_paths):
        raise GMOInputError('invalid calibration alarm case budget')
    ranks = ranks or DEFAULT_RANKS
    records = []
    hashes = set()
    for path in training_paths+calibration_paths:
        with np.load(path, allow_pickle=False) as data:
            record = {name: data[name].copy() for name in ('time_s', 'residual_nm', 'phase')}
            hashes.add(str(data['nominal_sha256']))
        if (len(record['time_s']) < 2 or not np.allclose(np.diff(record['time_s']), .002, atol=1e-8) or
                not np.isfinite(record['residual_nm']).all()):
            raise GMOInputError('invalid normal-operation motor trace')
        records.append(record)
    if len(hashes) != 1:
        raise GMOInputError('nominal model changed across normal datasets')
    training, calibration = records[:len(training_paths)], records[len(training_paths):]
    result = dict(schema=SCHEMA, version='gmo-v2', gain_s_inv=GAIN, threshold=1.,
                  nominal_sha256=hashes.pop(), phases={}, persistence_s=PERSIST_S,
                  release_s=RELEASE_S, training_seeds=list(training_seeds),
                  calibration_seed=calibration_seeds[0] if len(calibration_seeds)==1 else None,
                  calibration_seeds=list(calibration_seeds),
                  calibration_cases=len(calibration), alarm_case_budget=alarm_case_budget,
                  training_input_sha256={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in training_paths},
                  calibration_input_sha256={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in calibration_paths})
    for phase in ('open', 'closed'):
        values = np.concatenate([r['residual_nm'][r['phase'] == phase] for r in training])
        if len(values) < 100:
            raise GMOInputError('insufficient '+phase+' normal training samples')
        bias = np.median(values, axis=0)
        scale = np.maximum(1.4826*np.median(abs(values-bias), axis=0), SCALE_FLOOR_NM)
        rank = ranks[phase]
        peaks = []
        for record in calibration:
            mask = record['phase'] == phase
            normalized = abs(record['residual_nm'][mask]-bias)/scale
            score = np.partition(normalized, -rank, axis=1)[:, -rank]
            peaks.append(sustained_peak(record['time_s'][mask], score, record['phase'][mask]))
        cutoff = max(3., float(np.nextafter(sorted(peaks)[-1-alarm_case_budget], np.inf)))
        result['phases'][phase] = dict(bias_nm=bias.tolist(), scale_nm=scale.tolist(), rank=rank,
                                      threshold=cutoff, samples=len(values), clean_sustained_peaks=peaks)
    peaks = []
    for record in calibration:
        scores = np.asarray([consensus_score(r, str(p), result) for r, p in zip(record['residual_nm'], record['phase'])])
        peaks.append(sustained_peak(record['time_s'], scores, record['phase']))
    result['threshold'] = max(1., float(np.nextafter(sorted(peaks)[-1-alarm_case_budget], np.inf)))
    result['calibration_alarm_cases'] = sum(peak > result['threshold'] for peak in peaks)
    validate_calibration(result)
    return result
