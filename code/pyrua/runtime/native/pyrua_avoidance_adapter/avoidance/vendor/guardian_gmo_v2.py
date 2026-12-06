




from __future__ import annotations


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


