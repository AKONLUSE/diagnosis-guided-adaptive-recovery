
from __future__ import annotations

import json
from pathlib import Path

from .guardian_gmo import GMOAlarm, GMOInputError, load_calibration as load_v1
from .guardian_gmo_v2 import GMOConsensusAlarm, SCHEMA, validate_calibration


def calibration_version(calibration):
    schema=calibration.get('schema')
    if schema=='encore-gmo-calibration-v1':return 'gmo-v1'
    if schema==SCHEMA:return 'gmo-v2'
    raise GMOInputError('unsupported GMO calibration schema')


def load_calibration(path,expected_version=None):
    if not path or not Path(path).is_file():raise GMOInputError('calibration file required')
    calibration=json.loads(Path(path).read_text())
    version=calibration_version(calibration)
    if expected_version is not None and version!=expected_version:
        raise GMOInputError(f'{expected_version} cannot use {version} calibration')
    if version=='gmo-v1':return load_v1(path)
    validate_calibration(calibration)
    return calibration


def make_alarm(calibration,multiplier=1.):
    version=calibration_version(calibration)
    return GMOAlarm(calibration,multiplier) if version=='gmo-v1' else GMOConsensusAlarm(calibration,multiplier)
