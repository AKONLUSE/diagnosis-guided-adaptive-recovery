import hashlib
import json
from pathlib import Path
import numpy as np
from . import reconfirm_v5


EXPECTED_V5_SHA256='f2e0675ff6bc3bd1d4a3e94d476f1753f80d6b489a2cb1d63a0f81005b20ceaf'
try:
    _v5_source_ok=hashlib.sha256(Path(reconfirm_v5.__file__).read_bytes()).hexdigest()==EXPECTED_V5_SHA256
except (OSError,TypeError):
    _v5_source_ok=False


ALLOWED={
    '5c124fe54033f445bf10b8126ff2ff2b4b54a710e723fa5b31bacb847fa9213a':
        'adee19bffdeb001a1a1837301d9aa40836c0c052b7a7a3601ae783f1a53ef41f',
    'e0ad1c588391cd9c302af9c89f23e86fb971a32062943e1f7d86f0d059070862':
        'd51c353bdc9272115f6c87db4415889c6a6398fd4c41407b5fc8ee4f0eff070b',
}


def canonical_calibration_sha256(calibration):
    encoded=json.dumps(calibration,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def decide(*,calibration,**kwargs):
    if 'alarm_present' not in kwargs:return {'decision':'UNKNOWN','reason':'ALARM_CONTEXT_UNAVAILABLE'}
    if not isinstance(kwargs['alarm_present'],(bool,np.bool_)):
        return {'decision':'UNKNOWN','reason':'ALARM_CONTEXT_UNAVAILABLE'}
    alarm_present=bool(kwargs['alarm_present'])
    if not alarm_present:return {'decision':'NO_ALARM'}
    if not _v5_source_ok:return {'decision':'UNKNOWN','reason':'RULE_FINGERPRINT_MISMATCH'}
    try:
        digest=canonical_calibration_sha256(calibration)
    except (TypeError,ValueError,OverflowError):
        return {'decision':'UNKNOWN','reason':'CALIBRATION_INVALID'}
    expected_model=ALLOWED.get(digest)
    if expected_model is None:
        return {'decision':'UNKNOWN','reason':'CALIBRATION_FINGERPRINT_MISMATCH'}
    if kwargs.get('model_sha256')!=expected_model:
        return {'decision':'UNKNOWN','reason':'MODEL_MISMATCH'}
    try:
        return reconfirm_v5.decide(calibration=calibration,**kwargs)
    except (TypeError,ValueError,KeyError,IndexError,ArithmeticError):
        return {'decision':'UNKNOWN','reason':'SIGNAL_INPUT_INVALID'}
