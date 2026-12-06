import hashlib
import json
import math
from pathlib import Path

SCHEMA = 'dimure-board-insert-v1'
FIELDS = {'insert_step', 'position_m', 'size_m', 'quat_wxyz'}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate_spec(value):
    if not isinstance(value, dict) or set(value) != FIELDS:
        raise ValueError('board spec requires exactly insert_step, position_m, size_m, quat_wxyz')
    if type(value['insert_step']) is not int or value['insert_step'] < 1:
        raise ValueError('insert_step must be a positive integer')
    for field, count in (('position_m', 3), ('size_m', 3), ('quat_wxyz', 4)):
        vector = value[field]
        if (not isinstance(vector, list) or len(vector) != count or
                any(type(v) not in (int, float) or not math.isfinite(v) for v in vector)):
            raise ValueError('invalid board ' + field)
    if min(value['size_m']) <= 0:
        raise ValueError('board dimensions must be positive')
    if abs(sum(v*v for v in value['quat_wxyz']) - 1.) > 1e-8:
        raise ValueError('board quaternion must be normalized')
    return value


def clean_cases(repo):
    repo = Path(repo)
    plan = json.loads((repo/'main/PILOT_PLAN.json').read_text())
    result = {}
    for episode in plan['episodes']:
        row = episode['manifest_row']
        if row['kind'] != 'clean':
            continue
        row = dict(row, bddl=str(repo/'dependencies/bddl'/Path(*Path(row['bddl']).parts[-2:])))
        key = f"{row['cell']}/{row['seed']}"
        if key in result and result[key] != row:
            raise ValueError('conflicting clean case: ' + key)
        if not (repo/'main/programs'/row['cell']/'program.py').is_file():
            raise ValueError('missing frozen task: ' + key)
        result[key] = row
    if len(result) != 90 or {r['seed'] for r in result.values()} != {51, 52, 53}:
        raise ValueError('expected 30 frozen tasks across three seeds')
    return result


def load_bank(path, repo):
    data = json.loads(Path(path).read_text())
    if set(data) != {'schema', 'cases'} or data['schema'] != SCHEMA:
        raise ValueError('unsupported board bank')
    if set(data['cases']) != set(clean_cases(repo)):
        raise ValueError('board bank must cover exactly the 90 frozen cases')
    for value in data['cases'].values():
        validate_spec(value)
    return data['cases']
