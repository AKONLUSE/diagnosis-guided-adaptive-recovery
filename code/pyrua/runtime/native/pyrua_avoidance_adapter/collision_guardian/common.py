
from __future__ import annotations
from dataclasses import asdict, dataclass
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
from zoneinfo import ZoneInfo

PACKAGE = Path(__file__).resolve().parent
SUITES = ('libero_object', 'libero_spatial', 'libero_goal')
SEEDS = {51: 700, 52: 701, 53: 702}
HORIZON, RESERVE, RECOVERY_CAP = 10000, 150, 450


def json_default(value):
    if hasattr(value, 'tolist'):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value).__name__)


def digest(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(chunk)
    return result.hexdigest()


def identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=json_default,
                                    allow_nan=False).encode()).hexdigest()


def write_json(path, value, *, exclusive=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(value, indent=2, ensure_ascii=False, default=json_default, allow_nan=False) + '\n'
    import tempfile
    descriptor, name = tempfile.mkstemp(dir=path.parent, prefix=path.name+'.', suffix='.pending')
    pending = Path(name)
    try:
        with os.fdopen(descriptor, 'w') as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        if exclusive:
            os.link(pending, path)  
        else:
            pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


def read_json(path):
    return json.loads(Path(path).read_text())


def timestamp():
    return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()


@dataclass(frozen=True)
class Case:
    suite: str
    task: int
    seed: int
    disturbance_seed: int
    cell: str = ''

    def __post_init__(self):
        if self.suite not in SUITES or not 0 <= self.task < 10:
            raise ValueError('expected one of three LIBERO suites and task 0..9')
        if any(type(v) is not int or v < 0 for v in (self.seed, self.disturbance_seed)):
            raise ValueError('seeds must be independent nonnegative integers')

    @property
    def key(self):
        return f'{self.suite}/{self.cell or self.task}/{self.seed}/{self.disturbance_seed}'

    def as_dict(self):
        return asdict(self)


def matrix():
    
    return [Case(suite, task, seed, disturbance) for suite in SUITES
            for task in range(10) for seed, disturbance in SEEDS.items()]


def verify_baseline(root=None):
    root = Path(root or PACKAGE.parents[1])
    expected = read_json(PACKAGE / 'baseline_files.json')
    return [name for name, value in expected.items()
            if not (root / name).is_file() or digest(root / name) != value]
