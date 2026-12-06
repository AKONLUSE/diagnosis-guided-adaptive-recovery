
from __future__ import annotations
from contextlib import contextmanager
import fcntl
from pathlib import Path
from .common import digest, identity, read_json, write_json, timestamp


class BankError(RuntimeError):
    pass


class SceneBank:
    SCHEMA = 'pyrua-collision-bank-v1'
    READY = {'V3_READY', 'BACKUP_VERIFIED_UNCERTIFIED'}

    def __init__(self, root):
        self.root = Path(root).resolve()

    def folder(self, case, binding):
        return self.root / identity(binding)[:24] / case.suite / str(case.task) / f's{case.seed}_d{case.disturbance_seed}'

    @contextmanager
    def lease(self, case, binding):
        folder = self.folder(case, binding)
        folder.mkdir(parents=True, exist_ok=True)
        with (folder / 'case.lock').open('a+b') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                yield folder
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)

    def lookup(self, case, binding, *, validator=None):
        folder = self.folder(case, binding)
        path = folder / 'manifest.json'
        if not path.exists():
            return None
        item = read_json(path)
        if (item.get('schema') != self.SCHEMA or item.get('case') != case.as_dict()
                or item.get('binding') != binding or item.get('status') not in self.READY):
            raise BankError('SCENE_BANK_BINDING_MISMATCH')
        for artifact, expected in item['artifacts'].items():
            if not Path(artifact).is_file() or digest(artifact) != expected:
                raise BankError('SCENE_BANK_ARTIFACT_CHANGED: ' + Path(artifact).name)
        scene = read_json(item['scenario'])
        if validator is None:
            from .generation import validate_scene
            validator = validate_scene
        if not validator(scene, item):
            raise BankError('SCENE_BANK_CERTIFICATE_INVALID')
        return item

    def resolve(self, case, binding, generate, *, validator=None):
        with self.lease(case, binding) as folder:
            cached = self.lookup(case, binding, validator=validator)
            if cached is not None:
                return cached
            attempts = sorted(folder.glob('attempt_*'))
            attempt = folder / f'attempt_{len(attempts)+1:03d}'
            attempt.mkdir(exist_ok=False)
            try:
                result = generate(case, attempt)
                if result.get('status') not in self.READY:
                    write_json(attempt / 'failure.json', dict(timestamp=timestamp(), **result))
                    return result
                artifacts = {str(Path(p).resolve()): digest(p) for p in result['artifact_paths']}
                item = dict(schema=self.SCHEMA, case=case.as_dict(), binding=binding,
                    status=result['status'], scenario=str(Path(result['scenario']).resolve()),
                    snapshot=str(Path(result['snapshot']).resolve()),
                    program=str(Path(result['program']).resolve()), artifacts=artifacts,
                    timestamp=timestamp(), attempt=str(attempt))
                if not (validator or __import__('collision_guardian.generation', fromlist=['validate_scene']).validate_scene)(read_json(item['scenario']), item):
                    raise BankError('GENERATED_SCENE_INVALID')
                write_json(folder / 'manifest.json', item, exclusive=True)
                return item
            except Exception as exc:
                write_json(attempt / 'failure.json', dict(status='GENERATION_ERROR',
                    error_type=type(exc).__name__, reason=str(exc)[:300], timestamp=timestamp()))
                raise
