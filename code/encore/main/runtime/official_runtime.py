import argparse
import hashlib
import importlib.metadata as metadata
import importlib.util
import json
import os
from pathlib import Path
import sys
import sysconfig

PYTHON = (3, 12, 14)
LOCK = 'dependencies/official-runtime-requirements.txt'
MODULES = ('robosuite', 'mujoco', 'numpy', 'scipy', 'torch', 'pydantic', 'zmq', 'transforms3d')
SOURCES = {'DIMURE_ENCORE_ROOT': ('dependencies/encore', 'heron'),
           'DIMURE_POSE_ROOT': ('dependencies/pose', None),
           'DIMURE_LIBERO_SOURCE': ('dependencies/libero_python', 'libero')}


def source_root(root=None):
    if root is not None:
        candidate = Path(root).resolve()
        if (candidate/LOCK).is_file():
            return candidate
        raise RuntimeError('official runtime lock missing: '+str(candidate/LOCK))
    candidates = list(Path(__file__).resolve().parents)
    if os.environ.get('DIMURE_ENCORE_ROOT'):
        candidates.append(Path(os.environ['DIMURE_ENCORE_ROOT']).resolve().parents[1])
    for candidate in candidates:
        if (candidate/LOCK).is_file():
            return candidate
    raise RuntimeError('cannot locate official runtime lock')


def check_runtime(root=None, *, graspvla=False):
    root = source_root(root)
    errors = []
    if sys.version_info[:3] != PYTHON:
        errors.append(f'Python {sys.version_info[:3]} != {PYTHON}')
    if sys.prefix == sys.base_prefix:
        errors.append('a dedicated virtual environment is required')
    for key in ('DIMURE_ROBOSUITE_SOURCE', 'DIMURE_RUNTIME_PYTHONPATH'):
        if os.environ.get(key):
            errors.append(key+' is unsupported; use the locked environment')
    policy = os.environ.get('DIMURE_POLICY_PYTHON')
    if policy and (not Path(policy).is_file() or
                   Path(policy).absolute().parent.parent.resolve() != Path(sys.prefix).resolve()):
        errors.append('DIMURE_POLICY_PYTHON must belong to the coordinator environment')
    lock = root/('dependencies/graspvla-runtime-requirements.txt' if graspvla else LOCK)
    expected = dict(line.strip().split('==') for line in lock.read_text().splitlines()
                    if line.strip() and not line.startswith('#'))
    actual = {}
    for name, required in expected.items():
        try:
            actual[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            actual[name] = None
        if actual[name] != required:
            errors.append(f'{name}: expected {required}, found {actual[name]}')
    sites = {Path(sysconfig.get_paths()[name]).resolve() for name in ('purelib', 'platlib')}
    origins = {}
    modules = ('torch', 'numpy', 'transformers', 'zmq', 'transforms3d') if graspvla else MODULES
    for name in modules:
        spec = importlib.util.find_spec(name)
        origin = Path(spec.origin).resolve() if spec and spec.origin else None
        origins[name] = str(origin) if origin else None
        if origin is None or not any(origin.is_relative_to(site) for site in sites):
            errors.append(f'{name} is shadowed or missing: {origin}')
    for key, (relative, module) in ({} if graspvla else SOURCES).items():
        wanted = (root/relative).resolve()
        configured = os.environ.get(key)
        if configured and Path(configured).resolve() != wanted:
            errors.append(key+' must use bundled source: '+str(wanted))
        if module:
            spec = importlib.util.find_spec(module)
            if spec and spec.origin and not Path(spec.origin).resolve().is_relative_to(wanted):
                errors.append(f'{module} resolves outside bundled source: {spec.origin}')
    if errors:
        raise RuntimeError('OFFICIAL_RUNTIME_MISMATCH:\n'+'\n'.join(errors))
    return dict(python=sys.version, executable=sys.executable, prefix=sys.prefix,
                base_prefix=sys.base_prefix, packages_checked=len(expected), versions=actual,
                module_origins=origins, source_root=str(root),
                role='graspvla' if graspvla else 'evaluator',
                lock_sha256=hashlib.sha256(lock.read_bytes()).hexdigest())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Fail before simulation if the original evaluator environment has drifted.')
    parser.add_argument('--quiet', action='store_true')
    parser.add_argument('--graspvla', action='store_true')
    args = parser.parse_args()
    result = check_runtime(graspvla=args.graspvla)
    if not args.quiet:
        print(json.dumps(result, indent=2))
