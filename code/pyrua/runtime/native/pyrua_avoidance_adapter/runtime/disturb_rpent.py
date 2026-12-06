
import importlib.util
import os
from pathlib import Path

_path = Path(__file__).resolve().parents[1]/'reference/pyrua/disturb_rpent.py'
_spec = importlib.util.spec_from_file_location('_original_pyrua_disturbance', _path)
_native = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_native)


def hook_reset(env):
    _native.hook_reset(env)
    if os.environ.get('AVOIDANCE_ARM') == '1':
        from avoidance.worker import install_worker
        install_worker(env)


def hook_step(env, obs):
    _native.hook_step(env, obs)
