
import importlib.util
import os
from pathlib import Path
import sys
from weakref import WeakKeyDictionary

from avoidance.adapter import Adapter
from avoidance.config import Config
from avoidance import diagnostic_core

_MANAGERS = WeakKeyDictionary()
_INSTALLED = False
_LEGACY = None
_MANAGER_FACTORY = None
_REFERENCE_MODULE = None


def manager_for(prim):
    
    if not _INSTALLED or _MANAGER_FACTORY is None:
        raise RuntimeError("collision Guardian is not installed")
    return _MANAGER_FACTORY(prim)


def legacy_module():
    global _REFERENCE_MODULE
    if _REFERENCE_MODULE is not None:
        return _REFERENCE_MODULE
    path = Path(__file__).resolve().parent/'reference/pyrua/guardian_rpent.py'
    spec = importlib.util.spec_from_file_location('_pyrua_guardian_reference',path)
    module = importlib.util.module_from_spec(spec)
    
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    
    for name in ('Limits','ObjectEvidence','Region','Context','Diagnosis','GenericDiagnoser'):
        setattr(module,name,getattr(diagnostic_core,name))
    _REFERENCE_MODULE = module
    return module


def load_legacy():
    from collision_guardian.legacy_compat import install as install_legacy_compat
    return install_legacy_compat(legacy_module().install())


def install(*, primitive_class=None, legacy=None, config=None, planner_factory=None):
    global _INSTALLED, _LEGACY, _MANAGER_FACTORY
    if _INSTALLED:
        return _MANAGERS
    if primitive_class is None:
        if os.environ.get('GUARDIAN_ARM') == '1':
            _LEGACY = load_legacy()
            if os.environ.get('GUARDIAN_TABLE_Z') is not None:
                from collision_guardian.legacy_support import install as install_support
                _LEGACY = install_support(_LEGACY, float(os.environ['GUARDIAN_TABLE_Z']))
        from robots.libero.tools import LiberoPrimitives
        primitive_class = LiberoPrimitives
    if legacy is not None:
        _LEGACY = legacy
    cfg = config or Config.from_env()
    if os.environ.get('AVOIDANCE_ARM','1') != '1' or cfg.detector == 'off':
        return _MANAGERS
    cls = primitive_class
    move, pose, step, reset = cls.move_to, cls.move_pose, cls._step_env, cls.reset

    def manager(prim):
        if prim not in _MANAGERS:
            kwargs = dict(config=cfg,legacy=_LEGACY)
            if os.environ.get('AVOIDANCE_TASK_ENDPOINT', '1') == '1':
                from collision_guardian.grasp_recovery import runtime_for
                kwargs['endpoint_recovery'] = lambda owner, alarm, xyz, options, pose: (
                    runtime_for(prim).motion(owner, alarm, xyz, options, pose)
                )
            if planner_factory is not None:
                kwargs['planner_factory'] = planner_factory
            _MANAGERS[prim] = Adapter(prim,move,pose,**kwargs)
        return _MANAGERS[prim]

    _MANAGER_FACTORY = manager

    def patched_step(self, action):
        m = manager(self)
        m.before_step()
        result = step(self, action)
        m.after_step()
        return result

    def patched_move(self, xyz, **kwargs):
        m = manager(self)
        return m.motion(move,xyz,kwargs)

    def patched_pose(self, xyz, **kwargs):
        m = manager(self)
        return m.motion(pose,xyz,kwargs,pose=True)

    def patched_reset(self):
        result = reset(self)
        _MANAGERS.pop(self,None)
        if _LEGACY is not None:
            _LEGACY.hold_verified = False
        manager_for(self)
        return result

    cls._step_env, cls.move_to, cls.move_pose, cls.reset = patched_step,patched_move,patched_pose,patched_reset
    _INSTALLED = True
    print('[avoidance] installed: native sensor boundary -> shared diagnosis -> retreat / over / left / right',flush=True)
    return _MANAGERS


def main():
    install()
    if os.environ.get('AVOIDANCE_ARM', '1') == '1' and Config.from_env().detector != 'off':
        from collision_guardian.legacy_hold import install as install_hold_observation
        from robots.libero.tools import LiberoPrimitives
        install_hold_observation(LiberoPrimitives)
    from rpent.cli.main import main as native_main
    sys.argv[0] = 'rpent'
    native_main()


if __name__ == '__main__':
    main()
