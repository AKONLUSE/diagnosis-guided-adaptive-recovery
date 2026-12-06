
from functools import wraps


def install_final_pick_telemetry(primitive_class=None, legacy=None):
    if primitive_class is None:
        from robots.libero.tools import LiberoPrimitives
        primitive_class = LiberoPrimitives
    if legacy is None:
        import guardian_avoidance_rpent
        legacy = guardian_avoidance_rpent._LEGACY
    if legacy is None:
        raise RuntimeError('UNIFIED_LEGACY_GUARDIAN_NOT_INSTALLED')
    for name in ('pi0_pick', 'pi0_doubled'):
        native = getattr(primitive_class, name)
        if getattr(native, '_unified_final_telemetry', False):
            continue
        @wraps(native)
        def invoke(self, *args, _native=native, **kwargs):
            result = _native(self, *args, **kwargs)
            legacy.last_pick = result
            return result
        invoke._unified_final_telemetry = True
        setattr(primitive_class, name, invoke)
