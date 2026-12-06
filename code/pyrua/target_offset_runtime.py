
from functools import wraps
import json
from pathlib import Path

from collision_guardian.vendor.encore.tools.private_sim_state import (
    capture_integration_state,
    restore_integration_state,
)


KIND = 'target_xy_offset'
PENETRATION_TOLERANCE_M = .0001


def attach(injector, out):
    original = injector.teleport
    out = Path(out)

    @wraps(original)
    def teleport(info, xyz, zero_vel=True):
        sim = injector.sim()
        before = injector.target_contacts(info)
        state = capture_integration_state(sim)
        accepted = False
        try:
            if not original(info, xyz, zero_vel=zero_vel):
                return False
            penetration = min(
                (depth for pair, depth in injector.target_contacts(info).items()
                 if depth < min(0., before.get(pair, 0.)) - PENETRATION_TOLERANCE_M),
                default=0.,
            )
            if penetration:
                with (out/'disturbance.jsonl').open('a') as log:
                    log.write(json.dumps(dict(event='target_xy_offset_candidate_rejected',
                        step=int(injector.step), reason='NEW_CONTACT_PENETRATION',
                        penetration_m=-penetration))+'\n')
                return False
            accepted = True
            return True
        finally:
            if not accepted:
                restore_integration_state(sim, state)

    injector.teleport = teleport
    return injector


def install():
    from collision_guardian import unified_disturbances

    original = unified_disturbances.install
    if getattr(original, '_target_offset_adapter', False):
        return

    @wraps(original)
    def install_disturbance(robot, config, out):
        injector = original(robot, config, out)
        if config['kind'] == KIND and injector is not None:
            attach(injector, out)
        return injector

    install_disturbance._target_offset_adapter = True
    unified_disturbances.install = install_disturbance
