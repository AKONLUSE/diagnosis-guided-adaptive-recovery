
from __future__ import annotations

import numpy as np


def capture_integration_state(sim):
    import mujoco
    model = getattr(sim.model, '_model', sim.model)
    data = getattr(sim.data, '_data', sim.data)
    specification = mujoco.mjtState.mjSTATE_INTEGRATION
    result = np.empty(mujoco.mj_stateSize(model, specification), dtype=float)
    mujoco.mj_getState(model, data, result, specification)
    return result


def restore_integration_state(sim, state):
    import mujoco
    model = getattr(sim.model, '_model', sim.model)
    data = getattr(sim.data, '_data', sim.data)
    specification = mujoco.mjtState.mjSTATE_INTEGRATION
    
    
    values = np.asarray(state, dtype=float)
    if not values.flags.writeable:
        values = values.copy()
    if values.shape != (mujoco.mj_stateSize(model, specification),) or not np.isfinite(values).all():
        raise ValueError('PRIVATE_INTEGRATION_STATE_MISMATCH')
    mujoco.mj_setState(model, data, values, specification)
    sim.forward()
    
    
    mujoco.mj_setState(model, data, values, specification)
