import importlib.util
import os
import sys
import numpy as np


def run(api):
    sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
    import guardian
    spec=importlib.util.spec_from_file_location('frozen_task',os.environ['GD_GUARD_FROZEN'])
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    wrapped=guardian.wrap(api)
    wrapped._native_command_history=[]
    move0=wrapped.move;grip0=wrapped.grip
    def record_move(xyz,rotation=None,seconds=2.,arm=None):
        native=wrapped._origin=='PROGRAM'
        entry=dict(op='move',xyz=np.asarray(xyz,float).tolist(),seconds=float(seconds),
                   rotation=None if rotation is None else np.asarray(rotation,float).tolist(),
                   start_step=int(wrapped.api.steps())) if native else None
        try:return move0(xyz,rotation=rotation,seconds=seconds,arm=arm)
        finally:
            if entry is not None:
                entry.update(end_step=int(wrapped.api.steps()),actual_eef=np.asarray(wrapped.api.eef()).tolist(),
                             actual_rotation=np.asarray(wrapped.api.tool_rotation()).tolist(),gripper=wrapped.api.gripper())
                wrapped._native_command_history.append(entry)
    def record_grip(width_m,arm=None):
        native=wrapped._origin=='PROGRAM'
        entry=dict(op='grip',width=float(width_m),start_step=int(wrapped.api.steps()),
                   gripper_before=wrapped.api.gripper(),
                   release_eef=np.asarray(wrapped.api.eef()).tolist(),
                   rotation=np.asarray(wrapped.api.tool_rotation()).tolist()) if native else None
        try:return grip0(width_m,arm=arm)
        finally:
            if entry is not None:
                entry.update(end_step=int(wrapped.api.steps()),actual_eef=np.asarray(wrapped.api.eef()).tolist(),gripper=wrapped.api.gripper())
                wrapped._native_command_history.append(entry)
    wrapped.move=record_move;wrapped.grip=record_grip
    try:return module.run(wrapped)
    except guardian.RecoveryFailed as exc:
        api.log('recovery stopped: '+str(exc));return 'recovery-stop: '+str(exc)
    finally:
        try:wrapped.final_check()
        except guardian.RecoveryFailed as exc:api.log('final recovery stopped: '+str(exc))
