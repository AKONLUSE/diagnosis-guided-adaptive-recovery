




from __future__ import annotations
from functools import wraps
import json
import math
import os
from pathlib import Path
import sys
import threading
import time
from collision_guardian.tape import ProgramTape, TapeModel, _SCOPE


def _json_safe(value):
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if hasattr(value, 'tolist'):
        return _json_safe(value.tolist())
    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)
    if value is None or isinstance(value, (str, int, bool)):
        return value
    if isinstance(value, Path):
        return str(value)
    return str(value)


class ToolEventWriter:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.touch(exist_ok=True)
        self.lock = threading.Lock()

    def write(self, event, **fields):
        row = dict(event=event, monotonic_s=time.monotonic(), **fields)
        with self.lock, self.path.open('a') as stream:
            stream.write(json.dumps(_json_safe(row), default=str,
                                    allow_nan=False)+'\n')
            stream.flush()
            os.fsync(stream.fileno())


def _elapsed(client):
    try:
        return int(client.call('env.elapsed_steps', timeout_s=30))
    except Exception:
        try:
            value = client.elapsed_steps
            return int(value() if callable(value) else value)
        except Exception:
            return None


def planner_snapshot(instances):
    if not instances:
        return dict(native_step=None)
    client = instances[-1].env._client
    if os.environ.get('AVOIDANCE_ARM') == '1':
        return client.call('env.avoidance_state', timeout_s=30)
    return dict(native_step=_elapsed(client))


def install_recording(tape, events):
    from robots.libero.tools import LiberoPrimitives
    original_init = LiberoPrimitives.__init__
    instances = []
    def init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        self.model = TapeModel(self.model)
        instances.append(self)
    LiberoPrimitives.__init__ = init
    for name in ('move_to','move_pose','pi0_pick','pi0_doubled','rotate_wrist','rotate_pitch',
                 'release','set_gripper','segment'):
        native = getattr(LiberoPrimitives, name)
        @wraps(native)
        def method(self, *args, _name=name, _native=native, **kwargs):
            import inspect
            bound = inspect.signature(_native).bind(self, *args, **kwargs)
            parameters = {k:v for k,v in bound.arguments.items() if k != 'self'}
            if _SCOPE.get() is not None:
                return _native(self, *args, **kwargs)
            command_id = getattr(self, '_collision_tool_command_id', 0)+1
            self._collision_tool_command_id = command_id
            step_start = _elapsed(self.env._client)
            events.write('TOOL_CALL', command_id=command_id, name=_name,
                         parameters=parameters, native_step_start=step_start,
                         wall_time_s=time.time())
            with tape.recording(_name, parameters):
                call = self.env._client.call
                command_started = False
                try:
                    call('env.program_command_start',
                         kwargs={'name':_name,'parameters':parameters})
                    command_started = True
                    result = _native(self, *args, **kwargs)
                    events.write('TOOL_RETURNED', command_id=command_id, name=_name,
                                 result=result,
                                 native_step_start=step_start,
                                 native_step_end=_elapsed(self.env._client),
                                 wall_time_s=time.time())
                    return result
                except BaseException as exc:
                    events.write('TOOL_EXCEPTION', command_id=command_id, name=_name,
                                 error_type=type(exc).__name__, error=str(exc)[:500],
                                 native_step_start=step_start,
                                 native_step_end=_elapsed(self.env._client),
                                 wall_time_s=time.time())
                    raise
                finally:
                    if command_started:
                        try:
                            call('env.program_command_end',
                                 kwargs={'goal':parameters.get('xyz')})
                        except Exception as exc:
                            events.write('PROGRAM_COMMAND_END_ERROR',
                                         command_id=command_id, name=_name,
                                         error_type=type(exc).__name__,
                                         error=str(exc)[:500], wall_time_s=time.time())
        setattr(LiberoPrimitives, name, method)
    return instances


def install_recovery(events):
    
    if os.environ.get("AVOIDANCE_ARM") == "1":
        import guardian_avoidance_rpent

        managers = guardian_avoidance_rpent.install()
        if os.environ.get("GUARDIAN_ARM") == "1":
            events.write("GUARDIAN_RECOVERY_ARMED", guardian_arm="original-guardian",
                         avoidance_arm="1", combined=True,
                         table_z_m=float(os.environ["GUARDIAN_TABLE_Z"]))
        events.write(
            "COLLISION_GUARDIAN_ARMED",
            guardian_arm=os.environ.get("GUARDIAN_ARM"),
            avoidance_arm="1",
            detector=os.environ.get("AVOIDANCE_DETECTOR", "gmo-v2"),
            calibration=os.environ.get("AVOIDANCE_CALIBRATION"),
            output=os.environ.get("AVOIDANCE_OUT"),
        )
        return managers
    if os.environ.get("GUARDIAN_ARM") != "1":
        return None
    try:
        table_z = float(os.environ.get("GUARDIAN_TABLE_Z", "0.9"))
    except ValueError as exc:
        raise SystemExit("GUARDIAN_TABLE_Z must be finite") from exc
    if not math.isfinite(table_z):
        raise SystemExit("GUARDIAN_TABLE_Z must be finite")

    from guardian_avoidance_rpent import load_legacy
    from collision_guardian.legacy_support import install as install_support_frame

    legacy = install_support_frame(load_legacy(), table_z)
    events.write(
        "GUARDIAN_RECOVERY_ARMED",
        guardian_arm="original-guardian",
        avoidance_arm="disabled",
        table_z_m=table_z,
        support_frame_adapter=abs(table_z - 0.9) > 1e-6,
    )
    return legacy


def main():
    if '--record-program' not in sys.argv:
        raise SystemExit('use --record-program FILE followed by native rpent arguments')
    index = sys.argv.index('--record-program')
    path = Path(sys.argv[index+1]).resolve()
    del sys.argv[index:index+2]
    tape = ProgramTape()
    events = ToolEventWriter(path.parent/'tool_events.jsonl')
    events.write('RECORDING_START', program=str(path), pid=os.getpid())
    from collision_guardian.glm_transport import install_main_transport
    install_main_transport()
    from collision_guardian.deepseek_transport import install_main_transport as install_deepseek_transport
    install_deepseek_transport()
    recovery = install_recovery(events)
    if os.environ.get("AVOIDANCE_ARM") == "1":
        from collision_guardian.grasp_recovery import install as install_endpoint_recovery

        install_endpoint_recovery()
        if os.environ.get("GUARDIAN_ARM") == "1":
            from collision_guardian.unified_recovery import install_final_pick_telemetry
            install_final_pick_telemetry()
        events.write(
            "BRIDGE_COLLISION_CONTRACT_ARMED",
            schema="bridge-original-goal-or-native-vla-v1",
            enabled=os.environ.get("AVOIDANCE_TASK_ENDPOINT", "1") == "1",
            manager_count=len(recovery or ()),
        )
        from collision_guardian.legacy_hold import install as install_hold_observation
        from robots.libero.tools import LiberoPrimitives
        install_hold_observation(LiberoPrimitives)
    instances = install_recording(tape, events)
    if os.environ.get('PYRUA_TRACE_PLANNER_REQUESTS') == '1':
        from collision_guardian.planner_trace import install as install_planner_trace
        def snapshot():
            return planner_snapshot(instances)
        install_planner_trace(path.parent/'planner_requests', events, snapshot)
    try:
        from rpent.cli.main import main as native_main
        sys.argv[0] = 'rpent'
        result = native_main()
        events.write('RECORDING_AGENT_RETURNED', returncode=result,
                     wall_time_s=time.time())
    finally:
        try:
            tape.save(path)
            events.write('PROGRAM_SAVED', program=str(path), wall_time_s=time.time())
        except BaseException as exc:
            events.write('PROGRAM_SAVE_ERROR', error_type=type(exc).__name__,
                         error=str(exc)[:500], wall_time_s=time.time())
            raise
        finally:
            if instances:
                try:
                    instances[-1].env._client.call(
                        'env.record_finish', kwargs={'program':str(path)},
                        timeout_s=300)
                    events.write('RECORD_FINISHED', wall_time_s=time.time())
                except BaseException as exc:
                    events.write('RECORD_FINISH_ERROR',
                                 error_type=type(exc).__name__,
                                 error=str(exc)[:500], wall_time_s=time.time())


if __name__ == '__main__':
    main()
