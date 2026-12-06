
from __future__ import annotations
from contextlib import nullcontext
import copy
import json
from pathlib import Path
import time
from types import SimpleNamespace
import numpy as np
from .common import read_json, write_json, digest
from .native import NativeConfig, NativeRobot
from .tape import ProgramTape, TapeModel


def metadata(config, program, snapshot):
    cfg = read_json(config)
    data = dict(schema='encore-private-program-reference-v1',
        seed=cfg['libero']['seed'], language=cfg['libero']['language'],
        horizon=cfg['libero']['horizon'], episode_timeout_s=1200,
        config=str(Path(config).resolve()), program=str(Path(program).resolve()),
        snapshot=str(Path(snapshot).resolve()), bddl=cfg['libero']['bddl_file'])
    for key in ('program', 'bddl', 'config', 'snapshot'):
        data[key+'_sha256'] = digest(data[key])
    return data


class EvidenceSession:
    def __init__(self, robot, out, *, scenario=None, private_candidate=False,
                 live_config=None):
        from .vendor.encore.tools.collision_scenarios import state_fingerprint
        from .vendor.encore.tools.floating_board_detection import DetectionRuntime
        self.robot, self.out = robot, Path(out)
        self.out.mkdir(parents=True, exist_ok=True)
        write_json(self.out/'initial_pair.json', dict(fingerprint=state_fingerprint(robot)))
        object_board = scenario is not None and scenario.get('schema') in (
            'pyrua-object-trajectory-board-v1', 'pyrua-transport-board-v3',
            'pyrua-ab-midpoint-board-v1')
        if live_config is None:
            self.session = DetectionRuntime(
                robot,
                self.out,
                injected=scenario is not None and not object_board,
                scenario=None if object_board else scenario,
                detector='xyz-v1',
                observe_only=True,
                private_candidate=private_candidate,
            )
        else:
            if scenario is not None or private_candidate:
                raise ValueError('LIVE_INJECTION_CONFLICTS_WITH_FIXED_SCENARIO')
            from .live_runner import LiveEvidenceRuntime
            self.session = LiveEvidenceRuntime(robot, self.out, live_config)

        self.object_recorder = None
        if getattr(robot.cfg, 'object_trajectory_reference', False):
            from .object_trajectory import ReferenceRecorder
            self.object_recorder = ReferenceRecorder(robot, self.session, self.out)
        if object_board:
            if scenario['schema'] == 'pyrua-ab-midpoint-board-v1':
                from .ab_midpoint_board import MidpointBoardInjector
                injector = MidpointBoardInjector(robot, self.out, scenario, self.session.event)
            else:
                from .object_board_runtime import ObjectBoardInjector
                injector = ObjectBoardInjector(robot, self.out, scenario, self.session.event)
            self.session.injector = injector
            self.session.injected = True
            self.session.recorder.injected = True
            previous = getattr(robot, 'before_action', None)
            def before(action, context):
                if previous is not None:
                    previous(action, context)
                injector.before_action(action, context)
            robot.before_action = before
            if hasattr(injector, 'after_action'):
                previous_after = getattr(robot, 'after_action', None)
                def after(action, context, outcome):
                    if previous_after is not None:
                        previous_after(action, context, outcome)
                    injector.after_action(action, context, outcome)
                robot.after_action = after

    def command(self, name, kwargs):
        if name not in ('move_to', 'move_pose'):
            return nullcontext()
        robot = self.robot
        goal = np.asarray(kwargs['xyz'], float)
        robot._grip_cmd = float(kwargs.get('gripper', -1.))
        rotation = None
        if any(kwargs.get(k) is not None for k in ('target_pitch','target_yaw')):
            from .runtime import Runtime
            dummy = SimpleNamespace(robot=robot)
            rotation = Runtime._rotation(dummy, kwargs)
        return self.session.motion(goal, rotation,
            kwargs.get('max_steps', 150 if name == 'move_pose' else 80)/robot.env.env.control_freq,
            'arm', name)

    def finish(self):
        try:
            injector=getattr(self.session,'injector',None)
            finalize=getattr(injector,'finalize',None)
            if finalize is not None:finalize()
            return self.session.finish()
        finally:
            if self.object_recorder is not None:
                self.object_recorder.close()
            injector=getattr(self.session,'injector',None)
            audit=getattr(injector,'audit',None)
            if audit is not None:
                audit.close()
            close = getattr(injector, 'close', None)
            if close is not None:
                close()


def make_clients(vla_endpoint=None, sam3_endpoint=None):
    from .rpc import make_rpc_client
    from rpent.utils.vla_client import VLAClient
    from rpent.utils.sam3_client import Sam3Client
    return (VLAClient(make_rpc_client(vla_endpoint)) if vla_endpoint else None,
            Sam3Client(make_rpc_client(sam3_endpoint)) if sam3_endpoint else None)


def execute_program(robot, tape, evidence, *, legacy=None, artifacts=False):
    prim = robot.prim
    toolkit = SimpleNamespace(_primitives=prim)
    step_idx = 0
    attempted = completed = 0
    command_ids = []
    if artifacts:
        from robots.libero.tools import dump_state
        dump_state(prim, str(evidence.out), step_idx=0, log=None)
        
        
        from contextlib import contextmanager
        from rpent.utils.logging import get_output_dir,init_output_dir
        @contextmanager
        def sensor_scope():
            folder=evidence.out/'collision'/'hold_observations'/f'step_{robot.sim_steps:05d}'
            if not (folder/'states.json').is_file():
                dump_state(prim,str(folder),step_idx=0,log=None)
            previous=get_output_dir()
            init_output_dir(folder)
            try:
                yield
            finally:
                init_output_dir(previous)
        robot.sensor_evidence_scope=sensor_scope
    try:
        for row in tape.data['commands']:
            if robot.terminated:
                break
            attempted += 1
            command_ids.append(row.get('id'))
            name, kwargs = row['name'], copy.deepcopy(row['kwargs'])
            if name in ('pi0_pick', 'pi0_doubled'):
                kwargs['max_chunks'] = min(int(kwargs.get('max_chunks', 24)), len(row['vla_chunks']))
            def invoke(method, **args):
                nonlocal step_idx
                start = robot.get_cartesian()
                with tape.replaying(row), evidence.command(method, args):
                    result = getattr(prim, method)(**args)
                    if method in ('move_to', 'move_pose'):
                        robot._report(start, np.asarray(args['xyz']), result)
                if artifacts and method != 'segment':
                    step_idx += 1
                    dump_state(prim, str(evidence.out), step_idx=step_idx,
                        log=dict(command=dict(action=method, **args), result=result, elapsed_s=0.))
                return result
            if legacy is not None and name != 'segment':
                legacy.wrap_step(invoke, toolkit, name, **kwargs)
                runtime=getattr(robot,'collision_runtime',None)
                if runtime is not None and not robot.terminated and (name in ('pi0_pick','pi0_doubled','release','set_gripper') or (legacy.hold_verified and getattr(runtime,'_payload_cache',None) is not None and runtime._payload_cache[0]!=runtime.payload_version())):
                    runtime.cache_verified_payload()
            else:
                invoke(name, **kwargs)
            completed += 1
    finally:
        total = len(tape.data['commands'])
        evidence.execution_summary = dict(
            tape_commands=total, attempted_commands=attempted,
            completed_commands=completed,
            command_ids=command_ids,
            command_coverage=(1. if total == 0 else completed/total))
    return evidence.execution_summary


def _replay_mode_policy(*, combined, collision_only, calibration):
    if combined and collision_only:
        raise ValueError('combined and collision_only are mutually exclusive')
    return dict(
        legacy=bool(combined),
        collision_runtime=bool(combined or collision_only or calibration is not None),
        passive=not (combined or collision_only),
        artifacts=bool(combined or collision_only),
        name=('original_plus_collision' if combined else 'collision_only' if collision_only
              else 'passive_detector' if calibration is not None else 'bare'))


def replay(config, program, snapshot, out, *, scenario=None, combined=False,
           collision_only=False, calibration=None, vla_endpoint=None,
           sam3_endpoint=None, private_candidate=False, injection_config=None):
    from .vendor.encore.tools.collision_scenarios import restore_snapshot
    from .runtime import Runtime, ControlTransferred
    out = Path(out)
    mode = _replay_mode_policy(combined=combined, collision_only=collision_only,
                               calibration=calibration)
    out.mkdir(parents=True, exist_ok=False)
    from rpent.utils.logging import init_output_dir
    init_output_dir(out)
    cfg = NativeConfig.load(config)
    live_config = None
    if injection_config is not None:
        from .step_injection import load_injection_config
        if scenario is not None or calibration is not None or combined or collision_only:
            raise ValueError('LIVE_REPLAY_CONFLICT')
        live_config = load_injection_config(injection_config)
    robot = NativeRobot(cfg)
    evidence = runtime = None
    result = dict(benchmark_success=False, program_returncode=0, error=None, program_error=None,
                  replay_mode=mode['name'],
                  scenario_sha256=scenario.get('sha256') if scenario else None,
                  program_sha256=digest(program), snapshot_sha256=digest(snapshot))
    import os
    if calibration is not None and os.environ.get('PYRUA_COLLISION_ALLOW_FOREIGN_CALIBRATION') == '1':
        result['calibration_mode'] = 'BORROWED_FOREIGN_OVERRIDE'
        result['calibration_source'] = os.environ.get('PYRUA_COLLISION_CALIBRATION_SOURCE','unspecified')
        result['formal_pyrua_40_20'] = False
        result['calibration_model_identity_overridden'] = True
    started = time.monotonic()
    try:
        restore_snapshot(robot, snapshot)
        tape = ProgramTape.load(program)
        legacy = None
        if combined:
            import os
            os.environ['GUARDIAN_ARM'] = '1'
            from guardian_avoidance_rpent import load_legacy
            legacy = load_legacy()
        elif collision_only:
            import os
            os.environ['GUARDIAN_ARM'] = '0'
        model, sam = make_clients(vla_endpoint, sam3_endpoint)
        prim = robot.bind_primitives(model=TapeModel(model), sam3_client=sam)
        if legacy is not None:
            legacy.prim = prim
            from .legacy_support import install as install_support
            install_support(legacy,robot.table_z)
        evidence = EvidenceSession(
            robot,
            out,
            scenario=scenario,
            private_candidate=private_candidate,
            live_config=live_config,
        )
        if mode['collision_runtime']:
            if not calibration:
                raise ValueError('PYRUA_GMO_CALIBRATION_REQUIRED')
            if scenario is not None and scenario.get('schema') in ('pyrua-object-trajectory-board-v1','pyrua-transport-board-v3') and collision_only:
                from .object_guardian import Runtime as ObjectGuardianRuntime
                runtime = ObjectGuardianRuntime(robot, out/'collision', calibration)
            else:
                runtime = Runtime(robot, out/'collision', calibration, legacy=legacy,
                                  passive=mode['passive'])
        write_json(out/'private_program_metadata.json', metadata(config, program, snapshot))
        try:
            execute_program(robot, tape, evidence, legacy=legacy, artifacts=mode['artifacts'])
        except ControlTransferred as exc:
            result['control_transferred'] = str(exc)
        finally:
            summary = getattr(evidence, 'execution_summary', None)
            if summary is not None:
                result.update(summary)
        result['benchmark_success'] = bool(robot.env.check_success())
        if live_config is not None:
            result['injection_mode'] = live_config.mode
            result['injection_config_sha256'] = live_config.sha256
    except Exception as exc:
        result.update(program_returncode=1, error=type(exc).__name__, program_error=str(exc)[:300])
    finally:
        if runtime is not None:
            runtime.close()
        if evidence is not None:
            try:
                summary = evidence.finish()
                injection = summary.get('injection') or {}
                result.update(injection_placed=bool(injection.get('placed')),
                    first_contact_step=injection.get('first_contact_step'),
                    injection_status=injection.get('status'), diagnostic=summary)
                write_json(out/'private_injection_summary.json', injection)
            except Exception as exc:
                result.update(artifact_error=type(exc).__name__, video_error=str(exc)[:200])
        result.update(sim_steps=robot.sim_steps, observed_session_s=time.monotonic()-started,
                      initial_fingerprint=read_json(out/'initial_pair.json').get('fingerprint') if (out/'initial_pair.json').exists() else None)
        from .outcome import macros
        result['macros'] = macros(out)
        if runtime is not None and hasattr(runtime, 'summary'):
            result['object_guardian'] = runtime.summary()
            result['macros']['collision_transactions'] = result['object_guardian']['collision_transactions']
        with (out/'results.jsonl').open('x') as stream:
            stream.write(json.dumps(result)+'\n')
        robot.shutdown()
    return result


def run_private_control(meta, candidate_file, out):
    
    started = time.monotonic()
    result = replay(meta['config'], meta['program'], meta['snapshot'], out,
                    scenario=read_json(candidate_file), private_candidate=True)
    return dict(returncode=result['program_returncode'], elapsed_s=time.monotonic()-started,
                started_monotonic_s=started, finished_monotonic_s=time.monotonic())
