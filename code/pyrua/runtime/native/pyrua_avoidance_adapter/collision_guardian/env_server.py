




from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import threading
from .common import digest, read_json, timestamp, write_json


def adapt_avoidance_calibration(source, nominal_xml, out):
    
    source = Path(source)
    profile = read_json(source)
    if profile.get("backend") == "pyrua-rpent":
        if profile.get("nominal_xml") != nominal_xml:
            raise ValueError("GMO calibration robot model differs")
        return source, {
            "mode": "PYRUA_NATIVE",
            "source": str(source.resolve()),
            "source_sha256": digest(source),
            "runtime_profile": str(source.resolve()),
            "development_only": bool(profile.get("development_only")),
        }
    if os.environ.get("PYRUA_COLLISION_ALLOW_FOREIGN_CALIBRATION") != "1":
        raise ValueError(
            "foreign GMO calibration requires "
            "PYRUA_COLLISION_ALLOW_FOREIGN_CALIBRATION=1"
        )
    adapted = dict(profile)
    adapted.update(
        backend="pyrua-rpent",
        nominal_xml=nominal_xml,
        development_only=True,
        runtime_model_identity_adapted=True,
    )
    path = Path(out) / "borrowed_calibration_profile.json"
    write_json(path, adapted, exclusive=True)
    return path, {
        "mode": "BORROWED_FOREIGN_DEVELOPMENT_ONLY",
        "source": str(source.resolve()),
        "source_sha256": digest(source),
        "source_backend": profile.get("backend"),
        "runtime_profile": str(path.resolve()),
        "runtime_profile_sha256": digest(path),
        "development_only": True,
        "formal_pyrua_40_20": False,
    }


def install_avoidance_worker(robot, out):
    
    if os.environ.get("AVOIDANCE_DETECTOR") != "gmo-v2":
        raise ValueError("collision Guardian requires AVOIDANCE_DETECTOR=gmo-v2")
    source = os.environ.get("AVOIDANCE_PROFILE") or os.environ.get(
        "AVOIDANCE_CALIBRATION"
    )
    if not source:
        raise ValueError("collision Guardian requires AVOIDANCE_PROFILE")
    from avoidance.vendor.guardian_gmo_signals import MotorSignalTap

    tap = MotorSignalTap(robot)
    calibration, provenance = adapt_avoidance_calibration(
        source, tap.dynamics.xml, out
    )
    os.environ["AVOIDANCE_CALIBRATION"] = str(calibration)
    from avoidance.worker import WorkerMonitor

    monitor = WorkerMonitor(robot.env)
    if monitor.status != "READY":
        monitor.close()
        raise RuntimeError(
            "GMO_INPUT_UNAVAILABLE:"
            + str(monitor.error or "worker did not become ready")
        )
    robot._avoidance_monitor = monitor
    from .rgbd_payload import install as install_payload_observer
    install_payload_observer(robot, out)
    from .bridge_motion import install as install_motion_policy
    install_motion_policy(robot, out)
    provenance = dict(
        provenance,
        detector="gmo-v2",
        worker_session=monitor.session,
        worker_status=monitor.status,
    )
    write_json(Path(out) / "avoidance_calibration_provenance.json", provenance)
    return monitor, provenance


def close_avoidance_worker(robot):
    from .bridge_motion import close as close_motion_policy
    close_motion_policy(robot)
    from .rgbd_payload import close as close_payload_observer
    close_payload_observer(robot)
    monitor = getattr(robot, "_avoidance_monitor", None)
    if monitor is not None:
        monitor.close()
        robot._avoidance_monitor = None


def configure_test_board(robot):
    
    encoded = os.environ.get("AVOIDANCE_FIXTURE_BOARD")
    if encoded is None:
        return None
    if os.environ.get("AVOIDANCE_TEST_FIXTURE") != "1":
        raise ValueError("AVOIDANCE_FIXTURE_BOARD requires AVOIDANCE_TEST_FIXTURE=1")
    value = json.loads(encoded)
    if (
        not isinstance(value, list)
        or len(value) != 7
        or any(not isinstance(item, (int, float)) for item in value)
    ):
        raise ValueError("AVOIDANCE_FIXTURE_BOARD must be [x,y,z,qw,qx,qy,qz]")
    from .vendor.encore.tools.floating_board_scenarios import BODY

    sim = robot.env.env.sim
    body = int(sim.model.body_name2id(BODY))
    mocap = int(sim.model.body_mocapid[body])
    sim.data.mocap_pos[mocap] = value[:3]
    sim.data.mocap_quat[mocap] = value[3:]
    sim.forward()
    return dict(
        center_m=[float(item) for item in value[:3]],
        quat_wxyz=[float(item) for item in value[3:]],
    )


def build_facade(config, out, *, collect=False, injection_config=None,
                 collection_protocol=None, scenario=None, initial_snapshot=None,
                 board_policy=None):
    from rpent.utils.rpc import RpcFacade
    from .native import NativeConfig, NativeRobot
    from .evaluator import EvidenceSession, metadata
    from .vendor.encore.tools.collision_scenarios import save_snapshot, restore_snapshot
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    cfg = NativeConfig.load(config)
    if board_policy is not None and (board_policy != 'ab-midpoint-v1' or
            scenario is not None or collect or injection_config is not None or
            read_json(config).get('unified_disturbance') is not None):
        raise ValueError('MIDPOINT_BOARD_CONFLICTS_WITH_OTHER_INJECTION')
    if scenario is not None and (collect or injection_config is not None):
        raise ValueError('FIXED_SCENARIO_CONFLICTS_WITH_COLLECTION_OR_LIVE_INJECTION')
    scenario_path = None if scenario is None else Path(scenario).resolve()
    scenario = None if scenario_path is None else read_json(scenario_path)
    if collect and injection_config is not None:
        raise ValueError('COLLECT_CANNOT_ENABLE_LIVE_INJECTION')
    live_config = None
    if injection_config is not None:
        from .step_injection import load_injection_config
        live_config = load_injection_config(injection_config)
    robot = NativeRobot(cfg)
    robot.bind_primitives()
    if initial_snapshot is not None:
        restore_snapshot(robot, initial_snapshot)
        robot.prim.set_obs(robot.client.observation())
    if board_policy is not None:
        from .ab_midpoint_board import build_scene
        scenario = build_scene(robot)
    disturbance = None
    disturbance_config = read_json(config).get('unified_disturbance')
    if disturbance_config is not None:
        from .unified_disturbances import install as install_disturbance
        disturbance = install_disturbance(robot, disturbance_config, out)
    test_board = configure_test_board(robot)
    monitor = None
    avoidance_provenance = None
    if os.environ.get("AVOIDANCE_ARM") == "1":
        monitor, avoidance_provenance = install_avoidance_worker(robot, out)
    snapshot = out.parent/'private_initial_snapshot.json'
    save_snapshot(robot, snapshot)
    from .vendor.encore.tools.floating_board_scenarios import BODY, PARK
    inner = robot.env.env
    board_body = int(inner.sim.model.body_name2id(BODY))
    mocap_id = int(inner.sim.model.body_mocapid[board_body])
    parked_position = [float(value) for value in inner.sim.data.mocap_pos[mocap_id]]
    obstacle_parked = all(abs(a-b) <= 1e-6 for a, b in zip(parked_position, PARK))
    inherited = sorted(name for name in os.environ if name.startswith('DISTURB_'))
    collision_names = sorted(name for name in os.environ
                             if name.startswith('COLLISION_') and
                             name not in ('COLLISION_OWNED_GPU_PIDS',
                                          'COLLISION_GPU_OWNER_DIR'))
    environment_manifest = dict(
        schema=('pyrua-live-environment-v1' if live_config is not None or scenario is not None or disturbance_config is not None else
                'pyrua-clean-collection-environment-v1' if collect else
                'pyrua-clean-environment-v1'),
        clean=not bool(live_config or disturbance_config or scenario),
        fixed_scenario=None if scenario_path is None else str(scenario_path),
        fixed_scenario_sha256=None if scenario_path is None else digest(scenario_path),
        board_policy=board_policy,
        initial_snapshot=None if initial_snapshot is None else str(Path(initial_snapshot).resolve()),
        guardian_arm=os.environ.get('GUARDIAN_ARM'),
        avoidance_arm=os.environ.get('AVOIDANCE_ARM'),
        original_guardian_enabled=os.environ.get('GUARDIAN_ARM') == '1',
        collision_recovery_enabled=os.environ.get('AVOIDANCE_ARM') == '1',
        all_guardians_enabled=(os.environ.get('GUARDIAN_ARM') == '1' and os.environ.get('AVOIDANCE_ARM') == '1'),
        avoidance_geometry_source=os.environ.get('AVOIDANCE_GEOMETRY_SOURCE') if monitor is not None else None,
        endpoint_target_source=os.environ.get('AVOIDANCE_ENDPOINT_TARGET_SOURCE') if monitor is not None else None,
        avoidance_capture_profile='encore-four-view-rgbd-512' if monitor is not None else None,
        table_z_m=float(robot.table_z),
        unified_disturbance=disturbance_config,
        legacy_recovery_enabled=False,
        disturbance_environment_names=inherited,
        collision_environment_names=collision_names,
        gpu_owner_environment_names=[
            name for name in ('COLLISION_OWNED_GPU_PIDS',
                              'COLLISION_GPU_OWNER_DIR')
            if os.environ.get(name)
        ],
        obstacle_parked=obstacle_parked,
        obstacle_position_m=parked_position,
        parked_position_m=list(map(float, PARK)),
        active_events=int(
            live_config is not None
            and getattr(live_config, 'mode', None) != 'live-step-v1'
        ),
        injection_active=bool(live_config is not None or disturbance_config is not None),
        injection_mode=(scenario.get('schema') if scenario else live_config.mode if live_config else 'legacy-disturbance-v1' if disturbance_config else None),
        injection_config_sha256=None if live_config is None else live_config.sha256,
        recovery_enabled=False,
        collect_calibration=bool(collect),
        collection_protocol=collection_protocol if collect else None,
        injection_enabled=bool(live_config is not None or disturbance_config is not None or scenario is not None),
        avoidance_detector=(
            os.environ.get("AVOIDANCE_DETECTOR")
            if os.environ.get("AVOIDANCE_ARM") == "1"
            else None
        ),
        avoidance_worker_installed=monitor is not None,
        avoidance_worker_status=(
            None if monitor is None else monitor.status
        ),
        avoidance_calibration=avoidance_provenance,
        collision_recovery_contract='bridge-original-goal-or-native-vla-v1',
        semantic_endpoint_recovery_enabled=False,
        test_fixture_board=test_board,
        grasp_endpoint_recovery_enabled=False,
        chunk_collision_interruption_enabled=(
            os.environ.get("AVOIDANCE_ARM") == "1"
            and os.environ.get("AVOIDANCE_TASK_ENDPOINT", "1") == "1"
        ),
        endpoint_point_clearance_enabled=(
            os.environ.get("AVOIDANCE_ENDPOINT_POINT_CLEARANCE", "0") == "1"
        ),
        gt_endpoint_target_source=(
            monitor is not None
            and os.environ.get("AVOIDANCE_ENDPOINT_TARGET_SOURCE", "rgbd") == "gt"
        ),
        avoidance_gmo_threshold=None if monitor is None else monitor.alarm.threshold,
        collision_hold_source="rgbd-template-and-gripper-command" if monitor is not None else None,
    )
    manifest_name = 'live_environment.json' if live_config is not None or scenario is not None or disturbance_config is not None else 'clean_environment.json'
    write_json(out/manifest_name, environment_manifest)
    evidence = EvidenceSession(robot, out, live_config=live_config, scenario=scenario)
    motor = None
    collection_finalizer = None
    if collect:
        from .calibration_collection import CollectionFinalizer, ContactAuditor
        from .vendor.bridge.guardian_gmo_stream import GMOStream
        from .generation import implementation_binding

        auditor = ContactAuditor(robot, out / "calibration_contacts.jsonl")
        motor = GMOStream(robot, out, raw_only=True,
            context=lambda:None if evidence.session.current is None else evidence.session.current['context'],
            private_callback=auditor.observe)
        collection_finalizer = CollectionFinalizer(
            robot=robot,
            out=out,
            cfg=cfg,
            motor=motor,
            auditor=auditor,
            protocol=collection_protocol or os.environ.get(
                "PYRUA_COLLECTION_PROTOCOL", "pyrua-gmo-clean30-v1"),
            source_commit=os.environ.get(
                "PYRUA_COLLECTION_SOURCE_COMMIT", "UNKNOWN"),
            implementation_sha256=implementation_binding()["implementation_sha256"],
        )
        motor.progress_callback = collection_finalizer.progress
        robot._collection_finalizer = collection_finalizer

    class Facade(RpcFacade):
        def __init__(self):
            super().__init__()
            self.lock = threading.RLock()
            self.command = None
            self.finished = False

        def _dispatch(self, method, args, kwargs):
            if not method.startswith('env.'):
                raise ValueError('unknown environment method')
            with self.lock:
                name = method[4:]
                if name in ('step','chunk_step','reset','raw_obs','render_camera','get_camera_meta',
                            'get_task_language','cached_image','elapsed_steps'):
                    return getattr(robot.client, name)(*args, **kwargs)
                if name == 'get_env_meta':
                    return dict(suite=cfg.libero.suite, task=cfg.libero.task_id,
                                seed=cfg.libero.seed, max_episode_steps=cfg.libero.horizon)
                if name == 'program_command_start':
                    if self.command is not None:
                        raise RuntimeError('PROGRAM_COMMAND_ALREADY_ACTIVE')
                    self.command = evidence.command(kwargs['name'], kwargs['parameters'])
                    self.command.__enter__()
                    return {'started': True}
                if name == 'program_command_end':
                    if self.command is None:
                        raise RuntimeError('NO_PROGRAM_COMMAND')
                    current, self.command = self.command, None
                    if kwargs.get('goal') is not None:
                        import numpy as np
                        robot._report(robot.get_cartesian(), np.asarray(kwargs['goal']), {})
                    current.__exit__(None, None, None)
                    return {'ended': True}
                if name == 'record_finish':
                    if self.finished:
                        return {'finished': True}
                    close_avoidance_worker(robot)
                    program = Path(kwargs['program']).resolve()
                    write_json(out/'private_program_metadata.json', metadata(config, program, snapshot))
                    artifact_error = None
                    collection = None
                    if collection_finalizer is not None:
                        try:
                            collection = collection_finalizer.finalize(
                                complete=True)
                        except Exception as exc:
                            artifact_error = (
                                f'{type(exc).__name__}: {str(exc)[:300]}'
                            )
                    summary = {}
                    try:
                        summary = evidence.finish()
                    except Exception as exc:
                        artifact_error = f'{type(exc).__name__}: {str(exc)[:300]}'
                    result = dict(
                        schema=('pyrua-live-official-result-v1' if live_config is not None or scenario is not None or disturbance_config is not None else
                                'pyrua-clean-official-result-v1'),
                        benchmark_success=bool(robot.env.check_success()),
                        official_success=bool(robot.env.check_success()),
                        program_returncode=0,
                        program_completed=True,
                        completion_status='COMPLETE',
                        error=None,
                        program_error=None,
                        artifact_error=artifact_error,
                        sim_steps=robot.sim_steps,
                        first_success_step=robot.first_success_step,
                        termination_reason=robot.termination_reason,
                        video_status=summary.get('video_status'),
                        injection=summary.get('injection'),
                        live_summary_status=(
                            (summary.get('injection') or {}).get('status')
                            if live_config is not None else None),
                        collection=collection,
                        step_injection=summary.get('step_injection'),
                    )
                    injection_summary = summary.get('injection') or {}
                    step_injection_summary = summary.get('step_injection')
                    environment_manifest.update(
                        active_events=(1 if injection_summary.get('placed') else 0),
                        injection=summary.get('injection'),
                        step_injection=step_injection_summary,
                        injection_active=bool(injection_summary.get('placed')),
                        collection=collection,
                        completed_at=timestamp())
                    write_json(out/manifest_name, environment_manifest)
                    with (out/'results.jsonl').open('x') as stream:
                        import json
                        stream.write(json.dumps(result)+'\n')
                    self.finished = True
                    return dict(finished=True, **result)
                if name == 'collection_finalize':
                    if collection_finalizer is None:
                        raise RuntimeError('COLLECTION_NOT_ENABLED')
                    reason = kwargs.get('reason', 'collection_finalize_requested')
                    return collection_finalizer.finalize(
                        complete=False,
                        reason=str(reason)[:300],
                        invalidate=bool(kwargs.get('invalidate', False)),
                    )
                if name == 'avoidance_state':
                    active = getattr(robot, '_avoidance_monitor', None)
                    if active is None:
                        raise RuntimeError('AVOIDANCE_WORKER_NOT_INSTALLED')
                    packet = active.packet()
                    packet['native_step'] = int(robot.sim_steps)
                    from avoidance.retreat import recent_motion_world
                    packet['recent_motion_world'] = recent_motion_world(
                        robot._collision_history)
                    packet['horizon'] = int(cfg.libero.horizon)
                    packet['table_z'] = float(robot.table_z)
                    from .rgbd_payload import sensor_hold
                    packet['hold'] = sensor_hold(robot)
                    from .bridge_motion import profile
                    packet['motion_api'] = profile(robot)
                    return packet
                if name == 'avoidance_capture':
                    active = getattr(robot, '_avoidance_monitor', None)
                    if active is None:
                        raise RuntimeError('AVOIDANCE_WORKER_NOT_INSTALLED')
                    return robot.sensor_capture()
                if name == 'avoidance_phase':
                    active = getattr(robot, '_avoidance_monitor', None)
                    if active is None:
                        raise RuntimeError('AVOIDANCE_WORKER_NOT_INSTALLED')
                    if args:
                        if len(args) != 1 or kwargs:
                            raise ValueError('avoidance_phase accepts one phase')
                        phase = args[0]
                    else:
                        if set(kwargs) != {'phase'}:
                            raise ValueError('avoidance_phase requires phase')
                        phase = kwargs['phase']
                    return active.set_phase(phase)
                if name == 'avoidance_ack':
                    if set(kwargs) != {'event_id'}:
                        raise ValueError('avoidance_ack requires event_id')
                    return robot.client.acknowledge_gmo_event(kwargs['event_id'])
                if name == 'avoidance_gt_targets':
                    raise RuntimeError('GT_IS_PRIVATE_TO_INJECTION_AND_EVALUATION')
                if name == 'avoidance_geometry':
                    raise RuntimeError('GT_IS_PRIVATE_TO_INJECTION_AND_EVALUATION')
                raise ValueError('unknown environment method: '+name)
    return Facade(), robot


def main():
    parser = argparse.ArgumentParser(description='Dedicated PyRUA environment worker, retaining its public native RPC protocol.\n\nEvery chunk element executes the same boundary as a single env.step. Private\nsnapshots/contact audits are written locally and have no public RPC methods.\n')
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--collect', action='store_true')
    parser.add_argument('--collection-protocol')
    parser.add_argument(
        '--injection-mode',
        choices=['live-velocity-v1', 'live-step-v1'],
    )
    parser.add_argument('--injection-config', type=Path)
    parser.add_argument('--scenario', type=Path)
    parser.add_argument('--board-policy', choices=['ab-midpoint-v1'])
    parser.add_argument('--initial-snapshot', type=Path)
    parser.add_argument('--gpu', type=int, default=1)
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, required=True)
    parser.add_argument('--transport', default='http', choices=['http','stdio'])
    args = parser.parse_args()
    from .gpu import environment
    import os
    os.environ.update(environment(args.gpu))
    from .generation import require_implementation
    require_implementation(os.environ.get('PYRUA_COLLISION_EXPECTED_IMPLEMENTATION'))
    
    
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix='pyrua-env') as worker:
        if (args.injection_mode is None) != (args.injection_config is None):
            parser.error('--injection-mode and --injection-config must be supplied together')
        facade, robot = worker.submit(
            build_facade,
            args.config,
            args.out,
            collect=args.collect,
            injection_config=args.injection_config,
            collection_protocol=args.collection_protocol,
            scenario=args.scenario,
            initial_snapshot=args.initial_snapshot,
            board_policy=args.board_policy,
        ).result()
        dispatch = facade._dispatch
        facade._dispatch = lambda *call: worker.submit(dispatch,*call).result()
        try:
            facade.serve(transport=args.transport,host=args.host,port=args.port)
        finally:
            def shutdown():
                finalizer = getattr(robot, '_collection_finalizer', None)
                if finalizer is not None:
                    finalizer.finalize(
                        complete=False,
                        reason='environment_shutdown',
                    )
                close_avoidance_worker(robot)
                robot.shutdown()

            worker.submit(shutdown).result()


if __name__ == '__main__':
    main()
