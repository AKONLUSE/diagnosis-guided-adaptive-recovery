
from pathlib import Path
import json
import time
import numpy as np
from .common import Case, write_json, read_json
from .cli import catalog
from .native import NativeRobot, NativeConfig
from .tape import ProgramTape, TapeModel
from .evaluator import EvidenceSession, execute_program, replay, metadata


def run(out):
    from .vendor.encore.tools.collision_video_quality import enable_render_context_guard
    from .vendor.encore.tools.collision_scenarios import save_snapshot, restore_snapshot, state_fingerprint
    from .vendor.bridge.guardian_gmo_stream import GMOStream
    from .vendor.encore.tools.injection_rrt import JointCollisionWorld, RRTConnect
    from .vendor.encore.tools.floating_board_detours import scene_contacts
    enable_render_context_guard()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    case, cfg = catalog(Case('libero_goal',0,51,700))
    config = out/'config.json'
    write_json(config,cfg)
    robot = NativeRobot(NativeConfig.load(config))
    evidence = stream = None
    results = dict(scope='real native physics interfaces; synthetic program, not full task recovery',
                   official_task_success_claimed=False, checks={})
    try:
        prim = robot.bind_primitives(model=TapeModel())
        snapshot = out/'private_initial_snapshot.json'
        save_snapshot(robot,snapshot)
        from .vendor.encore.tools.collision_injection_strict import activation_state,validate_activation_binding
        context=dict(command_id=1,source='move_to',start=robot.get_cartesian().tolist(),
            goal=(robot.get_cartesian()+[.22,0.,.025]).tolist(),rotation=None,seconds=4.,
            gripper_command=-1.,step_start=0)
        expected_activation=activation_state(robot,context,0)
        binding_folder=out/'strict_activation_fixture';binding_folder.mkdir()
        write_json(binding_folder/'private_activation_state.json',expected_activation)
        qpos = robot.env.env.sim.data.qpos.copy()
        step, stamp = robot.sim_steps, float(robot.env.env.sim.data.time)
        frames = robot._collision_sensor_rig.capture()
        results['checks']['four_view_no_physics'] = bool(len(frames)==4 and robot.sim_steps==step and
            float(robot.env.env.sim.data.time)==stamp and np.array_equal(robot.env.env.sim.data.qpos,qpos))
        results['cameras'] = [dict(camera=f.camera,rgb_shape=list(f.rgb.shape)) for f in frames]
        start = prim._last_obs_eef_pos.copy()
        goal = start+np.array([.22,0.,.025])
        tape = ProgramTape(dict(schema=ProgramTape.SCHEMA,commands=[dict(id=1,name='move_to',
            kwargs=dict(xyz=goal.tolist(),max_steps=80,gripper=-1.,tol=.006),vla_chunks=[])]))
        program = out/'program.json'
        tape.save(program)
        reference = out/'reference'
        evidence = EvidenceSession(robot,reference)
        stream = GMOStream(robot, out, raw_only=True)
        execute_program(robot,tape,evidence)
        trace_meta = stream.close()
        stream = None
        results['checks']['raw_gmo_samples'] = trace_meta['samples'] > 0
        results['motor'] = trace_meta
        with np.load(out/'motor_trace.npz',allow_pickle=False) as motor:
            results['checks']['motor_2ms'] = bool(np.allclose(np.diff(motor['time_s']),.002,atol=1e-8))
            results['checks']['finite_motor'] = bool(np.isfinite(motor['residual_nm']).all())
        video = evidence.finish()
        evidence = None
        official = bool(robot.env.check_success())
        (reference/'results.jsonl').write_text(json.dumps(dict(benchmark_success=official,
            program_returncode=0,error=None,program_error=None))+'\n')
        write_json(reference/'private_program_metadata.json',metadata(config,program,snapshot))
        results['checks']['same_run_video'] = video['video_status']=='PASS'
        results['native_steps'] = robot.sim_steps
        results['final_dist_m'] = float(np.linalg.norm(goal-robot.get_cartesian()))
        restore_snapshot(robot,snapshot)
        results['checks']['snapshot_fingerprint'] = state_fingerprint(robot)==read_json(snapshot)['fingerprint']
        allowed = {tuple(sorted(c['bodies'])) for c in scene_contacts(robot)}
        world = JointCollisionWorld(robot,[],allowed_pairs=allowed)
        q0 = np.asarray(robot.env.env.sim.data.qpos)[world.qpos_ids]
        rng = np.random.default_rng(700)
        planner = RRTConnect(world.lower,world.upper,world.valid,rng,step=.25,resolution=.025,
                             max_samples=2500,timeout_s=8.)
        solution = planner.solve(q0,np.clip(q0+.005,world.lower,world.upper))
        results['checks']['independent_rrt_native_model'] = solution.solved
    finally:
        if stream is not None:stream.close()
        if evidence is not None:evidence.finish()
        robot.shutdown()
    probe=NativeRobot(NativeConfig.load(config))
    try:
        restore_snapshot(probe,snapshot)
        actual=activation_state(probe,context,0)
        binding=validate_activation_binding(dict(certification={'control_folder':str(binding_folder)}),actual)
        results['checks']['strict_activation_snapshot_binding']=binding['matched']
        write_json(out/'STRICT_BINDING_FIXTURE.json',dict(scope='ABI fixture, not task certification',**binding))
    finally:
        probe.shutdown()
    replay_result = replay(config,program,snapshot,out/'frozen_replay')
    results['checks']['frozen_replay_normal_exit'] = replay_result.get('program_returncode')==0 and not replay_result.get('artifact_error')
    original = np.load(out/'reference/private_reference_states.npz',allow_pickle=False)
    repeated = np.load(out/'frozen_replay/private_reference_states.npz',allow_pickle=False)
    try:
        results['checks']['frozen_qpos_match'] = original['qpos'].shape==repeated['qpos'].shape and bool(np.allclose(original['qpos'],repeated['qpos'],atol=1e-6,rtol=0.))
        results['checks']['frozen_full_integration_match'] = all(original[k].shape==repeated[k].shape and np.allclose(original[k],repeated[k],atol=1e-6,rtol=0.) for k in original.files)
    finally:
        original.close();repeated.close()
    
    
    from .generation import generate_scene
    candidate_out = out/'generation'
    candidate_out.mkdir()
    generated = generate_scene(case,candidate_out,out/'reference')
    results['generation'] = generated
    results['checks']['source_fallback_executed'] = (candidate_out/'strict_failure.json').is_file()
    results['checks']['halfway_physical_contact'] = generated.get('status')=='BACKUP_VERIFIED_UNCERTIFIED'
    results['status'] = 'PASS' if all(results['checks'].values()) else 'FAIL'
    write_json(out/'PHYSICS_CHECK.json',results)
    if results['status']!='PASS':
        raise RuntimeError('PHYSICS_INTERFACE_CHECK_FAILED: '+str([k for k,v in results['checks'].items() if not v]))
    print(json.dumps(results,indent=2),flush=True)
    return results
