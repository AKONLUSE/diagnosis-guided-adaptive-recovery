





import argparse
import json
import os
from pathlib import Path
import sys

WORK = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(WORK), str(WORK.parent/'rpent'), str(WORK.parent/'vendor')]


def main():
    parser = argparse.ArgumentParser(description='Model-free physical comparison from a saved Guardian recovery state.\n\nReplay the exact previous over proposal and its endpoint. This is an execution\ndiagnostic, not a new Guardian evaluation or an official task-success result.\n')
    parser.add_argument('--source-run', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--task', type=int, choices=[0,2], required=True)
    parser.add_argument('--variant', choices=['legacy','bridge'], required=True)
    parser.add_argument('--gpu', type=int, default=1)
    args = parser.parse_args()
    from collision_guardian.gpu import environment
    os.environ.update(environment(args.gpu))
    import numpy as np
    from collision_guardian.native import NativeConfig, NativeRobot
    from collision_guardian.bridge_motion import install, close, execute_segmented
    from collision_guardian.common import read_json, write_json
    from collision_guardian.vendor.encore.tools.floating_board_scenarios import GeometryValidator
    from collision_guardian.vendor.encore.tools.floating_board_detours import NativeDetourValidator
    from collision_guardian.vendor.encore.tools.private_sim_state import capture_integration_state, restore_integration_state
    from collision_guardian.vendor.encore.tools.floating_board_detection import DualViewRecorder, clock_fields
    from collision_guardian.gt_state import grasp_state
    from types import SimpleNamespace

    source = args.source_run/'cases'/f'libero_spatial__t{args.task:02d}__s51'/'guardian'
    meta = read_json(source/'private_program_metadata.json')
    scene = read_json(source.parent/'scene.json')
    folder = next((source/'collision').glob('*/collision_001/over_*/geometry.json')).parent
    geometry, reply = read_json(folder/'geometry.json'), read_json(folder/'response.json')
    step = int(folder.name.split('_')[1])
    trace = [json.loads(s) for s in (source/'reference_steps.jsonl').read_text().splitlines()]
    index = next(i for i,r in enumerate(trace) if r['sim_steps']==step)
    args.out.mkdir(parents=True, exist_ok=False)
    robot = NativeRobot(NativeConfig.load(meta['config']))
    recorder = None
    result = dict(task=args.task, variant=args.variant, scope='motion execution only',
                  official_task_success_evaluated=False, frozen_proposal=str(folder), points=[])
    try:
        robot.bind_primitives()
        validator = GeometryValidator(robot)
        validator.resize(scene['board_size_m'])
        with np.load(source/'private_reference_states.npz',allow_pickle=False) as arrays:
            native = NativeDetourValidator(robot,validator,arrays,trace,{},output=args.out)
            row = native.prepare(index,scene['center'],scene['quat_wxyz'])
            expected = arrays['integration_state'][row['state_index']]
            
            
            restore_integration_state(validator.sim,expected)
            difference = float(np.max(np.abs(capture_integration_state(validator.sim)-expected)))
        result.update(start_step=step, initial_integration_max_error=difference,
                      start_eef=robot.get_cartesian().tolist())
        if difference > 1e-12:
            raise RuntimeError('RECOVERY_START_INTEGRATION_MISMATCH')
        robot.prim.set_obs(robot.client.observation())
        robot._avoidance_monitor = SimpleNamespace(phase='DETOUR',session='motion-probe')
        if args.variant=='bridge': install(robot,args.out)
        recorder = DualViewRecorder(robot,args.out,injected=False)
        trace_file = args.out/'motion_steps.jsonl'

        def observe(*unused):
            retained = capture_integration_state(validator.sim)
            try:
                controller = robot.env.env.robots[0].part_controllers['arm']
                singular = np.linalg.svd(np.asarray(controller.J_full),compute_uv=False)
                sample = dict(native_step=int(robot.sim_steps),eef=robot.get_cartesian().tolist(),
                    goal_ori=np.asarray(controller.goal_ori).tolist(),
                    actual_ori=robot.get_tool_rotation().tolist(),
                    jacobian_condition=float(singular[0]/max(singular[-1],1e-15)),
                    hold=grasp_state(robot))
                with trace_file.open('a') as stream: stream.write(json.dumps(sample)+'\n')
                recorder.capture(clock_fields(robot.sim_steps,validator.sim.data.time),dict(status=args.variant))
            finally:
                restore_integration_state(validator.sim,retained)

        observe()
        robot.after_action = observe
        waypoints = [v['xyz'] if isinstance(v,dict) else v for v in reply['waypoints_world']]
        options = dict(max_steps=80,gripper=float(row['gripper_command']))
        if args.task==0: options['step_clip']=.015
        for point in [*waypoints,geometry['goal']]:
            if args.variant=='bridge':
                value = execute_segmented(robot.prim,robot._primitive_move,point,options,
                                          lambda:robot.sim_steps)
            else:
                value = robot._primitive_move(robot.prim,point,**options)
            error = float(np.linalg.norm(np.asarray(point)-robot.get_cartesian()))
            result['points'].append(dict(goal=point,actual=robot.get_cartesian().tolist(),
                                         residual_m=error,native_step=int(robot.sim_steps),report=value))
            if error>=.012: break
        result.update(status='CONVERGED' if len(result['points'])==len(waypoints)+1
                      and all(p['residual_m']<.012 for p in result['points']) else 'NOT_CONVERGED',
                      end_step=int(robot.sim_steps),final_hold=grasp_state(robot))
    except Exception as exc:
        result.update(status='INFRA_ERROR',reason=type(exc).__name__+': '+str(exc))
    finally:
        robot.after_action = None
        if recorder is not None:
            try:
                result['video']=recorder.close(robot.sim_steps)
            except Exception as exc:
                result.update(status='INFRA_ERROR',artifact_error=type(exc).__name__+': '+str(exc))
        close(robot)
        robot.shutdown()
        write_json(args.out/'result.json',result)
        print(json.dumps(result),flush=True)
    return 0 if result['status']!='INFRA_ERROR' else 2


if __name__=='__main__':raise SystemExit(main())
