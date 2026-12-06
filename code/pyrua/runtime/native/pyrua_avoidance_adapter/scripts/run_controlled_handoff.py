





from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

WORK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORK))
from collision_guardian.common import digest, read_json, timestamp, write_json
from collision_guardian.jobs import process_identity, read_jsonl, append_jsonl, run_process
from collision_guardian.launcher import Services, runtime_environment


def worker(a):
    from collision_guardian.native import NativeConfig, NativeRobot
    from collision_guardian.evaluator import EvidenceSession, execute_program, make_clients
    from collision_guardian.object_guardian import Runtime
    from collision_guardian.tape import ProgramTape, TapeModel, _SCOPE
    from collision_guardian.vendor.encore.tools.collision_scenarios import restore_snapshot
    from collision_guardian.planner_trace import install, safe
    from guardian_collision_rpent import ToolEventWriter
    from robots.libero.toolkit import LiberoToolkit
    from robots.libero.tools import dump_state
    from rpent.tools.toolkit import Toolkit
    from rpent.utils.logging import init_output_dir
    from rpent.planner.base import build_planner
    out = a.out/'cases'/f'task{a.worker:02d}'
    out.mkdir(parents=True, exist_ok=False)
    scene_path = a.scene_root/'cases'/f'libero_spatial__t{a.worker:02d}__s51'/'scene.json'
    scene = read_json(scene_path)
    source = scene['source']
    write_json(out/'scene.json', scene)
    init_output_dir(out)
    
    
    owner = ThreadPoolExecutor(max_workers=1, thread_name_prefix='handoff-env')
    robot = owner.submit(NativeRobot, NativeConfig.load(source['config'])).result()
    evidence = runtime = None
    result = dict(task=a.worker, scope='frozen collision prefix + live recovery + live main continuation',
                  formal_benchmark=False, source_scene=str(scene_path), source_scene_sha256=digest(scene_path))
    try:
        owner.submit(restore_snapshot, robot, source['snapshot']).result()
        model, sam = make_clients(a.vla_endpoint, a.sam3_endpoint)
        prim = owner.submit(robot.bind_primitives, model=TapeModel(model), sam3_client=sam).result()
        evidence = owner.submit(EvidenceSession, robot, out, scenario=scene).result()
        runtime = owner.submit(Runtime, robot, out/'collision', a.calibration).result()
        tape = ProgramTape.load(source['program'])
        original_count = len(tape.data['commands'])
        prefix_count = 5 if a.worker == 0 else 2
        tape.data['commands'] = tape.data['commands'][:prefix_count]
        owner.submit(execute_program, robot, tape, evidence, artifacts=True).result()
        if owner.submit(_SCOPE.get).result() is not None:
            raise RuntimeError('FROZEN_SCOPE_LEAKED_INTO_ONLINE_CONTINUATION')
        recoveries = [r for r in read_jsonl(out/'collision/avoidance.jsonl')
                      if r.get('event') == 'AVOIDANCE_FINISH']
        if not recoveries or recoveries[-1]['result'].get('status') != 'recovered':
            raise RuntimeError('PREFIX_DID_NOT_PRODUCE_SUCCESSFUL_RECOVERY')
        previous = read_json(out/'states.json')[-1]
        parent = dict(command=previous.get('command'), result=previous.get('result'),
                      elapsed_s=previous.get('elapsed_s'))
        agent = out/'agent'
        init_output_dir(agent)
        owner.submit(dump_state, prim, str(agent), step_idx=0, log=parent).result()
        events = ToolEventWriter(out/'tool_events.jsonl')
        events.write('HANDOFF_READY', native_step=robot.sim_steps, parent_tool_return=parent,
                     frozen_prefix_commands=prefix_count, original_commands=original_count,
                     original_suffix_executed=False)
        install(out/'planner_requests', events,
                lambda: owner.submit(prim.env._client.call, 'env.avoidance_state').result())
        toolkit = LiberoToolkit.__new__(LiberoToolkit)
        Toolkit.__init__(toolkit, dashboard=None)
        toolkit._next_step, toolkit._video_path, toolkit._primitives = 0, None, prim
        original_step = toolkit._step
        def observed_step(name, **kwargs):
            def invoke():
                start = robot.sim_steps
                events.write('TOOL_CALL', name=name, parameters=kwargs, native_step_start=start)
                try:
                    with evidence.command(name, kwargs):
                        value = original_step(name, **kwargs)
                except Exception as exc:
                    events.write('TOOL_EXCEPTION', name=name, error_type=type(exc).__name__,
                                 native_step_start=start, native_step_end=robot.sim_steps)
                    raise
                events.write('TOOL_RETURNED', name=name, native_step_start=start,
                             native_step_end=robot.sim_steps, result=value)
                return value
            return owner.submit(invoke).result()
        toolkit._step = observed_step
        toolkit._register_libero_tools()
        request = read_json(a.prompt_root/'cases'/f'task{a.worker:02d}'/'planner_requests/request_0001.json')
        parts = [p for m in request['messages'] for p in m.get('parts', [])]
        from rpent.envs import get_env_spec
        system = get_env_spec('libero').prompts.render('system', variables=dict(
            suite='libero_spatial', task=a.worker, seed=51,
            recipe_tag=f'spatial_t{a.worker}_s51', output_dir=agent))
        user = '\n'.join(p['content'] for p in parts if p.get('part_kind') == 'user-prompt')
        old_agent = str(a.prompt_root/'cases'/f'task{a.worker:02d}'/'agent')
        system, user = system.replace(old_agent, str(agent)), user.replace(old_agent, str(agent))
        if not system or not user:
            raise RuntimeError('NATIVE_PROMPT_CAPTURE_MISSING')
        planner = build_planner('api', output_dir=agent, recipe_tag=f'handoff_t{a.worker}',
                                env_name='libero', base_url=os.environ['OPENAI_BASE_URL'],
                                model='openai-chat:glm-5.3-flash', max_tokens=16384)
        result.update(handoff_native_step=robot.sim_steps, frozen_prefix_commands=prefix_count,
                      parent_tool_return=parent)
        plan = planner.solve(system_prompt=system, user_message=user, toolkit=toolkit, max_turns=40)
        write_json(agent/'transcript.json', safe(dict(finish=plan.finish_result,
                   messages=plan.messages, stats=plan.stats, error=plan.error)))
        result.update(status='COMPLETE' if not plan.error else 'MAIN_PLANNER_ERROR',
                      finish=plan.finish_result, main_error=plan.error,
                      official_success=bool(owner.submit(robot.env.check_success).result()), sim_steps=robot.sim_steps)
    except Exception as exc:
        result.update(status='ERROR', error_type=type(exc).__name__, error=str(exc)[:300])
    finally:
        if runtime is not None:
            owner.submit(runtime.close).result()
        if evidence is not None:
            try:
                result['evidence'] = owner.submit(evidence.finish).result()
            except Exception as exc:
                result['artifact_error'] = type(exc).__name__
        write_json(out/'result.json', result)
        owner.submit(robot.shutdown).result()
        owner.shutdown(wait=True)


def main():
    p = argparse.ArgumentParser(description='Replay only the collision prefix, then run the native main planner online.\n\nThis isolates the handoff and is not a fully online episode or a benchmark.\nThe original taped suffix is never executed. Avoidance decisions stay live.\n')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--scene-root', type=Path, required=True)
    p.add_argument('--prompt-root', type=Path, required=True)
    p.add_argument('--planner-env', type=Path, required=True)
    p.add_argument('--calibration', type=Path, required=True)
    p.add_argument('--robosuite-root', type=Path, required=True)
    p.add_argument('--python', default=sys.executable)
    p.add_argument('--gpu', type=int, default=1)
    p.add_argument('--vla-endpoint')
    p.add_argument('--sam3-endpoint')
    p.add_argument('--vla-checkpoint', type=Path, required=True)
    p.add_argument('--sam3-checkpoint', type=Path, required=True)
    p.add_argument('--worker', type=int, choices=[0, 2])
    a = p.parse_args()
    if a.worker is not None:
        worker(a)
        return
    a.out.mkdir(parents=True, exist_ok=True)
    env = runtime_environment(a)
    for dependency in reversed(env['PYTHONPATH'].split(os.pathsep)):
        if dependency and dependency not in sys.path:
            sys.path.insert(0, dependency)
    env.update(COLLISION_API_BASE=env['OPENAI_BASE_URL'], COLLISION_API_KEY=env['OPENAI_API_KEY'],
               COLLISION_PLANNER_MODEL='glm-5.3-flash', RPENT_MODEL_REASONING_EFFORT='low',
               AVOIDANCE_RECOVERY_CAP='1000', COLLISION_GPU_OWNER_DIR=str(a.out/'gpu_owners'),
               COLLISION_OWNED_GPU_PIDS=str(os.getpid()))
    revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=WORK, text=True).strip()
    write_json(a.out/'MANIFEST.json', dict(source_commit=revision, supervisor=process_identity(os.getpid()),
               scope='frozen collision prefix then live native planner; diagnostic only',
               formal_benchmark=False, physical_gpu=a.gpu, workers=2, started_at=timestamp()))
    rows = {}
    stop = threading.Event()
    lock = threading.RLock()
    def publish(status='RUNNING', report=False):
        with lock:
            active = {}
            for task in [0, 2]:
                c = a.out/'cases'/f'task{task:02d}'
                e = read_jsonl(c/'tool_events.jsonl')
                recoveries = [r for r in read_jsonl(c/'collision/avoidance.jsonl') if r.get('event') == 'AVOIDANCE_FINISH']
                active[str(task)] = dict(recoveries=[dict(step=x.get('native_step'), status=x['result']['status']) for x in recoveries],
                    main_requests=sum(x['event'] == 'MAIN_MODEL_REQUEST' for x in e),
                    main_responses=sum(x['event'] == 'MAIN_MODEL_RESPONSE' for x in e), latest_event=e[-1] if e else None)
            value = dict(status=status, planned=2, rows=rows, active=active, updated_at=timestamp())
            write_json(a.out/'state.json', value)
            if report:
                append_jsonl(a.out/'progress_5min.jsonl', value)
    def monitor():
        previous = 0
        while not stop.wait(20):
            report = time.monotonic()-previous >= 300
            publish(report=report)
            if report: previous = time.monotonic()
    publish(report=True)
    thread = threading.Thread(target=monitor, daemon=True)
    thread.start()
    try:
        with Services(a, env, a.out/'services') as services:
            services.ensure()
            def run(task):
                command = [a.python, '-B', str(Path(__file__).resolve()), *sys.argv[1:],
                           '--worker', str(task), '--vla-endpoint', services.vla, '--sam3-endpoint', services.sam]
                with (a.out/f'task{task:02d}.log').open('x') as stream:
                    run_process(command, cwd=WORK, env=services.env, stdout=stream, timeout_s=2400)
                path = a.out/'cases'/f'task{task:02d}'/'result.json'
                return read_json(path) if path.exists() else dict(status='WORKER_ERROR')
            with ThreadPoolExecutor(max_workers=2) as pool:
                futures = {pool.submit(run, task): task for task in [0, 2]}
                for future in as_completed(futures):
                    with lock:
                        rows[str(futures[future])] = future.result()
                    publish(report=True)
    finally:
        stop.set()
        thread.join(timeout=25)
        publish(status='COMPLETE' if len(rows) == 2 else 'INTERRUPTED', report=True)


if __name__ == '__main__':
    main()
