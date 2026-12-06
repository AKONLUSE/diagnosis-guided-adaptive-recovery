
from __future__ import annotations
from contextlib import contextmanager
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
from .common import write_json, read_json, digest, timestamp

WORK = Path(__file__).resolve().parent.parent
ROOT = WORK.parent


def runtime_environment(args, *, verify_gpu=True):
    from .gpu import environment
    env = environment(args.gpu, verify=verify_gpu)
    if getattr(args, 'planner_env', None):
        
        from dotenv import dotenv_values
        for key, value in dotenv_values(args.planner_env).items():
            if value is not None and (key.startswith(('OPENAI_','RPENT_','COLLISION_')) or
                                      key in ('MODEL','HTTP_PROXY','HTTPS_PROXY','NO_PROXY')):
                env[key] = value
    paths = [str(WORK), str(ROOT/'rpent'), str(ROOT/'vendor')]
    if getattr(args, 'robosuite_root', None):
        paths.insert(0, str(Path(args.robosuite_root).resolve()))
    env['PYTHONPATH'] = os.pathsep.join(paths + ([env['PYTHONPATH']] if env.get('PYTHONPATH') else []))
    env['RPENT_REPO_ROOT'] = str(ROOT/'rpent')
    env['RPENT_RLINF_ROOT'] = str(ROOT/'vendor/rlinf')
    env.setdefault('RPENT_DEEPSEEK_THINKING', 'disabled')
    env.setdefault('RPENT_MODEL_REASONING_EFFORT', 'low')
    return env


def port():
    with socket.socket() as stream:
        stream.bind(('127.0.0.1', 0))
        return stream.getsockname()[1]


def collection_env_args(
    collect_motor: bool,
    collection_protocol: str | None,
) -> list[str]:
    
    if not collect_motor:
        return []
    return [
        "--collect",
        "--collection-protocol",
        collection_protocol or "pyrua-gmo-clean30-v1",
    ]


class Services:
    def __init__(self, args, env, out):
        self.args, self.env, self.out = args, dict(env), Path(out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.processes = []
        self.logs = []
        self.vla, self.sam = args.vla_endpoint, args.sam3_endpoint
        import threading
        self._lock = threading.RLock()

    def _owned_gpu_pids(self):
        owners = {
            int(value)
            for value in self.env.get('COLLISION_OWNED_GPU_PIDS', '').split(',')
            if value.isdecimal()
        }
        owners.update(proc.pid for proc in self.processes if proc.poll() is None)
        owners.add(os.getpid())
        return ','.join(map(str, sorted(owners)))

    def spawn(self, name, command, *, env=None):
        with self._lock:
            log = (self.out/(name+'.log')).open('a')
            self.logs.append(log)
            self.env['COLLISION_OWNED_GPU_PIDS'] = self._owned_gpu_pids()
            spawn_env = dict(self.env if env is None else env)
            spawn_env['COLLISION_OWNED_GPU_PIDS'] = self._owned_gpu_pids()
            proc = subprocess.Popen(command, cwd=WORK, env=spawn_env, stdin=subprocess.DEVNULL,
                stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            from .gpu import claim_gpu_pid
            claim_gpu_pid(proc.pid, spawn_env.get('COLLISION_GPU_OWNER_DIR'))
            self.processes.append(proc)
            self.env['COLLISION_OWNED_GPU_PIDS'] = self._owned_gpu_pids()
            write_json(self.out/'service_pids.json', dict(owner=os.getpid(), children=[p.pid for p in self.processes]))
            return proc

    def wait(self, endpoint, proc=None):
        from .rpc import make_rpc_client
        client = make_rpc_client(endpoint)
        deadline = time.monotonic()+600
        while time.monotonic() < deadline:
            if proc is not None and proc.poll() is not None:
                raise RuntimeError('SERVICE_EXITED_BEFORE_READY; inspect service log')
            try:
                client.call('healthz', timeout_s=1.)
                return
            except Exception:
                time.sleep(.5)
        raise RuntimeError('SERVICE_READINESS_TIMEOUT')

    def probe(self):
        
        import base64
        import io
        import numpy as np
        from PIL import Image
        from .rpc import make_rpc_client

        image = np.zeros((256, 256, 3), dtype=np.uint8)
        buffer = io.BytesIO()
        Image.fromarray(image).save(buffer, format='PNG')
        encoded = base64.b64encode(buffer.getvalue()).decode('ascii')
        vla_payload = make_rpc_client(self.vla).call(
            'predict',
            kwargs=dict(
                instruction='service readiness probe',
                images={
                    'main': {'format': 'png', 'data': encoded},
                    'wrist': {'format': 'png', 'data': encoded},
                },
                state=[[0.]*8],
                mode='eval',
            ),
            timeout_s=600,
        )
        sam_payload = make_rpc_client(self.sam).call(
            'segment',
            kwargs=dict(image_base64=encoded, text_prompt='object',
                        min_score=.2),
            timeout_s=600,
        )
        value = dict(
            schema='pyrua-service-probe-v1',
            status='PASS',
            vla=dict(response_type=type(vla_payload).__name__,
                     shape=(vla_payload.get('shape')
                            if isinstance(vla_payload, dict) else None),
                     nonempty=bool(isinstance(vla_payload, dict) and
                                   vla_payload.get('actions'))),
            sam3=dict(response_type=type(sam_payload).__name__,
                      found=(sam_payload.get('found')
                             if isinstance(sam_payload, dict) else None)),
        )
        if not value['vla']['nonempty'] or not isinstance(
                (sam_payload or {}).get('found'), bool):
            value['status'] = 'FAIL'
            write_json(self.out/'service_probe.json', value)
            raise RuntimeError('SERVICE_INFERENCE_PROBE_FAILED')
        write_json(self.out/'service_probe.json', value)
        return value

    def __enter__(self):
        return self

    def ensure(self):
        with self._lock:
            if getattr(self, "started", False):
                return self
            try:
                for name, endpoint_attr, module, checkpoint in (
                    ('vla','vla','robots.libero.vla_server', self.args.vla_checkpoint),
                    ('sam3','sam','robots.libero.sam3_server', self.args.sam3_checkpoint)):
                    endpoint = getattr(self, endpoint_attr)
                    if endpoint:
                        self.wait(endpoint)
                        continue
                    if not checkpoint or not Path(checkpoint).exists():
                        raise RuntimeError(name.upper()+'_CHECKPOINT_OR_ENDPOINT_REQUIRED')
                    number = port()
                    command = [self.args.python, '-m', module, '--transport', 'http', '--host','127.0.0.1',
                               '--port',str(number),'--cuda-device',str(self.args.gpu)]
                    if name == 'vla':
                        command += ['--model-path',str(checkpoint)]
                    else:
                        self.env['SAM3_CHECKPOINT_PATH'] = str(checkpoint)
                    proc = self.spawn(name, command)
                    endpoint = f'http://127.0.0.1:{number}'
                    setattr(self, endpoint_attr, endpoint)
                    self.wait(endpoint, proc)
                self.started = True
                return self
            except BaseException:
                self.close()
                raise

    def close(self):
        with self._lock:
            for proc in reversed(self.processes):
                if proc.poll() is None:
                    os.killpg(proc.pid, signal.SIGTERM)
            for proc in reversed(self.processes):
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait(timeout=5)
            for log in self.logs:
                log.close()

    def __exit__(self, *unused):
        self.close()


def record(case, config, reference_root, services):
    import fcntl
    base = Path(reference_root)/case.suite/f't{case.task:02d}'/f's{case.seed}'
    base.mkdir(parents=True, exist_ok=True)
    with (base/'reference.lock').open('a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        try:
            return _record_locked(case,config,base,services)
        finally:
            fcntl.flock(lock,fcntl.LOCK_UN)


def _record_locked(case, config, base, services):
    pointer = base/'reference.json'
    if pointer.is_file():
        item = read_json(pointer)
        if digest(item['program']) != item['program_sha256']:
            raise RuntimeError('FROZEN_RECORDING_CHANGED')
        if services.args.action == 'collect' and not (Path(item['reference'])/'motor_trace.npz').is_file():
            raise RuntimeError('REFERENCE_HAS_NO_MOTOR_TRACE; use a dedicated calibration reference-root')
        return Path(item['reference'])
    if not services.env.get('OPENAI_API_KEY') or not services.env.get('OPENAI_BASE_URL'):
        raise RuntimeError('PROJECT_PLANNER_ENV_REQUIRED')
    services.ensure()
    attempts = list(base.glob('attempt_*'))
    out = base/f'attempt_{len(attempts)+1:03d}'
    out.mkdir(exist_ok=False)
    cfg_path = out/'config.json'
    write_json(cfg_path, config, exclusive=True)
    env_port = port()
    program = out/'program.json'
    env_process = services.spawn('env_'+case.suite+f'_{case.task}_{case.seed}_{len(attempts)+1}',
        [services.args.python,'-m','collision_guardian.env_server','--config',str(cfg_path),
         '--out',str(out/'reference'),'--gpu',str(services.args.gpu),'--port',str(env_port)] + (['--collect'] if services.args.action == 'collect' else []))
    endpoint = f'http://127.0.0.1:{env_port}'
    try:
        services.wait(endpoint, env_process)
        env = dict(services.env, GUARDIAN_ARM='0', AVOIDANCE_ARM='0')
        model = services.args.model or env.get('MODEL','openai-chat:glm-5.3-flash')
        command = [services.args.python,'-m','guardian_collision_rpent','--record-program',str(program),
            '--env','libero','--libero-type','standard','--suite',case.suite,'--task',str(case.task),
            '--seed',str(case.seed),'--max-episode-steps','10000','--env-endpoint',endpoint,
            '--vla-endpoint',services.vla,'--sam3-endpoint',services.sam,'--planner','api',
            '--model',model,'--base-url',env['OPENAI_BASE_URL'],'--max-turns','40',
            '--max-tokens','16384','--output-dir',str(out/'agent')]
        with (out/'agent_process.log').open('x') as log:
            result = subprocess.run(command, cwd=WORK, env=env, stdin=subprocess.DEVNULL,
                stdout=log, stderr=subprocess.STDOUT, timeout=1800)
        if result.returncode or not (out/'reference/results.jsonl').is_file():
            raise RuntimeError('CLEAN_RECORDING_FAILED; inspect agent_process.log')
        write_json(pointer, dict(reference=str(out/'reference'), program=str(program),
            program_sha256=digest(program)), exclusive=True)
        return out/'reference'
    finally:
        if env_process.poll() is None:
            os.killpg(env_process.pid, signal.SIGTERM)
            env_process.wait(timeout=15)


def record_clean(case, config, reference_root, services, *, timeout_s=1800,
                 max_retries=2, retry_after_exhausted=False,
                 collect_motor=False, collection_protocol=None,
                 process_callback=None):
    
    import fcntl
    from .clean_validation import (
        build_clean_pointer, classify_clean_attempt, publish_clean_result,
        retryable_runner_failure,
    )
    from .jobs import process_identity, run_process, terminate_identity

    base = Path(reference_root)/case.suite/f't{case.task:02d}'/f's{case.seed}'
    base.mkdir(parents=True, exist_ok=True)
    with (base/'reference.lock').open('a+b') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            pointer = base/'reference.json'
            reopened = False
            while True:
                attempts = sorted(base.glob('attempt_*'))
                if pointer.is_file():
                    try:
                        existing = read_json(pointer)
                    except (OSError, ValueError):
                        raise RuntimeError('CLEAN_POINTER_INVALID')
                    status = existing.get('status')
                    if status not in {
                            'CLEAN_SUCCEEDED', 'CLEAN_TASK_FAILED',
                            'CLEAN_INCOMPLETE', 'INFRA_ERROR',
                            'ARTIFACT_INVALID'}:
                        raise RuntimeError('CLEAN_POINTER_INVALID')
                    retryable = retryable_runner_failure(pointer)
                    if not retryable:
                        return pointer
                    if len(attempts) >= 1+int(max_retries):
                        if not retry_after_exhausted or reopened:
                            return pointer
                        reopened = True
                elif len(attempts) >= 1+int(max_retries):
                    if not retry_after_exhausted or reopened:
                        return pointer
                    reopened = True
                out = base/f'attempt_{len(attempts)+1:03d}'
                out.mkdir(exist_ok=False)
                cfg_path = out/'config.json'
                runtime_config = dict(config)
                if collect_motor:
                    runtime_config['collection'] = dict(
                        (runtime_config.get('collection') or {}),
                        protocol=collection_protocol,
                        collect_motor=True,
                        injection_enabled=False,
                        recovery_enabled=False,
                    )
                write_json(cfg_path, runtime_config, exclusive=True)
                if process_callback is not None:
                    process_callback('attempt', None, str(out))
                clean_env = dict(services.env)
                for key in list(clean_env):
                    if key.startswith('DISTURB_'):
                        clean_env.pop(key)
                    if (key.startswith('COLLISION_') and
                            key not in ('COLLISION_OWNED_GPU_PIDS',
                                        'COLLISION_GPU_OWNER_DIR')):
                        clean_env.pop(key)
                    if key.startswith('AVOIDANCE_'):
                        clean_env.pop(key)
                for key in ('PYRUA_COLLISION_ALLOW_FOREIGN_CALIBRATION',
                            'PYRUA_COLLISION_CALIBRATION_SOURCE'):
                    clean_env.pop(key, None)
                clean_env['GUARDIAN_ARM'] = '0'
                clean_env['AVOIDANCE_ARM'] = '0'
                if collect_motor:
                    clean_env['PYRUA_COLLECTION_PROTOCOL'] = (
                        collection_protocol or 'pyrua-gmo-clean30-v1'
                    )
                env_port = port()
                program = out/'program.json'
                started = time.monotonic()
                env_process = None
                agent = None
                classification = None
                try:
                    services.ensure()
                    env_process = services.spawn(
                        'env_'+case.suite+f'_{case.task}_{case.seed}_{len(attempts)+1}',
                        [services.args.python, '-m', 'collision_guardian.env_server',
                         '--config', str(cfg_path), '--out', str(out/'reference'),
                         '--gpu', str(services.args.gpu), '--port', str(env_port)]
                        + collection_env_args(
                            collect_motor, collection_protocol
                        ),
                        env=clean_env)
                    if process_callback is not None:
                        process_callback(
                            'env_process',
                            process_identity(env_process.pid),
                            str(out),
                        )
                    services.wait(f'http://127.0.0.1:{env_port}', env_process)
                    model = services.args.model or clean_env.get(
                        'MODEL', 'openai-chat:glm-5.3-flash')
                    command = [
                        services.args.python, '-m', 'guardian_collision_rpent',
                        '--record-program', str(program), '--env', 'libero',
                        '--libero-type', 'standard', '--suite', case.suite,
                        '--task', str(case.task), '--seed', str(case.seed),
                        '--max-episode-steps', '10000',
                        '--env-endpoint', f'http://127.0.0.1:{env_port}',
                        '--vla-endpoint', services.vla,
                        '--sam3-endpoint', services.sam, '--planner', 'api',
                        '--model', model, '--base-url', clean_env['OPENAI_BASE_URL'],
                        '--max-turns', '40', '--max-tokens', '16384',
                        '--output-dir', str(out/'agent'),
                    ]
                    with (out/'agent_process.log').open('x') as log:
                        agent = run_process(command, cwd=WORK, env=clean_env,
                                            stdout=log, timeout_s=timeout_s,
                                            on_start=(
                                                (lambda value: process_callback(
                                                    'agent_process', value, str(out)))
                                                if process_callback is not None else None
                                            ))
                except BaseException as exc:
                    if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                        raise
                    failure = dict(
                        status='INFRA_ERROR', eligible=False,
                        benchmark_success=None, program_completed=False,
                        first_success_step=None, termination_reason='INFRA_ERROR',
                        sim_steps=None, official_result=None,
                        agent_returncode=(None if agent is None else agent['returncode']),
                        env_returncode=None, timed_out=bool(
                            agent and agent.get('timed_out')),
                        reasons=[f'{type(exc).__name__}: {str(exc)[:300]}'],
                        agent_errors=[], infrastructure_evidence=[str(exc)[:300]],
                        missing_artifacts=[], validated_at=timestamp(),
                        elapsed_s=time.monotonic()-started,
                    )
                    publish_clean_result(out, failure)
                    classification = failure
                finally:
                    if collect_motor and env_process is not None and env_process.poll() is None:
                        try:
                            from .rpc import make_rpc_client
                            from .clean_validation import infra_evidence, is_infrastructure_error
                            failures = infra_evidence(
                                out,
                                agent_returncode=None if agent is None else agent['returncode'],
                                timed_out=bool(agent and agent.get('timed_out')),
                            )
                            invalidate = bool(classification) or is_infrastructure_error(failures)
                            make_rpc_client(f'http://127.0.0.1:{env_port}').call(
                                'env.collection_finalize',
                                kwargs=dict(
                                    reason='agent_infrastructure_error' if invalidate else 'agent_process_exited',
                                    invalidate=invalidate,
                                ),
                                timeout_s=60,
                            )
                        except Exception as exc:
                            if process_callback is not None:
                                process_callback(
                                    'finalize_error',
                                    dict(
                                        error=f'{type(exc).__name__}: {str(exc)[:300]}'
                                    ),
                                    str(out),
                                )
                    if env_process is not None and env_process.poll() is None:
                        identity = process_identity(env_process.pid)
                        terminate_identity(identity, grace_s=15)
                        try:
                            env_process.wait(timeout=5)
                        except subprocess.TimeoutExpired:
                            pass
                if classification is None:
                    classification = classify_clean_attempt(
                        out,
                        agent_returncode=None if agent is None else agent['returncode'],
                        timed_out=bool(agent and agent.get('timed_out')),
                    )
                    classification['elapsed_s'] = time.monotonic()-started
                    publish_clean_result(out, classification)
                try:
                    payload = build_clean_pointer(out)
                except (KeyError, FileNotFoundError, ValueError):
                    
                    
                    partial = read_json(out/'clean_result.json')
                    payload = dict(
                        schema='pyrua-clean-reference-v2',
                        status=partial['status'], eligible=False,
                        suite=case.suite, task=case.task, seed=case.seed,
                        disturbance_seed=case.disturbance_seed,
                        attempt=str(out.resolve()),
                        config=str(cfg_path.resolve()),
                        config_sha256=digest(cfg_path),
                        program=None, program_sha256=None,
                        snapshot=None, snapshot_sha256=None,
                        observation_npz=None, observation_npz_sha256=None,
                        reference=str((out/'reference').resolve()),
                        reference_steps_sha256=None,
                        private_reference_states_sha256=None,
                        bddl=config['libero']['bddl_file'], bddl_sha256=None,
                        language=config['libero']['language'],
                        clean_result_sha256=digest(out/'clean_result.json'),
                        artifacts={}, official_result=None,
                        published_at=timestamp(),
                    )
                write_json(pointer, payload)
                if reopened:
                    return pointer
                infra_text = ' '.join(map(str, (
                    classification.get('infrastructure_evidence') or []))).lower()
                non_retryable_infra = any(token in infra_text for token in (
                    '401', '403', '429', 'quota', 'insufficient balance',
                    'authentication'))
                if (payload['status'] != 'INFRA_ERROR' or non_retryable_infra or
                        len(attempts)+1 >= 1+int(max_retries)):
                    return pointer
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)
