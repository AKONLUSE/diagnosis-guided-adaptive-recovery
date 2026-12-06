
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from copy import copy
from pathlib import Path
import os
import json
import signal
import subprocess
import sys
import threading
import time
from urllib.parse import urlsplit

from .common import read_json, write_json, timestamp, digest
from .jobs import process_identity
from .object_workflow import _replay, provider_failure, read_rows
from .outcome import matched


def calibration_for_suite(args,suite):
    if suite not in ('libero_object','libero_spatial','libero_goal'):
        raise ValueError('UNKNOWN_SUITE:'+suite)
    alternate=getattr(args,'spatial_goal_calibration',None)
    return Path(alternate if suite!='libero_object' and alternate else args.calibration)


def fatal_pair_error(guardian,provider_error):
    return bool(provider_error or guardian.get('program_returncode') is None
                or any(guardian.get(k) for k in ('program_returncode','error','program_error','artifact_error','video_error')))


def select_cases(bank, requested=None):
    if bank['status'] != 'COMPLETE' or len(bank['rows']) != bank['planned']:
        raise ValueError('COMPLETE_PHYSICAL_BANK_REQUIRED')
    keys = list(requested) if requested else [k for k, v in bank['rows'].items() if v['status'] == 'FEASIBLE']
    if not keys or len(keys) != len(set(keys)):
        raise ValueError('NONEMPTY_UNIQUE_CASES_REQUIRED')
    selected = {}
    for key in keys:
        row = bank['rows'].get(key, {})
        if row.get('status') != 'FEASIBLE':
            raise ValueError('VERIFIED_PHYSICAL_CASE_REQUIRED:' + key)
        choice = row['selected']; witness = choice['witness']; audit = witness['substep_audit']
        if (not choice['impact'].get('blocking_verified') or not witness.get('verified')
                or not witness.get('official_success') or not witness.get('full_substep_audit')
                or audit['physics_substeps'] <= 0 or audit['board_contact_substeps'] != 0):
            raise ValueError('INVALID_PHYSICAL_EVIDENCE:' + key)
        control = next(t['control'] for t in row['tests'] if t['scene'] == choice['scene'])
        if (control.get('benchmark_success') is not False or control.get('program_returncode') != 0
                or not control.get('injection_placed') or control.get('artifact_error')):
            raise ValueError('VALID_BLOCKING_CONTROL_REQUIRED:' + key)
        selected[key] = dict(scene=choice['scene'], bare=control, witness=witness)
    return selected


def native_recoveries(out):
    
    
    events = read_rows(Path(out) / 'collision/avoidance.jsonl') if (Path(out) / 'collision/avoidance.jsonl').exists() else []
    outcomes = [e['result'] for e in events if e.get('event') == 'AVOIDANCE_FINISH']
    return dict(transactions=sum(e.get('event') == 'AVOIDANCE_BEGIN' for e in events),
                waypoint_recovered=sum(o.get('status') == 'recovered'
                    and o.get('recovered_by') in ('over', 'left', 'right')
                    and any(a.get('mode') == o['recovered_by'] and a.get('executed') is True
                            and a.get('status') == 'recovered' for a in o.get('attempts', [])) for o in outcomes),
                retreat_then_vla=sum(o.get('status') == 'recovered' and o.get('recovered_by') == 'retreat_then_vla' for o in outcomes),
                outcomes=outcomes)


def classify(bare, guardian, recovery, provider_error=None):
    if provider_error:
        return 'BLOCKED_EXTERNAL_API'
    if not matched(dict(bare=bare, guardian=guardian)):
        return 'INVALID_PAIR'
    if not guardian['benchmark_success']:
        return 'GUARDIAN_TASK_FAILED'
    if recovery['waypoint_recovered'] > 0 and recovery['retreat_then_vla'] == 0:
        return 'GUARDIAN_WAYPOINT_AND_TASK_SUCCESS'
    if recovery['retreat_then_vla'] > 0:
        return 'GUARDIAN_TAKEOVER_AND_TASK_SUCCESS'
    return 'OFFICIAL_SUCCESS_WITHOUT_VERIFIED_WAYPOINT'


def run(args):
    from .launcher import runtime_environment, Services
    from .generation import implementation_binding, require_implementation
    from .cli import baseline_audit
    work = Path(__file__).resolve().parents[1]
    env = runtime_environment(args, verify_gpu=True)
    if os.environ.get('TRANSPORT_PAIRING_BOOTSTRAPPED') != '1':
        env['TRANSPORT_PAIRING_BOOTSTRAPPED'] = '1'
        os.execve(args.python, [args.python, '-B', str(work / 'scripts/replay_trajectory_board_bank.py'),
                               *[x for x in sys.argv[1:] if x != '--background']], env)
    os.environ.update(env)
    root = args.out; bank_path = args.bank / 'state.json'; bank = read_json(bank_path)
    selected = select_cases(bank, args.cases)
    source_audit = baseline_audit(); write_json(root / 'source_audit.json', source_audit)
    if source_audit['unreviewed_changes']:
        raise ValueError('SOURCE_AUDIT_FAILED')
    pin = implementation_binding()['implementation_sha256']
    env.update(PYRUA_COLLISION_EXPECTED_IMPLEMENTATION=pin, COLLISION_GPU_OWNER_DIR=str(root / 'gpu_owners'))
    os.environ.update(PYRUA_COLLISION_EXPECTED_IMPLEMENTATION=pin, COLLISION_GPU_OWNER_DIR=env['COLLISION_GPU_OWNER_DIR'])
    profile_map={suite:calibration_for_suite(args,suite) for suite in ('libero_object','libero_spatial','libero_goal')}
    profile_metadata={suite:dict(path=str(path.resolve()),sha256=digest(path),
                               nominal_sha256=read_json(path).get('nominal_sha256'),
                               development_only=bool(read_json(path).get('development_only')))
                      for suite,path in profile_map.items()}
    state = dict(schema='pyrua-transport-board-online-diagnostic-v1', status='STARTING_SERVICES',
                 planned=len(selected), rows={}, active={}, workers=args.workers, gpu=args.gpu,
                 bank=str(args.bank.resolve()), bank_sha256=digest(bank_path),
                 calibration=str(args.calibration.resolve()), calibration_sha256=digest(args.calibration),
                 calibration_by_suite=profile_metadata,
                 development_calibration=any(p['development_only'] for p in profile_metadata.values()), formal_benchmark=False,
                 main_planner_provider_override=False,
                 collision_model=env.get('COLLISION_PLANNER_MODEL'),
                 collision_provider_host=urlsplit(env.get('COLLISION_API_BASE', env.get('OPENAI_BASE_URL', ''))).hostname,
                 implementation_sha256=pin, source_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=work, text=True).strip(),
                 supervisor=process_identity(os.getpid()), started_at=timestamp())
    lock = threading.RLock(); stop = threading.Event()
    last_report = [0.]
    signal.signal(signal.SIGTERM, lambda *_: stop.set()); signal.signal(signal.SIGINT, lambda *_: stop.set())

    def publish():
        with lock:
            state['heartbeat'] = timestamp(); write_json(root / 'state.json', state)
            lines = ['# Transport board online diagnostics', '',
                     f"Status: {state['status']}; finished: {len(state['rows'])}/{state['planned']}",
                     f"Model: {state['collision_model']}; provider: {state['collision_provider_host']}",
                     f"Development calibration: {state['development_calibration']}; formal benchmark: false", '',
                     '| Case | Status | Official success | Waypoint recoveries |', '|---|---|---|---:|']
            for key, row in sorted(state['rows'].items()):
                lines.append(f"| {key} | {row['status']} | {row.get('guardian', {}).get('benchmark_success')} | {row.get('native_recovery', {}).get('waypoint_recovered')} |")
            (root / 'REPORT.md').write_text('\n'.join(lines) + '\n')
            if time.monotonic()-last_report[0] >= 300 or state['status'] in ('COMPLETE', 'INFRA_ERROR', 'BLOCKED_OR_INVALID'):
                progress = dict(timestamp=state['heartbeat'], status=state['status'], planned=state['planned'],
                                rows={k:v['status'] for k,v in state['rows'].items()}, active=list(state['active']))
                with (root / 'progress_5min.jsonl').open('a') as stream:
                    stream.write(json.dumps(progress) + '\n')
                last_report[0] = time.monotonic()

    def heartbeat():
        while not stop.wait(20):
            publish()

    threading.Thread(target=heartbeat, daemon=True).start(); publish()

    def worker(key):
        case = selected[key]; scene = read_json(case['scene']); folder = root / 'cases' / key
        folder.mkdir(parents=True, exist_ok=True)
        with lock:
            state['active'][key] = dict(started_at=timestamp()); publish()
        try:
            require_implementation(pin)
            local_args=copy(args);local_args.calibration=calibration_for_suite(args,key.split('__')[0])
            guardian = _replay(local_args, services, scene['source'], case['scene'], folder / 'guardian', guardian=True)
            recovery = native_recoveries(folder / 'guardian')
            provider_error = provider_failure(folder / 'guardian')
            result = dict(status=classify(case['bare'], guardian, recovery, provider_error),
                          scene=case['scene'], scenario_sha256=scene['sha256'], bare=case['bare'], guardian=guardian,
                          native_recovery=recovery, provider_error=provider_error,
                          calibration=str(local_args.calibration.resolve()),calibration_sha256=digest(local_args.calibration))
            if fatal_pair_error(guardian,provider_error):
                stop.set()
        except Exception as exc:
            result = dict(status='INFRA_ERROR', reason=type(exc).__name__ + ': ' + str(exc)[:300]); stop.set()
        write_json(folder / 'paired_result.json', result)
        with lock:
            state['rows'][key] = result; state['active'].pop(key, None); publish()

    try:
        with Services(args, env, root / 'services') as services:
            services.ensure(); state['status'] = 'RUNNING'; publish()
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                keys = iter(selected); pending = set()
                def fill():
                    while len(pending) < args.workers and not stop.is_set():
                        try: key = next(keys)
                        except StopIteration: break
                        pending.add(pool.submit(worker, key))
                fill()
                while pending:
                    done, _ = wait(pending, return_when=FIRST_COMPLETED)
                    for future in done: future.result(); pending.remove(future)
                    fill()
        state['status'] = 'BLOCKED_OR_INVALID' if stop.is_set() else 'COMPLETE'
    except Exception as exc:
        state.update(status='INFRA_ERROR', reason=type(exc).__name__ + ': ' + str(exc)[:300])
    finally:
        stop.set(); state['finished_at'] = timestamp(); publish()
    return 0 if state['status'] == 'COMPLETE' else 2
