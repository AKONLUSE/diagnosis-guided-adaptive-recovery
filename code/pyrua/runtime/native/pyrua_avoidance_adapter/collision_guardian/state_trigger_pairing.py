
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import json
import os
import signal
import subprocess
import sys
import threading
import time
from urllib.parse import urlsplit

from .board_state_trigger import policy_for
from .common import read_json, write_json, timestamp, digest
from .jobs import process_identity
from .object_trajectory import seal
from .object_workflow import _replay, read_rows, provider_failure
from .transport_pairing import select_cases, native_recoveries, classify


def derive_scene(scene, reference, parent_path):
    value = dict(scene)
    value.update(activation_policy=policy_for(reference),
                 parent_scene=str(Path(parent_path).resolve()), parent_scene_sha256=scene['sha256'],
                 profile_status='STATE_TRIGGER_DIAGNOSTIC_UNCERTIFIED')
    value['sha256'] = seal(value)
    return value


def held_control_contact(out, payload):
    
    out = Path(out)
    if not all((out / name).is_file() for name in ('object_steps.jsonl', 'board_substeps.jsonl')):
        return dict(verified=False, reason='MISSING_PHYSICS_OR_HOLD_AUDIT')
    held = {r['step'] for r in read_rows(out / 'object_steps.jsonl')
            if r['hold_gt'].get('confirmed') and payload in r['hold_gt'].get('bodies', [])}
    for row in read_rows(out / 'board_substeps.jsonl'):
        if row['control_step'] in held and any(c.get('moving') and c['force_n'] >= .1 for c in row['contacts']):
            return dict(verified=True, control_step=row['control_step'], time_s=row['time_s'],
                        contacts=row['contacts'])
    return dict(verified=False)


def classify_pair(control, guardian, recovery, held_contact, provider_error=None):
    status = classify(control, guardian, recovery, provider_error)
    if status in ('INVALID_PAIR', 'BLOCKED_EXTERNAL_API'):
        return status
    if control['benchmark_success'] or not held_contact['verified']:
        return 'CONTROL_DID_NOT_VERIFY_BLOCK'
    return status


def run(args):
    from .launcher import runtime_environment, Services
    from .generation import implementation_binding, require_implementation
    from .cli import baseline_audit
    work = Path(__file__).resolve().parents[1]
    env = runtime_environment(args, verify_gpu=True)
    if os.environ.get('STATE_TRIGGER_PAIRS_BOOTSTRAPPED') != '1':
        env['STATE_TRIGGER_PAIRS_BOOTSTRAPPED'] = '1'
        os.execve(args.python, [args.python, '-B', str(work / 'scripts/replay_state_trigger_pairs.py'),
                               *[x for x in sys.argv[1:] if x != '--background']], env)
    os.environ.update(env)
    bank = read_json(args.bank / 'state.json')
    keys = sorted(k for k, r in bank['rows'].items() if k.startswith(args.suite+'__')
                  and k.endswith(f'__s{args.seed}') and r['status'] == 'FEASIBLE')
    if not keys: raise ValueError('NO_VERIFIED_BOARD_GEOMETRY_FOR_SEED')
    selected = select_cases(bank, keys)
    excluded = {}
    for task in range(10):
        key = f'{args.suite}__t{task:02d}__s{args.seed}'
        if key not in selected:
            excluded[key] = dict(status=bank['rows'].get(key, {}).get('status', 'NO_REFERENCE_IN_BANK'))
    audit = baseline_audit(); write_json(args.out / 'source_audit.json', audit)
    if audit['unreviewed_changes']: raise ValueError('SOURCE_AUDIT_FAILED')
    pin = implementation_binding()['implementation_sha256']
    env.update(PYRUA_COLLISION_EXPECTED_IMPLEMENTATION=pin, COLLISION_GPU_OWNER_DIR=str(args.out/'gpu_owners'),
               GUARDIAN_ARM='0', AVOIDANCE_ARM='0')
    os.environ.update(PYRUA_COLLISION_EXPECTED_IMPLEMENTATION=pin,
                      COLLISION_GPU_OWNER_DIR=env['COLLISION_GPU_OWNER_DIR'])
    state = dict(schema='pyrua-state-trigger-pairs-v1', status='STARTING_SERVICES',
                 requested_slots=10, planned=len(selected), rows={}, active={}, excluded=excluded,
                 suite=args.suite, seed=args.seed, gpu=args.gpu, workers=args.workers,
                 source_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=work, text=True).strip(),
                 implementation_sha256=pin, supervisor=process_identity(os.getpid()),
                 bank=str(args.bank.resolve()), bank_sha256=digest(args.bank/'state.json'),
                 calibration=str(args.calibration.resolve()), calibration_sha256=digest(args.calibration),
                 development_calibration=bool(read_json(args.calibration).get('development_only')),
                 formal_benchmark=False, prior_geometry_witness_only=True,
                 collision_model=env.get('COLLISION_PLANNER_MODEL'),
                 collision_provider_host=urlsplit(env.get('COLLISION_API_BASE', '')).hostname,
                 control_policy='fresh no-recovery replay; same initial state, program and sealed state-trigger scene',
                 main_policy='frozen source main program and VLA chunks; recovery inference remains live',
                 started_at=timestamp())
    lock = threading.RLock(); stop = threading.Event(); last_report = [0.]
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    signal.signal(signal.SIGINT, lambda *_: stop.set())

    def publish():
        with lock:
            state['heartbeat'] = timestamp(); write_json(args.out/'state.json', state)
            lines = ['# Spatial state-trigger Guardian/control comparison', '',
                     f"Status: {state['status']}; finished: {len(state['rows'])}/{state['planned']} pairs; requested slots: 10",
                     f"GPU: physical {args.gpu}; workers: {args.workers}; model: {state['collision_model']}",
                     'Development diagnostics; fixed source main program; old physical witnesses certify prior geometry only.',
                     'Control is rerun with the new trigger. Invalid/unblocked cases are retained separately.', '',
                     '| Case | Status | Control inserted / official | Guardian inserted / official | Waypoint recoveries |',
                     '|---|---|---|---|---:|']
            for key, row in sorted(state['rows'].items()):
                a, b = row.get('bare', {}), row.get('guardian', {})
                lines.append(f"| {key} | {row['status']} | {a.get('injection_placed')} / {a.get('benchmark_success')} | {b.get('injection_placed')} / {b.get('benchmark_success')} | {row.get('native_recovery', {}).get('waypoint_recovered')} |")
            lines += ['', '## Slots without a validated source board', '']
            lines += [f"- {k}: {v['status']}" for k, v in sorted(excluded.items())]
            (args.out/'REPORT.md').write_text('\n'.join(lines)+'\n')
            if time.monotonic()-last_report[0] >= 300 or state['status'] in ('COMPLETE', 'INFRA_ERROR', 'STOPPED'):
                with (args.out/'progress_5min.jsonl').open('a') as stream:
                    stream.write(json.dumps(dict(timestamp=state['heartbeat'], status=state['status'],
                                      finished=len(state['rows']), planned=state['planned'],
                                      active=state['active']))+'\n')
                last_report[0] = time.monotonic()

    def heartbeat():
        while not stop.wait(20): publish()

    def worker(key):
        folder = args.out/'cases'/key; folder.mkdir(parents=True, exist_ok=True)
        try:
            require_implementation(pin)
            parent = selected[key]['scene']; original = read_json(parent)
            reference = read_json(original['derived_reference'])
            scene = derive_scene(original, reference, parent); path = folder/'scene.json'
            write_json(path, scene, exclusive=True)
            with lock:
                state['active'][key] = dict(phase='CONTROL', started_at=timestamp()); publish()
            control = _replay(args, services, scene['source'], path, folder/'control', guardian=False)
            contact = held_control_contact(folder/'control', scene['payload'])
            with lock:
                state['active'][key]['phase'] = 'GUARDIAN'; publish()
            guardian = _replay(args, services, scene['source'], path, folder/'guardian', guardian=True)
            recovery = native_recoveries(folder/'guardian'); provider = provider_failure(folder/'guardian')
            result = dict(status=classify_pair(control, guardian, recovery, contact, provider),
                          scene=str(path), scenario_sha256=scene['sha256'], bare=control, guardian=guardian,
                          held_control_contact=contact, native_recovery=recovery, provider_error=provider)
        except Exception as exc:
            result = dict(status='INFRA_ERROR', reason=type(exc).__name__+': '+str(exc)[:300])
        write_json(folder/'paired_result.json', result)
        with lock:
            state['rows'][key] = result; state['active'].pop(key, None); publish()

    threading.Thread(target=heartbeat, daemon=True).start(); publish()
    try:
        with Services(args, env, args.out/'services') as services:
            services.ensure(); state['status'] = 'RUNNING'; publish()
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                futures = [pool.submit(worker, key) for key in selected if not stop.is_set()]
                for future in as_completed(futures): future.result()
        state['status'] = 'STOPPED' if stop.is_set() else 'COMPLETE'
    except Exception as exc:
        state.update(status='INFRA_ERROR', reason=type(exc).__name__+': '+str(exc)[:300])
    finally:
        stop.set(); state['finished_at'] = timestamp(); publish()
    return 0 if state['status'] == 'COMPLETE' else 2
