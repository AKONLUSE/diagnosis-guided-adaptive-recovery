
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace
import csv
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time

from .common import Case, digest, read_json, timestamp, write_json
from .jobs import identity_alive, process_identity, run_process
from .unified_disturbances import KINDS, exposure, task_binding

WORK = Path(__file__).resolve().parents[1]
REPO = WORK.parent
ARMS = ('control', 'all_guardians')
SUITES = ('libero_spatial', 'libero_goal', 'libero_object')
TERMINAL = {'COMPLETE', 'INFRA_ERROR', 'NOT_APPLICABLE', 'STOPPED'}


def atomic(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.pending')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
    os.replace(tmp, path)


def read(path, default=None):
    return read_json(path) if Path(path).exists() else ({} if default is None else default)


def slot_id(kind, suite, task, arm):
    return f'{kind}__{suite}__t{task:02d}__{arm}'


def build_slots(catalog, parse_problem, seed, disturbance_seed):
    catalog_rows = {}
    for suite in SUITES:
        for task in range(10):
            case, cfg = catalog(Case(suite, task, seed, disturbance_seed))
            catalog_rows[suite, task] = (case, cfg, parse_problem(cfg['libero']['bddl_file']))
    slots = []
    for kind in KINDS:
        for task in range(10):
            for suite in SUITES:
                case, cfg, parsed = catalog_rows[suite, task]
                binding = task_binding(parsed, kind, disturbance_seed)
                for arm in ARMS:
                    slots.append(dict(id=slot_id(kind, suite, task, arm), arm=arm, kind=kind,
                                      suite=suite, task=task, seed=seed, disturbance_seed=disturbance_seed,
                                      case=case.as_dict(), config=cfg, disturbance=binding))
    return slots


def verify(root):
    manifest = read(root / 'MANIFEST.json')
    commit = subprocess.check_output(['git', '-C', str(REPO), 'rev-parse', 'HEAD'], text=True).strip()
    if commit != manifest['source_commit'] or subprocess.check_output(['git', '-C', str(REPO), 'status', '--porcelain']):
        raise RuntimeError('UNIFIED_SOURCE_CHANGED')
    for name, item in manifest['bindings'].items():
        if digest(item['path']) != item['sha256']:
            raise RuntimeError('UNIFIED_BINDING_CHANGED:' + name)
    return manifest


def summarize(root):
    plan = read(root / 'PLAN.json')
    state = read(root / 'state.json')
    rows = []
    for slot in plan['slots']:
        record = read(root / 'jobs' / (slot['id'] + '.json'))
        rows.append(dict(id=slot['id'], arm=slot['arm'], kind=slot['kind'], suite=slot['suite'],
                         task=slot['task'], status=record.get('status', 'PENDING'),
                         official_success=record.get('official_success'),
                         fired=record.get('exposure', {}).get('fired'),
                         realized=record.get('exposure', {}).get('realized'),
                         all_guardians_verified=record.get('all_guardians_verified'),
                         result_path=record.get('result_path'), error=record.get('error')))

    def group(selected):
        valid = [r for r in selected if r['status'] == 'COMPLETE']
        return dict(planned=len(selected), completed=len(valid), successes=sum(r['official_success'] is True for r in valid),
                    success_rate=(sum(r['official_success'] is True for r in valid) / len(valid)) if valid else None,
                    infrastructure_errors=sum(r['status'] == 'INFRA_ERROR' for r in selected),
                    not_applicable=sum(r['status'] == 'NOT_APPLICABLE' for r in selected),
                    fired=sum(r['fired'] is True for r in valid), realized=sum(r['realized'] is True for r in valid))
    pairs = {}
    for r in rows:
        pairs.setdefault((r['kind'], r['suite'], r['task']), {})[r['arm']] = r
    matched = [p for p in pairs.values() if all(p.get(a, {}).get('status') == 'COMPLETE' for a in ARMS)]
    summary = dict(schema='pyrua-unified-summary-v1', updated_at=timestamp(), status=state.get('status'),
                   planned=len(rows), terminal=sum(r['status'] in TERMINAL for r in rows),
                   running=sum(r['status'] == 'RUNNING' for r in rows),
                   overall={a: group([r for r in rows if r['arm'] == a]) for a in ARMS},
                   by_disturbance={k: {a: group([r for r in rows if r['kind'] == k and r['arm'] == a]) for a in ARMS} for k in KINDS},
                   by_suite={s: {a: group([r for r in rows if r['suite'] == s and r['arm'] == a]) for a in ARMS} for s in SUITES},
                   matched_pairs=dict(count=len(matched),
                       successes={a: sum(p[a]['official_success'] is True for p in matched) for a in ARMS},
                       both_exposed=sum(all(p[a]['fired'] is True for a in ARMS) for p in matched)),
                   denominator='All applicable, infrastructure-valid assigned executions; untriggered disturbances remain in this denominator. N/A and infrastructure errors are separate.')
    atomic(root / 'SUMMARY.json', summary)
    with (root / 'RESULTS.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    lines = ['# Unified Guardian experiment', '', f'Updated: {summary["updated_at"]}',
             f'Status: {summary["status"]}; terminal {summary["terminal"]}/{len(rows)}; running {summary["running"]}', '',
             'All Guardian arm enables legacy grasp/hold/placement recovery, GMO collision recovery, and interrupted-VLA endpoint recovery together.',
             'Control disables all recovery modules. Both arms receive the same assigned disturbance protocol and seed.', '',
             '| Disturbance | Control success/completed | All Guardian success/completed | Control / Guardian exposed |',
             '|---|---:|---:|---:|']
    for kind in KINDS:
        c, g = (summary['by_disturbance'][kind][a] for a in ARMS)
        lines.append(f'| {kind} | {c["successes"]}/{c["completed"]} | {g["successes"]}/{g["completed"]} | {c["fired"]} / {g["fired"]} |')
    lines += ['', f'Matched completed pairs: {len(matched)}; successes: {summary["matched_pairs"]["successes"]}',
              '', summary['denominator'], '', 'Per-suite rates: SUMMARY.json; all slots and artifact paths: RESULTS.csv.']
    (root / 'REPORT.md').write_text('\n'.join(lines) + '\n')
    return summary


def plan(args):
    from .cli import catalog
    from libero.libero.envs.bddl_utils import robosuite_parse_problem
    if subprocess.check_output(['git', '-C', str(REPO), 'status', '--porcelain']):
        raise RuntimeError('PIN_A_CLEAN_SOURCE_BEFORE_PLANNING')
    root = args.run_root.resolve()
    root.mkdir(parents=True, exist_ok=False)
    for name in ('jobs', 'cases', 'logs', 'services', 'gpu_owners', 'configs'):
        (root / name).mkdir()
    config = read(WORK / 'collision_guardian/configs/live_step_v1.json')
    config['board_size_m'] = [.15, .012, .20]
    atomic(root / 'configs/board.json', config)
    profiles = {'object': args.calibration_object, 'spatial_goal': args.calibration_spatial_goal}
    bindings = {'board': dict(path=str(root / 'configs/board.json'), sha256=digest(root / 'configs/board.json'))}
    bindings.update({name: dict(path=str(path.resolve()), sha256=digest(path)) for name, path in profiles.items()})
    slots = build_slots(catalog, robosuite_parse_problem, args.seed, args.disturbance_seed)
    atomic(root / 'PLAN.json', dict(schema='pyrua-unified-plan-v1', slots=slots))
    manifest = dict(schema='pyrua-unified-manifest-v1', created_at=timestamp(),
                    source_commit=subprocess.check_output(['git', '-C', str(REPO), 'rev-parse', 'HEAD'], text=True).strip(),
                    source=str(REPO), bindings=bindings, seed=args.seed, disturbance_seed=args.disturbance_seed,
                    gpu=args.gpu, workers=args.workers, workers_per_arm=args.workers_per_arm,
                    model=args.model, collision_model='deepseek-flash',
                    planner_env=str(args.planner_env.resolve()), robosuite_root=str(args.robosuite_root.resolve()),
                    python=args.python, case_timeout_s=args.case_timeout, previous_run=str(args.previous_run) if args.previous_run else None,
                    arms=ARMS, kinds=KINDS, suites=SUITES, planned=360,
                    avoidance=dict(geometry_source='rgbd', endpoint_target_source='rgbd',
                        algorithm='encore-instances-v2', capture_profile='encore-four-view-rgbd-512',
                        prompt='original-encore-world-waypoints-v3', gmo_threshold=0.8),
                    scope='Each of six disturbances separately across all thirty tasks; one fixed seed; full recovery stack versus control.')
    atomic(root / 'MANIFEST.json', manifest)
    atomic(root / 'state.json', dict(status='PLANNED', created_at=timestamp(), supervisor=None, heartbeat=None))
    summarize(root)
    print(json.dumps(dict(run_root=str(root), planned=len(slots), applicable=sum(s['disturbance']['applicable'] for s in slots))))


def case(args):
    from .launcher import Services, runtime_environment
    from .live_runner import run_live_case
    from .cli import preflight
    root = args.run_root.resolve()
    manifest = verify(root)
    slot = next(s for s in read(root / 'PLAN.json')['slots'] if s['id'] == args.slot)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    if not slot['disturbance']['applicable']:
        result = dict(status='NOT_APPLICABLE', reason=slot['disturbance']['reason'])
        atomic(out / 'unified_case.json', result)
        return 0
    env = runtime_environment(args, verify_gpu=True)
    args.suite, args.task = slot['suite'], slot['task']
    args.seeds, args.disturbance_seeds = [slot['seed']], [slot['disturbance_seed']]
    check = preflight(args, env)
    atomic(out / 'preflight.json', check)
    if not check['ok']:
        atomic(out / 'unified_case.json', dict(status='INFRA_ERROR', error='PREFLIGHT_BLOCKED', details=check['errors']))
        return 2
    cfg = dict(slot['config'], unified_disturbance=slot['disturbance'])
    profile = manifest['bindings']['object' if slot['suite'] == 'libero_object' else 'spatial_goal']['path']
    board = manifest['bindings']['board']['path'] if slot['kind'] == 'collision' else None
    native_case = Case(slot['suite'], slot['task'], slot['seed'], slot['disturbance_seed'], slot['case']['cell'])
    enabled = slot['arm'] == 'all_guardians'
    with Services(args, env, out / 'services') as services:
        actual = run_live_case(native_case, cfg, out / 'case', services, board,
                               avoidance_calibration=profile if enabled else None, all_guardians=enabled)
    evidence = actual.get('evidence') or {}
    env_file = out / 'case/evidence' / ('live_environment.json' if board else 'clean_environment.json')
    environment = read(env_file)
    events_path = out / 'case/tool_events.jsonl'
    events = [json.loads(s) for s in events_path.open() if s.strip()] if events_path.exists() else []
    codes = {r.get('event') for r in events}
    expected = {'COLLISION_GUARDIAN_ARMED', 'GUARDIAN_RECOVERY_ARMED', 'GRASP_ENDPOINT_RECOVERY_ARMED'}
    verified = (environment.get('all_guardians_enabled') is True and expected <= codes) if enabled else (
        environment.get('original_guardian_enabled') is False and environment.get('collision_recovery_enabled') is False and not (expected & codes))
    if enabled:
        verified = bool(verified and environment.get('avoidance_geometry_source') == 'rgbd'
                        and environment.get('endpoint_target_source') == 'rgbd'
                        and environment.get('gt_endpoint_target_source') is False
                        and environment.get('avoidance_gmo_threshold') == 0.8)
    from .clean_validation import infra_evidence, is_infrastructure_error
    infrastructure = actual.get('status') != 'COMPLETE' or is_infrastructure_error(infra_evidence(out / 'case', agent_returncode=actual.get('agent_returncode')))
    result = dict(status='COMPLETE' if verified and not infrastructure else 'INFRA_ERROR',
                  official_success=evidence.get('benchmark_success'), sim_steps=evidence.get('sim_steps'),
                  all_guardians_verified=verified, recovery_mode=actual.get('recovery_mode'),
                  exposure=exposure(out / 'case/evidence', slot['disturbance']),
                  error=(None if verified and not infrastructure else 'GUARDIAN_ACTIVATION_MISMATCH' if not verified else actual.get('error_type', 'RUNNER_INFRASTRUCTURE_ERROR')),
                  result_path=str(out / 'case/live_result.json'))
    atomic(out / 'unified_case.json', result)
    return 0 if result['status'] == 'COMPLETE' else 2


def supervise(args):
    from .launcher import Services, runtime_environment
    root = args.run_root.resolve()
    manifest = verify(root)
    stop, lock = threading.Event(), threading.RLock()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    state = dict(status='WAITING_FOR_GPU', supervisor=process_identity(os.getpid()), started_at=timestamp(), heartbeat=timestamp())
    atomic(root / 'state.json', state)

    def publish(status=None):
        with lock:
            if status:
                state['status'] = status
            state['heartbeat'] = timestamp()
            atomic(root / 'state.json', state)
            summarize(root)

    def beat():
        while not stop.wait(30):
            publish()
    threading.Thread(target=beat, daemon=True).start()
    previous = Path(manifest['previous_run']) if manifest.get('previous_run') else None
    def previous_alive():
        ident = read(previous / 'state.json').get('supervisor') if previous else None
        if not identity_alive(ident):
            return False
        try:
            return Path(f'/proc/{int(ident["pid"])}/stat').read_text().rsplit(')', 1)[1].split()[0] not in ('Z', 'X')
        except FileNotFoundError:
            return False
    while previous_alive():
        if stop.wait(10):
            return 2
    while int(subprocess.check_output(['nvidia-smi', '-i', str(args.gpu), '--query-gpu=memory.used', '--format=csv,noheader,nounits'], text=True).strip()) > 512:
        if stop.wait(10):
            return 2
    env = runtime_environment(args, verify_gpu=True)
    env.update(COLLISION_GPU_OWNER_DIR=str(root / 'gpu_owners'), COLLISION_OWNED_GPU_PIDS=str(os.getpid()))
    slots = read(root / 'PLAN.json')['slots']
    publish('STARTING_SERVICES')
    try:
        with Services(args, env, root / 'services') as services:
            services.ensure()
            services.probe()
            state['services'] = dict(vla=services.vla, sam3=services.sam)
            publish('MEASURING_GPU_CAPACITY')
            from .unified_capacity import measure
            capacity = measure(services, root, slots, manifest, args.workers_per_arm)
            args.workers_per_arm = capacity['selected_workers_per_arm']
            state['effective_workers_per_arm'] = args.workers_per_arm
            state['effective_workers'] = 2 * args.workers_per_arm
            state['gpu_capacity'] = capacity
            publish('RUNNING')

            def run(slot):
                path = root / 'jobs' / (slot['id'] + '.json')
                if read(path).get('status') in TERMINAL:
                    return read(path)
                result = dict(status='STOPPED' if stop.is_set() else 'NOT_APPLICABLE' if not slot['disturbance']['applicable'] else 'RUNNING', started_at=timestamp())
                atomic(path, result)
                if result['status'] != 'RUNNING':
                    publish()
                    return result
                for attempt in (1, 2):
                    out = root / 'cases' / slot['kind'] / slot['suite'] / f't{slot["task"]:02d}' / slot['arm'] / f'attempt{attempt:02d}'
                    command = [args.python, '-B', str(WORK / 'run_unified_suite.py'), 'case', '--run-root', str(root), '--slot', slot['id'], '--out', str(out),
                               '--python', args.python, '--gpu', str(args.gpu), '--robosuite-root', str(args.robosuite_root), '--planner-env', str(args.planner_env), '--model', args.model,
                               '--vla-endpoint', services.vla, '--sam3-endpoint', services.sam]
                    with (root / 'logs' / f'{slot["id"]}__a{attempt}.log').open('x') as log:
                        proc = run_process(command, cwd=WORK, env=services.env, stdout=log, timeout_s=args.case_timeout,
                            on_start=lambda ident: atomic(path, dict(result, process=ident, attempt=attempt, out=str(out))))
                    result = read(out / 'unified_case.json', dict(status='INFRA_ERROR', error='CASE_RESULT_MISSING'))
                    result.update(attempt=attempt, finished_at=timestamp(), returncode=proc['returncode'], out=str(out))
                    atomic(path, result)
                    if result['status'] != 'INFRA_ERROR' or stop.is_set():
                        break
                publish()
                return result

            
            
            for kind in KINDS:
                state['active_disturbance'] = kind
                publish()
                pools = {arm: ThreadPoolExecutor(max_workers=args.workers_per_arm,
                                                thread_name_prefix=arm) for arm in ARMS}
                try:
                    futures = [pools[s['arm']].submit(run, s) for s in slots if s['kind'] == kind]
                    for future in as_completed(futures):
                        future.result()
                finally:
                    for pool in pools.values():
                        pool.shutdown(wait=True)
                if stop.is_set():
                    break
            publish('STOPPED' if stop.is_set() else 'COMPLETE')
            return 0 if not stop.is_set() else 2
    except Exception as exc:
        state['error'] = type(exc).__name__ + ': ' + str(exc)[:500]
        publish('INFRA_ERROR')
        raise
    finally:
        stop.set()
        state['finished_at'] = timestamp()
        publish()


def parser():
    p = argparse.ArgumentParser(description='Version-pinned paired experiments with all recovery modules enabled together.')
    p.add_argument('action', choices=['plan', 'start', '_supervise', 'case', 'status'])
    p.add_argument('--run-root', type=Path, required=True)
    p.add_argument('--out', type=Path)
    p.add_argument('--slot')
    p.add_argument('--seed', type=int, default=51)
    p.add_argument('--disturbance-seed', type=int, default=700)
    p.add_argument('--gpu', type=int, default=1)
    p.add_argument('--workers-per-arm', type=int, default=4)
    p.add_argument('--case-timeout', type=float, default=2400)
    p.add_argument('--python', default=sys.executable)
    p.add_argument('--planner-env', type=Path, required=True)
    p.add_argument('--robosuite-root', type=Path, required=True)
    p.add_argument('--calibration-object', type=Path)
    p.add_argument('--calibration-spatial-goal', type=Path)
    p.add_argument('--model', default='openai-chat:glm-5.3-flash')
    p.add_argument('--vla-checkpoint', type=Path, default=Path('/disk/shepherd/.models/pi05-libero'))
    p.add_argument('--sam3-checkpoint', type=Path, default=Path('/disk/shepherd/.models/sam3/sam3.pt'))
    p.add_argument('--vla-endpoint')
    p.add_argument('--sam3-endpoint')
    p.add_argument('--previous-run', type=Path)
    p.add_argument('--background', action='store_true')
    return p


def main():
    args = parser().parse_args()
    if args.workers_per_arm < 1:
        raise ValueError('workers-per-arm must be positive')
    args.workers = 2 * args.workers_per_arm
    from .gpu import physical_index
    physical_index(args.gpu)
    from .launcher import runtime_environment
    if os.environ.get('PYRUA_UNIFIED_BOOTSTRAPPED') != str(WORK):
        env = runtime_environment(args, verify_gpu=False)
        env['PYRUA_UNIFIED_BOOTSTRAPPED'] = str(WORK)
        os.execve(args.python, [args.python, '-B', str(WORK / 'run_unified_suite.py'), *sys.argv[1:]], env)
    if args.action == 'plan':
        plan(args)
    elif args.action == 'start' and args.background:
        verify(args.run_root)
        command = [args.python, '-B', str(WORK / 'run_unified_suite.py'), '_supervise', *sys.argv[2:]]
        command = [x for x in command if x != '--background']
        with (args.run_root / 'supervisor.log').open('a') as log:
            proc = subprocess.Popen(command, cwd=WORK, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        record = dict(process=process_identity(proc.pid), started_at=timestamp(), run_root=str(args.run_root))
        atomic(args.run_root / 'SUPERVISOR.json', record)
        print(json.dumps(record))
    elif args.action in ('start', '_supervise'):
        return supervise(args)
    elif args.action == 'case':
        return case(args)
    else:
        print(json.dumps(summarize(args.run_root), indent=2))
    return 0
