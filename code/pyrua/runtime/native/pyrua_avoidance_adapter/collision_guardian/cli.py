
from __future__ import annotations
import argparse
from dataclasses import replace
import importlib.metadata
import os
from pathlib import Path
import subprocess
import sys
from .common import (Case, SEEDS, SUITES, PACKAGE, digest, matrix, read_json,
                     write_json, timestamp, verify_baseline)


def catalog(case):
    from libero.libero import benchmark, get_libero_path
    suite = benchmark.get_benchmark_dict()[case.suite]()
    task = suite.get_task(case.task)
    path = Path(get_libero_path('bddl_files'))/task.problem_folder/task.bddl_file
    rows = read_json(PACKAGE/'configs/task_catalog.json')
    match = [r for r in rows if r['suite']==case.suite and r['bddl']==path.name]
    if len(match) != 1:
        raise ValueError('TASK_CATALOG_MAPPING_MISMATCH')
    case = replace(case, cell=match[0]['cell'])
    cfg = dict(libero=dict(suite=case.suite,task_id=case.task,bddl_file=str(path.resolve()),
        seed=case.seed,episode=case.seed,task_order_index=0,horizon=10000,language=task.language,
        init_states_file=None,guardian_overhead=True,record_every=0), table_z=0.,
        safety=dict(workspace_x=[-.45,.45],workspace_y=[-.45,.45],workspace_z=[-.02,1.30],
                    guardian_enforce_workspace_z_upper_bound=False),episode_boundary_owner='worker',
        dependencies={name:importlib.metadata.version(name) for name in ('robosuite','mujoco')})
    if os.environ.get('LIBERO_ROBOT_BASE'):
        cfg['libero']['robots']=[os.environ['LIBERO_ROBOT_BASE']]
    return case, cfg


def selected(args):
    suites = [args.suite] if args.suite else SUITES
    tasks = [args.task] if args.task is not None else range(10)
    seeds = args.seeds or [51,52,53]
    disturbances = args.disturbance_seeds or [SEEDS.get(s,700+s-51) for s in seeds]
    if len(disturbances) != len(seeds):
        raise ValueError('one independent disturbance seed is required per task seed')
    return [Case(s,t,seed,dist) for s in suites for t in tasks for seed,dist in zip(seeds,disturbances)]


def calibration_for(args, suite):
    if getattr(args, 'encore_calibrations', None):
        from .calibration_profiles import encore_profile
        return encore_profile(suite, args.encore_calibrations)
    return args.calibration


def baseline_audit(root=None):
    changed = verify_baseline(root)
    accepted_record = read_json(PACKAGE/'accepted_existing_diffs.json')
    accepted_hashes = {
        row['path']: row['accepted_current_sha256']
        for row in accepted_record.get('files', [])
    }
    authorized_record = read_json(PACKAGE/'authorized_adapter_changes.json') if (
        PACKAGE/'authorized_adapter_changes.json'
    ).is_file() else {'files': []}
    authorized_hashes = {
        row['path']: row['after_sha256']
        for row in authorized_record.get('files', [])
    }
    base = Path(root) if root is not None else PACKAGE.parents[1]
    accepted = []
    authorized = []
    for path in changed:
        candidate = base/path
        if (
            path in authorized_hashes
            and candidate.is_file()
            and digest(candidate) == authorized_hashes[path]
        ):
            authorized.append(path)
        elif (
            path in accepted_hashes
            and candidate.is_file()
            and digest(candidate) == accepted_hashes[path]
        ):
            accepted.append(path)
    return dict(
        accepted_existing_diffs=accepted,
        authorized_adapter_changes=authorized,
        unreviewed_changes=[
            path for path in changed
            if path not in accepted and path not in authorized
        ],
    )


def preflight(args, env, *, models=True):
    errors = []
    audit = baseline_audit()
    if audit['unreviewed_changes']:
        errors.append('ORIGINAL_BASELINE_CHANGED')
    for name in ('numpy','scipy','mujoco','robosuite','imageio','omegaconf'):
        try:
            importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            errors.append('MISSING_DEPENDENCY:'+name)
    try:
        version = importlib.metadata.version('robosuite')
        if not version.startswith('1.4.'):
            errors.append('TARGET_LIBERO_REQUIRES_ROBOSUITE_1_4')
    except importlib.metadata.PackageNotFoundError:
        pass
    if getattr(args, 'action', None) == 'paired':
        try:
            profiles = [calibration_for(args, case.suite) for case in selected(args)]
        except ValueError as exc:
            errors.append('GMO_CALIBRATION_INVALID:' + str(exc))
        else:
            if any(not profile or not Path(profile).is_file() for profile in profiles):
                errors.append('PYRUA_GMO_CALIBRATION_REQUIRED')
    if models:
        for prefix in ('vla','sam3'):
            if not getattr(args,prefix+'_endpoint') and not (getattr(args,prefix+'_checkpoint') and
                    Path(getattr(args,prefix+'_checkpoint')).exists()):
                errors.append(prefix.upper()+'_CHECKPOINT_OR_ENDPOINT_REQUIRED')
        if not env.get('OPENAI_API_KEY') or not env.get('OPENAI_BASE_URL'):
            errors.append('PROJECT_PLANNER_ENV_REQUIRED')
    return dict(ok=not errors,errors=errors,
                baseline_changed_files=audit['unreviewed_changes'],
                accepted_existing_changed_files=audit['accepted_existing_diffs'],
                authorized_adapter_changed_files=audit['authorized_adapter_changes'],
                physical_gpu=args.gpu,horizon=10000,planned=len(selected(args)))


def run_matrix(args, env):
    from .bank import SceneBank
    from .generation import reference_binding,generate_scene,read_json_lines,implementation_binding,require_implementation
    from .launcher import Services, record
    from .evaluator import replay
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    rows = selected(args)
    records = [dict(case=c.as_dict(),status='PENDING') for c in rows]
    manifest = dict(schema='pyrua-collision-run-v1',started_at=timestamp(),horizon=10000,
        comparison='bare-vs-original-plus-collision',mode=args.action,rows=records)
    borrowed = bool(getattr(args, 'encore_calibrations', None))
    if borrowed:
        env['PYRUA_COLLISION_ALLOW_FOREIGN_CALIBRATION'] = '1'
        env['PYRUA_COLLISION_CALIBRATION_SOURCE'] = (
            'Encore Bridge runtime calibration (temporary suite-aware override)')
    foreign_override = (
        os.environ.get('PYRUA_COLLISION_ALLOW_FOREIGN_CALIBRATION') == '1' or
        env.get('PYRUA_COLLISION_ALLOW_FOREIGN_CALIBRATION') == '1')
    if args.action == 'paired' and (args.calibration or borrowed) and foreign_override:
        selected_profiles = {
            case.suite: str(calibration_for(args, case.suite).resolve())
            for case in rows
        }
        manifest['calibration'] = dict(
            mode='BORROWED_FOREIGN_OVERRIDE',
            source=(env.get('PYRUA_COLLISION_CALIBRATION_SOURCE','unspecified')
                    if borrowed else 'explicit foreign profile'),
            path=(str(args.encore_calibrations.resolve()) if borrowed
                  else str(args.calibration.resolve())),
            suite_profiles=selected_profiles,
            formal_pyrua_40_20=False,
            nominal_model_identity_overridden=True)
    write_json(out/'manifest.json',manifest)
    require_existing = bool(getattr(args, 'require_existing_reference', False))
    missing_reference = any(not (args.reference_root/c.suite/f't{c.task:02d}'/f's{c.seed}'/'reference.json').is_file() for c in rows)
    needs_models = args.action == 'paired' or (
        not require_existing and missing_reference and
        args.action in ('record', 'collect', 'build-bank'))
    check = preflight(args,env,models=needs_models)
    write_json(out/'preflight.json',check)
    if not check['ok']:
        for row in records:
            row.update(status='PREFLIGHT_BLOCKED',reasons=check['errors'])
        write_json(out/'manifest.json',manifest)
        report(out,manifest)
        return 2
    pin=implementation_binding()
    manifest['implementation']=pin
    env['PYRUA_COLLISION_EXPECTED_IMPLEMENTATION']=pin['implementation_sha256']
    bank = SceneBank(args.bank_root)
    with Services(args,env,out/'services') as services:
        for i, original in enumerate(rows):
            try:
                require_implementation(pin['implementation_sha256'])
                if baseline_audit()['unreviewed_changes']:
                    raise RuntimeError('ORIGINAL_BASELINE_CHANGED')
            except RuntimeError as exc:
                for pending in records[i:]:pending.update(status='SOURCE_CHANGED_ABORTED',reason=str(exc))
                write_json(out/'manifest.json',manifest);report(out,manifest)
                return 2
            row = records[i]
            try:
                case,cfg = catalog(original)
                row['case'] = case.as_dict()
                row['status'] = 'RECORDING_OR_REUSING_CLEAN'
                write_json(out/'manifest.json',manifest)
                pointer = args.reference_root/case.suite/f't{case.task:02d}'/f's{case.seed}'/'reference.json'
                if args.action not in ('record', 'collect') and pointer.is_file():
                    pointer_value = read_json(pointer)
                    reference = Path(pointer_value['reference'])
                elif require_existing:
                    row.update(status='BLOCKED_MISSING_CLEAN_REFERENCE',
                               reason=str(pointer))
                    continue
                else:
                    reference = record(case,cfg,args.reference_root,services)
                row['reference'] = str(reference)
                if args.action in ('record','collect'):
                    row['status'] = 'RECORDED'
                    continue
                row['status'] = 'RESOLVING_SCENE'
                write_json(out/'manifest.json',manifest)
                binding = reference_binding(reference)
                result = bank.resolve(case,binding,
                    lambda c,folder: generate_scene(c,folder,reference,allow_halfway=not args.strict_only))
                row.update(status=result['status'], scene_status=result['status'], bank=result.get('scenario'), reason=result.get('reason'))
                if args.action == 'paired' and result['status'] in bank.READY:
                    meta = read_json(reference/'private_program_metadata.json')
                    scene = read_json(result['scenario'])
                    case_out = out/'cases'/f'{case.suite}__t{case.task:02d}__s{case.seed}__d{case.disturbance_seed}'
                    case_out.mkdir(parents=True)
                    services.ensure()
                    calibration = calibration_for(args, case.suite)
                    for arm in ('bare','guardian'):
                        if arm == 'guardian' and not calibration:
                            row['guardian'] = dict(status='GMO_CALIBRATION_REQUIRED')
                            continue
                        
                        
                        command = [args.python,'-m','collision_guardian.cli','replay','--config',meta['config'],
                            '--program',meta['program'],'--snapshot',result['snapshot'],
                            '--scenario',result['scenario'],'--out',str(case_out/arm),'--gpu',str(args.gpu)]
                        command += ['--calibration',str(Path(calibration).resolve())]
                        if arm=='guardian':
                            command += ['--combined',
                                        '--vla-endpoint',services.vla,'--sam3-endpoint',services.sam]
                        child_env = dict(services.env)
                        with (case_out/(arm+'.log')).open('x') as log:
                            executed = subprocess.run(command,cwd=PACKAGE.parent,env=child_env,
                                stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,timeout=1800)
                        path = case_out/arm/'results.jsonl'
                        row[arm] = read_json_lines(path)[-1] if path.is_file() else dict(status='PROCESS_ERROR',returncode=executed.returncode)
                    row['status'] = 'PAIRED_COMPLETE' if all('benchmark_success' in row.get(a,{}) for a in ('bare','guardian')) else 'PAIRED_INCOMPLETE'
            except Exception as exc:
                row.update(status='ERROR',error_type=type(exc).__name__,reason=str(exc)[:300])
            finally:
                write_json(out/'manifest.json',manifest)
                report(out,manifest)
                print(f'[{i+1}/{len(rows)}] {row["case"]} {row["status"]}',flush=True)
    manifest['finished_at'] = timestamp()
    write_json(out/'manifest.json',manifest)
    report(out,manifest)
    return 0 if all(r['status'] in ('RECORDED','V3_READY','BACKUP_VERIFIED_UNCERTIFIED','PAIRED_COMPLETE') for r in records) else 2


def report(out, manifest):
    from .outcome import report as write_report
    write_report(out, manifest)


def run_live(args, env):
    from .generation import implementation_binding
    from .launcher import Services
    from .step_injection import load_injection_config
    from .live_runner import run_live_case

    rows = selected(args)
    if len(rows) != 1:
        raise ValueError('LIVE_REQUIRES_EXACTLY_ONE_SUITE_TASK_AND_SEED')
    if args.injection_config is None:
        raise ValueError('LIVE_INJECTION_MODE_AND_CONFIG_REQUIRED')
    live_config = load_injection_config(args.injection_config)
    if args.injection_mode != live_config.mode:
        raise ValueError('LIVE_INJECTION_MODE_CONFIG_MISMATCH')
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    case, cfg = catalog(rows[0])
    implementation = implementation_binding()
    env['PYRUA_COLLISION_EXPECTED_IMPLEMENTATION'] = implementation['implementation_sha256']
    check = preflight(args, env, models=True)
    write_json(out / 'preflight.json', check, exclusive=True)
    manifest = {
        'schema': 'pyrua-live-run-v1',
        'started_at': timestamp(),
        'mode': live_config.mode,
        'profile_status': getattr(live_config, 'profile_status', 'EXPERIMENTAL'),
        'injection_config': str(args.injection_config.resolve()),
        'injection_config_sha256': live_config.sha256,
        'recovery_mode': (
            'collision-guardian' if args.collision_recovery
            else 'original-guardian' if args.guardian_recovery
            else 'disabled'
        ),
        'avoidance_calibration': (
            str(args.calibration.resolve()) if args.calibration else None
        ),
        'case': case.as_dict(),
        'horizon': 10000,
        'implementation': implementation,
    }
    if not check['ok']:
        manifest.update(status='PREFLIGHT_BLOCKED', reasons=check['errors'])
        write_json(out / 'manifest.json', manifest, exclusive=True)
        write_json(out / 'live_result.json', manifest, exclusive=True)
        return 2
    manifest['status'] = 'RUNNING'
    write_json(out / 'manifest.json', manifest, exclusive=True)
    with Services(args, env, out / 'services') as services:
        result = run_live_case(
            case,
            cfg,
            out / 'case',
            services,
            args.injection_config,
            guardian_recovery=args.guardian_recovery,
            collision_recovery=args.collision_recovery,
            avoidance_calibration=args.calibration,
        )
    manifest.update(
        status=result['status'],
        finished_at=timestamp(),
        result=str((out / 'case' / 'live_result.json').resolve()),
    )
    if result.get('evidence'):
        manifest['official_result'] = live_official_result(result['evidence'])
    write_json(out / 'manifest.json', manifest)
    return 0 if result['status'] == 'COMPLETE' else 2


def live_official_result(evidence):
    injection = (
        evidence.get('injection')
        or (evidence.get('diagnostic') or {}).get('injection')
        or {}
    )
    return {
        'benchmark_success': evidence.get('benchmark_success'),
        'official_success': evidence.get('official_success'),
        'injection': injection,
        'step_injection': evidence.get('step_injection'),
    }


def parser():
    p=argparse.ArgumentParser(description='PyRUA collision launcher: matrix, record, bank, paired, calibration, physics.')
    p.add_argument('action',choices=['matrix','preflight','record','collect','build-bank','paired',
                                     'live','replay','calibrate','physics-check','audit','object-trajectory'])
    p.add_argument('--stage',choices=['collect','build','validate','paired','all'],default='all')
    p.add_argument('--tasks',type=int,nargs='+')
    p.add_argument('--source-run',type=Path,help='reuse hash-validated clean Object records from an earlier run')
    p.add_argument('--gpu',type=int,default=1)
    p.add_argument('--python',default=sys.executable)
    p.add_argument('--robosuite-root',type=Path,default=None)
    p.add_argument('--suite',choices=SUITES)
    p.add_argument('--task',type=int)
    p.add_argument('--seeds',type=int,nargs='+')
    p.add_argument('--disturbance-seeds',type=int,nargs='+')
    p.add_argument('--out',type=Path)
    p.add_argument('--bank-root',type=Path,default=PACKAGE.parents[3]/'experiments/pyrua_guardian_collision/seed_bank')
    p.add_argument('--reference-root',type=Path,default=PACKAGE.parents[3]/'experiments/pyrua_guardian_collision/recordings')
    p.add_argument('--planner-env',type=Path)
    p.add_argument('--model')
    p.add_argument('--vla-endpoint')
    p.add_argument('--sam3-endpoint')
    p.add_argument('--vla-checkpoint',type=Path,default=os.environ.get('PI05_CHECKPOINT_PATH'))
    p.add_argument('--sam3-checkpoint',type=Path,default=os.environ.get('SAM3_CHECKPOINT_PATH'))
    profiles=p.add_mutually_exclusive_group()
    profiles.add_argument('--calibration',type=Path)
    profiles.add_argument('--encore-calibrations',type=Path,
        help='temporary suite-aware Encore profile directory (object.json, spatial_goal.json)')
    p.add_argument('--strict-only',action='store_true')
    p.add_argument('--combined',action='store_true')
    p.add_argument('--collision-only',action='store_true')
    p.add_argument('--config',type=Path)
    p.add_argument('--program',type=Path)
    p.add_argument('--snapshot',type=Path)
    p.add_argument('--scenario',type=Path)
    p.add_argument(
        '--injection-mode',
        choices=['live-velocity-v1', 'live-step-v1'],
    )
    p.add_argument('--injection-config',type=Path)
    recovery = p.add_mutually_exclusive_group()
    recovery.add_argument(
        '--guardian-recovery',
        action='store_true',
        help='enable the original Guardian recovery macros (legacy only)',
    )
    recovery.add_argument(
        '--collision-recovery',
        action='store_true',
        help='enable GMO collision Guardian through AVOIDANCE_ARM=1',
    )
    p.add_argument('--live-action-z',type=float,default=0.0,
        help='synthetic native z action for live physics-check only')
    p.add_argument('--collection-root',type=Path)
    p.add_argument('--train',type=Path,nargs='+')
    p.add_argument('--validation',type=Path,nargs='+')
    p.add_argument('--background',action='store_true')
    p.add_argument('--require-existing-reference',action='store_true')
    return p


def main():
    args=parser().parse_args()
    clean_actions = {'record', 'collect', 'build-bank', 'paired', 'calibrate',
                     'matrix', 'audit'}
    if args.action in clean_actions and (
            args.injection_mode is not None or args.injection_config is not None):
        parser().error('this action never enables live injection')
    if (args.injection_mode is None) != (args.injection_config is None):
        parser().error('--injection-mode and --injection-config must be supplied together')
    if args.action == 'live' and args.injection_mode not in (
            'live-velocity-v1', 'live-step-v1'):
        parser().error('live requires an explicit injection mode')
    if args.action == 'physics-check' and args.injection_config is not None:
        if args.injection_mode not in ('live-velocity-v1', 'live-step-v1'):
            parser().error('live physics-check requires an injection mode')
    if args.action == 'replay' and args.injection_config is not None:
        if args.scenario or args.calibration or args.combined or args.collision_only:
            parser().error('live replay cannot be combined with fixed scenes or recovery modes')
    from .gpu import physical_index
    physical_index(args.gpu)
    if args.action=='matrix':
        value=dict(schema='pyrua-collision-matrix-v1',cases=[c.as_dict() for c in selected(args)])
        if args.out:
            write_json(args.out,value,exclusive=True)
        else:
            import json
            print(json.dumps(value,indent=2))
        return 0
    if args.action=='audit':
        audit=baseline_audit()
        print('ACCEPTED_EXISTING_DIFFS: '+str(audit['accepted_existing_diffs']))
        print('AUTHORIZED_ADAPTER_CHANGES: '+str(audit['authorized_adapter_changes']))
        print('UNREVIEWED_CHANGES: '+str(audit['unreviewed_changes']))
        return int(bool(audit['unreviewed_changes']))
    if args.action=='calibrate':
        from .calibration import fit,fit_directory
        if args.collection_root:
            profiles=fit_directory(args.collection_root,args.out)
            return 0 if profiles and all(p['status']=='READY' for p in profiles.values()) else 2
        fit(args.train or [],args.validation or [],args.out)
        return 0
    from .launcher import runtime_environment
    env=runtime_environment(args,verify_gpu=args.action!='preflight')
    
    
    if os.environ.get('PYRUA_COLLISION_BOOTSTRAPPED')!='1':
        env['PYRUA_COLLISION_BOOTSTRAPPED']='1'
        os.execve(args.python,[args.python,'-m','collision_guardian.cli',*sys.argv[1:]],env)
    os.environ.update(env)
    from .generation import require_implementation
    require_implementation(os.environ.get('PYRUA_COLLISION_EXPECTED_IMPLEMENTATION'))
    if args.action=='preflight':
        check=preflight(args,env)
        if args.out: write_json(args.out,check,exclusive=True)
        print(check)
        return 0 if check['ok'] else 2
    if args.out is None:
        from datetime import datetime
        from zoneinfo import ZoneInfo
        stamp=datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d_%H%M%S')
        if args.action == 'live':
            suffix = (f"{args.suite or 'three-suites'}__task{args.task}__seed"
                      f"{(args.seeds or [51])[0]}__{args.injection_mode}")
        else:
            suffix = 'three-suites__seed51-52-53'
        args.out=(PACKAGE.parents[3]/'experiments/pyrua_guardian_collision'/
                  f'{stamp}__{args.action}__{suffix}')
    if args.background:
        if args.out.exists(): raise ValueError('background output must be fresh')
        args.out.parent.mkdir(parents=True,exist_ok=True)
        raw=[v for v in sys.argv[1:] if v!='--background']
        if '--out' not in raw:raw+=['--out',str(args.out)]
        with args.out.with_suffix('.background.log').open('x') as log:
            proc=subprocess.Popen([args.python,'-m','collision_guardian.cli',*raw],cwd=PACKAGE.parent,env=env,
                stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        write_json(args.out.with_suffix('.background.json'),dict(pid=proc.pid,out=str(args.out)),exclusive=True)
        print('BACKGROUND_PID',proc.pid,'OUT',args.out)
        return 0
    if args.action=='object-trajectory':
        from .object_workflow import run
        return run(args, env)
    if args.action=='replay':
        from .evaluator import replay
        result=replay(args.config,args.program,args.snapshot,args.out,
            scenario=read_json(args.scenario) if args.scenario else None,combined=args.combined,
            collision_only=args.collision_only,
            calibration=args.calibration,vla_endpoint=args.vla_endpoint,sam3_endpoint=args.sam3_endpoint,
            injection_config=args.injection_config)
        return int(bool(result.get('program_returncode') or result.get('artifact_error')))
    if args.action=='live':
        return run_live(args, env)
    if args.action=='physics-check':
        if args.injection_config is not None:
            from .live_physics_check import run as run_live_physics_check
            result = run_live_physics_check(args, env)
            return 0 if result.get('status') == 'PASS' else 2
        from .physics_check import run
        run(args.out)
        return 0
    return run_matrix(args,env)


if __name__=='__main__':
    raise SystemExit(main())
