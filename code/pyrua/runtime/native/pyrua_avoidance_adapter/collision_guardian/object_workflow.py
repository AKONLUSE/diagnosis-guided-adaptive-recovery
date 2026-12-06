
from __future__ import annotations
import os
from pathlib import Path
import subprocess
import time
from .common import Case, SEEDS, digest, read_json, write_json, timestamp
from .jobs import process_identity
from .object_trajectory import SCHEMA, extract_reference, build_candidates

PILOT = (0, 1, 4)


def read_rows(path):
    import json
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def resolve_goal_bodies(bodies, goals, regions):
    from .gt_state import goal_entities, matches_entity
    result = {}
    for role in ('source', 'receiver'):
        refs = {regions.get(name, {}).get('target') or name for name in goal_entities(goals, role)}
        found = [body for body in bodies if matches_entity(body, refs)]
        if len(found) != 1:
            raise ValueError('AMBIGUOUS_'+role.upper()+'_IDENTITY')
        result[role] = found[0]
    return result


def publish_reference(pointer, target):
    from .clean_validation import validate_clean_reference
    from bddl.parsing import scan_tokens
    from .gt_state import goal_entities
    p=validate_clean_reference(pointer,require_success=True)
    reference=Path(p['reference']); rows=read_rows(reference/'object_steps.jsonl')
    goals=read_json(reference/'object_identity.json')['goal_state']
    tokens = scan_tokens(filename=read_json(reference/'private_program_metadata.json')['bddl'])
    regions = {}
    for group in tokens[1:]:
        if isinstance(group, list) and group and group[0] == ':regions':
            for region in group[1:]:
                owner = next((item[1] for item in region[1:] if item[0] == ':target'), None)
                if owner:
                    regions[owner+'_'+region[0]] = dict(target=owner)
    entities = resolve_goal_bodies(rows[0]['object_poses'], goals, regions)
    value=extract_reference(rows,entities['source'],entities['receiver'],official_success=True)
    value['B']['goal_regions'] = list(goal_entities(goals, 'receiver'))
    meta=read_json(reference/'private_program_metadata.json')
    meta['reference']=str(reference.resolve())
    meta['pointer']=str(Path(pointer).resolve())
    meta['object_steps_sha256']=digest(reference/'object_steps.jsonl')
    value['source']=meta
    write_json(target,value,exclusive=True)
    return value


def _command(args, services, command, log):
    from .jobs import run_process
    env=dict(services.env)
    env['COLLISION_OWNED_GPU_PIDS']=services._owned_gpu_pids()
    with Path(log).open('x') as stream:
        return run_process(command,cwd=Path(__file__).resolve().parent.parent,env=env,
                           stdout=stream,timeout_s=2400)


def _replay(args, services, meta, scene, out, *, guardian=False):
    cmd=[args.python,'-B','-m','collision_guardian.cli','replay','--gpu',str(args.gpu),
         '--config',meta['config'],'--program',meta['program'],'--snapshot',meta['snapshot'],
         '--out',str(out),'--scenario',str(scene),'--vla-endpoint',services.vla,
         '--sam3-endpoint',services.sam]
    if args.robosuite_root:cmd+=['--robosuite-root',str(args.robosuite_root)]
    if guardian:
        if not args.calibration:raise ValueError('OBJECT_GUARDIAN_CALIBRATION_REQUIRED')
        cmd+=['--collision-only','--calibration',str(args.calibration)]
    result=_command(args,services,cmd,out.with_suffix('.log'))
    path=out/'results.jsonl'
    if not path.is_file():return dict(status='INFRA_ERROR',process=result)
    return read_rows(path)[-1]


def impact(control, out, payload):
    rows=read_rows(out/'private_contacts.jsonl') if (out/'private_contacts.jsonl').exists() else []
    contacts=[r for r in rows if any(c.get('robot') or c.get('other_body')==payload
                                    for c in r.get('moving_board_contacts',[]))]
    held_contacts=[r for r in contacts if payload in r.get('carried_bodies',[])]
    valid=bool(control.get('injection_placed') and held_contacts and
               control.get('program_returncode')==0 and not control.get('artifact_error'))
    return dict(placed=bool(control.get('injection_placed')),contact=bool(contacts),
                held_contact=bool(held_contacts),first_contact_step=control.get('first_contact_step'),
                official_success=control.get('benchmark_success'),
                blocking_verified=valid and control.get('benchmark_success') is False)


def provider_failure(out):
    path=Path(out)/'collision/avoidance.jsonl'
    if not path.exists():
        return None
    terms=('http error 402','payment required','http error 401','http error 403',
           'http error 429','insufficient balance','quota exhausted')
    for event in read_rows(path):
        reason=str(event.get('reason',''))
        if any(term in reason.lower() for term in terms):
            return reason[:200]
    return None


def validate_slot(args, services, case_root, *, paired):
    generated=read_json(case_root/'boards/generation.json'); ref=read_json(case_root/'reference.json')
    tests=[]; selected=None
    for index,path in enumerate(generated['candidates']):
        scene=read_json(path); base=case_root/f'validation_{index:02d}';base.mkdir(exist_ok=True)
        control_out=base/'control'
        if (control_out/'results.jsonl').exists():control=read_rows(control_out/'results.jsonl')[-1]
        else:control=_replay(args,services,ref['source'],path,control_out)
        verdict=impact(control,control_out,scene['payload'])
        tests.append(dict(scene=path,control=control,impact=verdict))
        if not verdict['blocking_verified']:continue
        directions=('over','left','right','under') if scene.get('schema')=='pyrua-transport-board-v3' else ('over','left','right')
        for direction in directions:
            variants=('eef','payload','raw') if scene.get('schema')=='pyrua-transport-board-v3' else ('eef',)
            later_available=False
            strategies=(('compact','early'),('compact','late'),('clearance','early'),('clearance','late')) if scene.get('schema')=='pyrua-transport-board-v3' else (('compact','early'),)
            for route_policy,policy in strategies:
                if policy=='late' and not later_available:continue
                for variant in variants:
                    label='witness_'+direction+('_clearance' if route_policy=='clearance' else '')+('_late' if policy=='late' else '')+('' if variant=='eef' else '_'+variant)
                    out=base/label
                    if not (out/'witness.json').exists():
                        cmd=[args.python,'-B','-m','collision_guardian.object_witness','--reference',str(case_root/'reference.json'),
                             '--scenario',path,'--direction',direction,'--out',str(out)]
                        if scene.get('schema')=='pyrua-transport-board-v3':
                            cmd+=['--continuation',variant,'--rejoin-policy',policy,'--route-policy',route_policy]
                        _command(args,services,cmd,out.with_suffix('.log'))
                    witness=read_json(out/'witness.json') if (out/'witness.json').exists() else dict(status='INFRA_ERROR')
                    if witness.get('verified'):
                        selected=dict(scene=path,impact=verdict,witness=witness);break
                    if policy=='early':later_available=later_available or witness.get('later_clear_rejoin_index') is not None
                    
                    
                    if policy=='early' and later_available and witness.get('error'):break
                    if ((witness.get('error') and not witness.get('bypass_completed'))
                            or witness.get('status')=='INFRA_ERROR'):break
                if selected:break
            if selected:break
        if selected:break
    status='FEASIBLE' if selected else 'NO_VERIFIED_FEASIBLE_BOARD'
    if selected and paired:
        guardian_out=case_root/'guardian'
        guardian=(read_rows(guardian_out/'results.jsonl')[-1] if (guardian_out/'results.jsonl').exists()
                  else _replay(args,services,ref['source'],selected['scene'],guardian_out,guardian=True))
        selected['guardian']=guardian
        failure=provider_failure(guardian_out)
        if failure:
            guardian['infrastructure_error']=failure
            status='BLOCKED_EXTERNAL_API'
        else:
            status='PAIRED_COMPLETE' if guardian.get('program_returncode')==0 and not guardian.get('artifact_error') else 'GUARDIAN_INFRA_ERROR'
    result=dict(status=status,tests=tests,selected=selected,updated_at=timestamp())
    write_json(case_root/'validation.json',result)
    return result


def run(args, env):
    from .cli import catalog, preflight
    from .launcher import Services, record_clean
    from .generation import implementation_binding,require_implementation
    root=Path(args.out);root.mkdir(parents=True,exist_ok=True)
    tasks=args.tasks or ([args.task] if args.task is not None else list(range(10)))
    if args.suite not in (None,'libero_object') or any(t not in range(10) for t in tasks):
        raise ValueError('OBJECT_TASKS_ONLY')
    args.suite='libero_object'
    seeds=args.seeds or [51,52,53]
    pinned=implementation_binding()['implementation_sha256']
    os.environ['PYRUA_COLLISION_EXPECTED_IMPLEMENTATION']=pinned
    env=dict(env,PYRUA_COLLISION_EXPECTED_IMPLEMENTATION=pinned,
             COLLISION_GPU_OWNER_DIR=str(root/'gpu_owners'))
    os.environ['COLLISION_GPU_OWNER_DIR']=env['COLLISION_GPU_OWNER_DIR']
    manifest_path=root/'object_manifest.json'
    source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    if manifest_path.exists():
        manifest=read_json(manifest_path)
        if manifest['implementation_sha256']!=pinned:raise ValueError('OBJECT_RUN_SOURCE_CHANGED')
    else:
        manifest=dict(schema=SCHEMA,started_at=timestamp(),status='RUNNING',model=args.model or 'openai-chat:glm-5.3-flash',
                      horizon=10000,physical_gpu=args.gpu,implementation_sha256=pinned,source_commit=source_commit,
                      planned=[dict(task=t,seed=s) for t in tasks for s in seeds],
                      source_run=str(args.source_run) if args.source_run else None,
                      supervisor=process_identity(os.getpid()),rows={})
    args.model=manifest['model']
    write_json(manifest_path,manifest)
    check=preflight(args,env,models=args.stage in ('all','collect','validate','paired'))
    write_json(root/'preflight.json',check)
    if not check['ok']:raise ValueError('OBJECT_PREFLIGHT_BLOCKED:'+','.join(check['errors']))
    pilot=[(t,51) for t in PILOT if t in tasks and 51 in seeds]
    rest=[(t,s) for t in tasks for s in seeds if (t,s) not in pilot]
    with Services(args,env,root/'services') as services:
        
        if args.stage in ('all','collect','validate','paired'):
            services.ensure()
        for number,(task,seed) in enumerate(pilot+rest):
            if args.stage=='all' and number==len(pilot) and pilot:
                feasible=any(v.get('selected') and v.get('status')=='PAIRED_COMPLETE' for k,v in manifest['rows'].items() if k in [f't{t:02d}_s{s}' for t,s in pilot])
                if not feasible:
                    manifest['status']='PILOT_BLOCKED';break
            require_implementation(pinned)
            key=f't{task:02d}_s{seed}'; case_root=root/'cases'/key;case_root.mkdir(parents=True,exist_ok=True)
            if manifest['rows'].get(key,{}).get('status') in ('PAIRED_COMPLETE','CLEAN_TASK_FAILED','CLEAN_INCOMPLETE','NO_GT_TRANSPORT','NO_SAFE_BOARD','NO_VERIFIED_FEASIBLE_BOARD'):
                continue
            manifest['active']=key;manifest['heartbeat']=timestamp();write_json(manifest_path,manifest)
            try:
                case,cfg=catalog(Case('libero_object',task,seed,SEEDS.get(seed,700+seed-51)))
                cfg['object_trajectory_reference']=True
                clean_root = root/'clean'
                if args.source_run:
                    previous = args.source_run/'clean'/case.suite/f't{case.task:02d}'/f's{case.seed}'/'reference.json'
                    if previous.is_file():
                        clean_root = args.source_run/'clean'
                pointer=clean_root/case.suite/f't{task:02d}'/f's{seed}'/'reference.json'
                if args.stage in ('all','collect'):
                    pointer=record_clean(case,cfg,clean_root,services,max_retries=1)
                if not (case_root/'reference.json').exists():
                    p=read_json(pointer)
                    if p.get('status')!='CLEAN_SUCCEEDED':
                        manifest['rows'][key]=dict(status=p.get('status','CLEAN_INCOMPLETE'),pointer=str(pointer))
                        if p.get('status')=='INFRA_ERROR':
                            manifest['status']='BLOCKED_COLLECTION_INFRA';break
                        continue
                    try:publish_reference(pointer,case_root/'reference.json')
                    except ValueError as exc:
                        manifest['rows'][key]=dict(status='NO_GT_TRANSPORT',reason=str(exc));continue
                result=dict(status='REFERENCE_READY')
                if args.stage in ('all','build','validate','paired'):
                    if not (case_root/'boards/generation.json').exists():
                        
                        cmd=[args.python,'-B','-m','collision_guardian.object_witness','--build',
                             '--reference',str(case_root/'reference.json'),'--out',str(case_root/'boards')]
                        proc=_command(args,services,cmd,case_root/'build.log')
                        if proc['returncode'] or not (case_root/'boards/generation.json').exists():raise RuntimeError('BOARD_BUILD_FAILED; inspect build.log')
                    generated=read_json(case_root/'boards/generation.json')
                    result=dict(status='BOARD_READY' if generated['candidates'] else 'NO_SAFE_BOARD',generation=generated)
                    if generated['candidates'] and args.stage in ('all','validate','paired'):
                        result=validate_slot(args,services,case_root,paired=args.stage in ('all','paired'))
                manifest['rows'][key]=result
                if result['status']=='BLOCKED_EXTERNAL_API':
                    manifest['status']='BLOCKED_EXTERNAL_API';break
            except Exception as exc:
                manifest['rows'][key]=dict(status='INFRA_ERROR',reason=type(exc).__name__+': '+str(exc)[:500])
            finally:
                manifest['heartbeat']=timestamp();write_json(manifest_path,manifest)
        else:manifest['status']='COMPLETE'
    manifest.pop('active',None);manifest['finished_at']=timestamp();write_json(manifest_path,manifest)
    report=['# Object trajectory board v1', '', 'Status: '+manifest['status'], '', '| Case | Status |','|---|---|']
    report += [f'| {k} | {v["status"]} |' for k,v in manifest['rows'].items()]
    (root/'REPORT.md').write_text('\n'.join(report)+'\n')
    return 0 if manifest['status']=='COMPLETE' else 2
