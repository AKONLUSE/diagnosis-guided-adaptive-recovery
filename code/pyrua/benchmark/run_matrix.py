
from collections import deque
from pathlib import Path
from types import SimpleNamespace
import argparse,asyncio,hashlib,json,os,subprocess,sys,threading,time,re,signal
from catalog_plan import ROOT,CODE,SCRIPTS,SUITES,pinned,prepare
from matrix_support import ARMS,Admission,AdoptedProcess,profile_mismatch,slot_key,case_dir,read,jsonl,valid,resource_failure,publish,atomic_md,export_gifs
import run_paired as bridge
from collision_guardian.common import write_json,timestamp
from collision_guardian.jobs import process_identity,identity_alive,terminate_identity


def ordered_tasks(plan):
    groups={s:[r for r in plan['tasks'] if r['selected'] and r['suite']==s] for s in SUITES}
    return [groups[s][i] for i in range(max(map(len,groups.values()))) for s in SUITES if i<len(groups[s])]


def gpu_status():
    value=subprocess.check_output(['nvidia-smi','-i','1','--query-gpu=index,uuid,memory.used,memory.total','--format=csv,noheader,nounits'],text=True).strip().split(',')
    if len(value)!=4 or int(value[0])!=1:raise RuntimeError('PHYSICAL_GPU1_VERIFICATION_FAILED')
    return dict(index=1,uuid=value[1].strip(),used_mib=int(value[2]),total_mib=int(value[3]))


def cleanup_attempt(slot,attempt):
    for identity in jsonl(Path(attempt['out'])/'env_jobs.jsonl'):
        if identity_alive(identity):terminate_identity(identity)
    case=case_dir(slot,attempt);identity=read(case/'agent_job.json')
    if identity_alive(identity):terminate_identity(identity)


def run(resume=False):
    prior=read(ROOT/'MANIFEST.json') if resume else {}
    if (ROOT/'MANIFEST.json').exists() and not resume:raise RuntimeError('MATRIX_ALREADY_EXISTS')
    adopted_models=[];resume_history=None
    if resume:
        old=read(ROOT/'launch.json')['process']
        if not identity_alive(old):raise RuntimeError('RESUME_EXPECTS_IDENTIFIED_STOPPED_DISPATCHER')
        if Path(f'/proc/{old["pid"]}/stat').read_text().split()[2] not in ('T','t'):raise RuntimeError('OLD_DISPATCHER_MUST_BE_STOPPED')
        service_pids=read(ROOT/'services/service_pids.json')['children']
        if len(service_pids)!=2:raise RuntimeError('EXPECTED_TWO_RUN_OWNED_MODEL_SERVICES')
        for pid in service_pids:
            saved=read(ROOT/'gpu_owners'/f'{pid}.json');identity=process_identity(pid)
            if not identity or str(identity['start_ticks'])!=str(saved.get('start_ticks')) or identity['pgid']!=pid:
                raise RuntimeError('MODEL_SERVICE_IDENTITY_NOT_VERIFIED')
            adopted_models.append(identity)
        resume_history=ROOT/'resume_history'/time.strftime('%Y%m%d_%H%M%S');resume_history.mkdir(parents=True,exist_ok=False)
        for name in ('MANIFEST.json','launch.json','state.json','services/service_pids.json'):
            write_json(resume_history/Path(name).name,read(ROOT/name))
        os.kill(old['pid'],signal.SIGKILL)  
    plan=read(ROOT/'task_manifest.json')
    if not plan:prepare();plan=read(ROOT/'task_manifest.json')
    tasks=ordered_tasks(plan)
    if len(tasks)!=27 or len({(r['suite'],r['task']) for r in tasks})!=27:raise RuntimeError('TASK_PLAN_CHANGED_REVIEW_REQUIRED')
    release=read(CODE/'RELEASE_MANIFEST.json')
    baseline=dict(bridge_source_sha256=release['runtime_file_sha256'],
        bridge_source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=CODE,text=True).strip())
    for name,expected in baseline['bridge_source_sha256'].items():
        if hashlib.sha256((CODE/name).read_bytes()).hexdigest()!=expected:raise RuntimeError('PINNED_BRIDGE_CHANGED:'+name)
    protected=(pinned.REPO,CODE)
    before=read(ROOT/'source_before.json') if resume else {str(p):pinned.hashes(p) for p in protected}
    if not resume:write_json(ROOT/'source_before.json',before)
    manifest=dict(status='STARTING',seed=51,selected_tasks=27,planned_runs=54,requested_workers=8,
        guardian_limit=4,control_limit=4,fallback_workers=4,physical_gpu=1,top_above_tcp_m=.07,extra_top_m=0.,
        source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=pinned.REPO,text=True).strip(),
        bridge_source_commit=baseline['bridge_source_commit'],matrix_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=CODE,text=True).strip(),
        matrix_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in SCRIPTS.glob('*.py')},
        supervisor=process_identity(os.getpid()),started_at=timestamp(),formal_benchmark=False,
        resource_retry_limit=1,ordinary_task_failure_retry=False)
    if resume:
        manifest['initial_matrix_commit']=prior.get('initial_matrix_commit',prior['matrix_commit'])
        manifest['initial_matrix_sha256']=prior.get('initial_matrix_sha256',prior['matrix_sha256'])
        manifest['started_at']=prior['started_at']
        manifest['resume_history']=[*prior.get('resume_history',[]),dict(at=timestamp(),record=str(resume_history),reason='suite-specific existing native calibration routing; adopt active jobs')]
    from case_runner import calibration_for
    manifest['suite_calibrations']={s:dict(path=str(calibration_for(s)),sha256=hashlib.sha256(calibration_for(s).read_bytes()).hexdigest()) for s in SUITES}
    write_json(ROOT/'MANIFEST.json',manifest,exclusive=not resume)
    if resume:write_json(ROOT/'launch.json',dict(process=process_identity(os.getpid()),started_at=timestamp(),resumed=True))
    slots={slot_key(task,arm):dict(suite=task['suite'],task=task['task'],arm=arm,key=slot_key(task,arm),status='PENDING',attempts=[]) for task in tasks for arm in ARMS}
    queues={arm:deque(slot_key(task,arm) for task in tasks) for arm in ARMS}
    gate=Admission();active={};lock=threading.RLock();done=threading.Event();stage={'status':'预检模型服务','gpu':None}
    if resume:
        previous_state=read(resume_history/'state.json')
        gate.limit=previous_state.get('per_arm_limit',4);gate.events=previous_state.get('resource_events',[])
        for key,slot in slots.items():
            folder=ROOT/'cases'/f'{slot["suite"]}__t{slot["task"]:02d}'/slot['arm']
            for out in sorted(folder.glob('attempt_*')):
                identity=read(out/'case_job.json') or read(out/'MANIFEST.json').get('supervisor',{})
                proc=AdoptedProcess(identity,out) if identity else None
                attempt=dict(out=str(out),index=int(out.name.rsplit('_',1)[-1]),process=identity,adopted_from_initial_dispatch=True,
                    returncode=proc.poll() if proc else 1)
                slot['attempts'].append(attempt)
            if not slot['attempts']:continue
            attempt=slot['attempts'][-1];out=Path(attempt['out']);row=read(case_dir(slot,attempt)/'result.json')
            proc=AdoptedProcess(attempt['process'],out) if attempt.get('process') else None
            if proc is not None and proc.poll() is None:
                slot['status']='RUNNING';active[key]=dict(process=proc,log=(out/'supervisor.log').open('a'));gate.active[slot['arm']]+=1
            elif valid(row):slot['status']='DONE'
            elif profile_mismatch(out) and len(slot['attempts'])<2:
                attempt['setup_failure']='wrong model profile routing, original retained';slot['status']='RETRY_PENDING'
            elif resource_failure(out) and len(slot['attempts'])<2:
                gate.lower(resource_failure(out));slot['status']='RETRY_PENDING'
            else:slot['status']='ERROR';slot['error']=row.get('error') or '; '.join(row.get('agent_errors',[])) or 'existing case terminated'
        queues={arm:deque(slot_key(task,arm) for task in tasks if slots[slot_key(task,arm)]['status'] in ('PENDING','RETRY_PENDING')) for arm in ARMS}
        write_json(resume_history/'adopted_jobs.json',{k:v['process'].identity for k,v in active.items()})
    last_snapshot=0;exporter=None;export_log=None;final='INTERRUPTED'
    shared_resource_seen=False;services_paused=False;service_restarts=0
    concurrency_revision=prior.get('concurrency_revision')
    def apply_concurrency_request():
        nonlocal concurrency_revision
        control=read(ROOT/'admission_config.json')
        if not control or control.get('revision')==concurrency_revision:return
        limit=control.get('per_arm_limit')
        if limit not in (2,3,4):raise ValueError('INVALID_REQUESTED_CONCURRENCY')
        gate.set_limit(limit,control.get('reason','用户调整并发'))
        concurrency_revision=control['revision']
        manifest.setdefault('initial_requested_workers',prior.get('initial_requested_workers',prior.get('requested_workers',8)))
        manifest.update(requested_workers=limit*2,guardian_limit=limit,control_limit=limit,concurrency_revision=concurrency_revision)
        write_json(ROOT/'MANIFEST.json',manifest)
    apply_concurrency_request()
    def update(status=None):
        nonlocal last_snapshot
        with lock:
            if status is not None:stage['status']=status
            text=publish(slots,gate,stage['status'],stage['gpu'])
            if time.monotonic()-last_snapshot>=300:
                atomic_md(ROOT/'snapshots'/(time.strftime('%Y%m%d_%H%M%S')+'.md'),text);last_snapshot=time.monotonic()
    def monitor():
        while not done.wait(20):
            try:update()
            except (OSError,ValueError):pass
    update();thread=threading.Thread(target=monitor,daemon=True);thread.start()
    try:
        args=SimpleNamespace(gpu=1,planner_env=bridge.PLANNER_ENV,robosuite_root=pinned.ROBOSUITE,python=pinned.PYTHON,
            vla_endpoint=None,sam3_endpoint=None,vla_checkpoint=bridge.VLA_CHECKPOINT,sam3_checkpoint=bridge.SAM3_CHECKPOINT)
        if resume:
            for name,attribute in (('vla','vla_endpoint'),('sam3','sam3_endpoint')):
                urls=re.findall(r'http://127\.0\.0\.1:\d+',(ROOT/'services'/f'{name}.log').read_text(errors='replace'))
                if not urls:raise RuntimeError('MODEL_ENDPOINT_NOT_RECORDED')
                setattr(args,attribute,urls[-1])
            os.environ['COLLISION_GPU_OWNER_DIR']=str(ROOT/'gpu_owners')
            os.environ['COLLISION_OWNED_GPU_PIDS']=str(os.getpid())
        env=bridge.runtime_environment(args)
        env.update(COLLISION_GPU_OWNER_DIR=str(ROOT/'gpu_owners'),COLLISION_OWNED_GPU_PIDS=str(os.getpid()),HF_HUB_OFFLINE='1')
        for key in ('HTTP_PROXY','HTTPS_PROXY','NO_PROXY'):
            if key in env:os.environ[key]=env[key]
        if not resume:asyncio.run(bridge.probe_glm(env,ROOT))
        update('核对接续的共享服务' if resume else '加载共享VLA/SAM3')
        with bridge.Services(args,env,ROOT/'services') as services:
            if resume:
                services.processes=[AdoptedProcess(identity) for identity in adopted_models]
                services.ensure()
                write_json(ROOT/'services/service_pids.json',dict(owner=os.getpid(),children=[p.pid for p in services.processes],adopted=True))
            else:services.ensure();services.probe()
            shared_env=dict(services.env,PYTHONPATH=os.pathsep.join([str(ROOT),str(CODE),services.env['PYTHONPATH']]))
            
            for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):shared_env[key]='1'
            export_log=(ROOT/'gif_export.log').open('a');update('RUNNING')
            while active or any(queues.values()):
                with lock:
                    apply_concurrency_request()
                    stage['gpu']=gpu_status()
                    if stage['gpu']['total_mib']-stage['gpu']['used_mib']<1536:gate.lower('GPU1剩余显存不足1.5GiB')
                    shared_reason=resource_failure(ROOT)
                    if shared_reason and not shared_resource_seen:
                        shared_resource_seen=True;gate.lower('共享推理服务资源告警：'+shared_reason)
                        for key in active:slots[key]['attempts'][-1]['shared_resource_failure']=shared_reason
                    if any(p.poll() is not None for p in services.processes):
                        services_paused=True;gate.lower('共享推理服务退出，等待当前运行结束后以2+2重启')
                        for key in active:slots[key]['attempts'][-1]['shared_service_exit']=True
                    for key,job in list(active.items()):
                        process=job['process'];slot=slots[key];attempt=slot['attempts'][-1]
                        if process.poll() is None:continue
                        process.wait();job['log'].close();gate.finish(slot['arm']);active.pop(key)
                        cleanup_attempt(slot,attempt)
                        row=read(case_dir(slot,attempt)/'result.json')
                        attempt.update(returncode=process.returncode,finished_at=timestamp(),native_status=row.get('status'))
                        reason=resource_failure(attempt['out']) if not valid(row) else None
                        setup_retry=not valid(row) and profile_mismatch(attempt['out']) and len(slot['attempts'])<2
                        failure_text=' '.join([str(row.get('error','')),*row.get('agent_errors',[])])
                        if not valid(row) and not reason and (attempt.get('shared_resource_failure') or attempt.get('shared_service_exit')):
                            if not row or any(token in failure_text for token in ('RpcError','Connection','SERVICE_','predict','segment')):
                                reason='共享推理服务资源/退出事件影响本次运行'
                        if reason:
                            gate.lower(reason);attempt['resource_failure']=reason
                        if setup_retry:
                            attempt['setup_failure']='native profile routing mismatch';slot['status']='RETRY_PENDING';queues[slot['arm']].appendleft(key)
                        elif reason and len(slot['attempts'])<2:
                            slot['status']='RETRY_PENDING';queues[slot['arm']].append(key)
                        else:
                            slot['status']='DONE' if process.returncode==0 and valid(row) else 'ERROR'
                            if slot['status']=='ERROR':slot['error']=row.get('error') or '; '.join(row.get('agent_errors',[])) or row.get('artifact_error') or reason or f'case_runner exit {process.returncode}'
                    for arm in ARMS:
                        while queues[arm] and gate.can_start(arm) and not services_paused:
                            key=queues[arm].popleft();slot=slots[key];index=len(slot['attempts'])+1
                            out=ROOT/'cases'/f'{slot["suite"]}__t{slot["task"]:02d}'/arm/f'attempt_{index:03d}'
                            out.mkdir(parents=True,exist_ok=False)
                            attempt=dict(out=str(out),index=index,started_at=timestamp(),returncode=None)
                            slot['attempts'].append(attempt);slot['status']='RUNNING'
                            command=[pinned.PYTHON,'-B',str(SCRIPTS/'case_runner.py'),'--suite',slot['suite'],'--task',str(slot['task']),
                                '--arm',arm,'--out',str(out),'--vla-endpoint',services.vla,'--sam3-endpoint',services.sam]
                            log=(out/'supervisor.log').open('x')
                            try:process=subprocess.Popen(command,cwd=ROOT,env=shared_env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                            except BaseException:log.close();raise
                            identity=process_identity(process.pid);attempt['process']=identity;write_json(out/'case_job.json',identity)
                            active[key]=dict(process=process,log=log);gate.start(arm)
                update()
                if services_paused and not active and any(queues.values()):
                    if service_restarts>=1:raise RuntimeError('SHARED_MODEL_SERVICE_EXITED_AFTER_4WORKER_RESTART')
                    update('降到4并发，重启本轮共享服务')
                    services.close();services.processes=[];services.logs=[];services.started=False
                    services.vla=None;services.sam=None;services.env['COLLISION_OWNED_GPU_PIDS']=str(os.getpid())
                    services.ensure();services.probe();service_restarts+=1;services_paused=False
                    shared_env=dict(services.env,PYTHONPATH=os.pathsep.join([str(ROOT),str(CODE),services.env['PYTHONPATH']]))
                    for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):shared_env[key]='1'
                    update('RUNNING')
                if exporter is None or exporter.poll() is not None:
                    exporter=subprocess.Popen([pinned.PYTHON,'-B',str(Path(__file__).resolve()),'--export-gifs'],cwd=ROOT,
                        stdin=subprocess.DEVNULL,stdout=export_log,stderr=subprocess.STDOUT,start_new_session=True)
                if active or any(queues.values()):time.sleep(10)
            final='COMPLETE'
        update('导出最后的完整GIF')
        if exporter is not None:exporter.wait(timeout=600)
        export_gifs()
    except BaseException as exc:
        write_json(ROOT/'coordinator_error.json',dict(error_type=type(exc).__name__,message=str(exc)[:200] if isinstance(exc,RuntimeError) else None,at=timestamp()))
        raise
    finally:
        for key,job in list(active.items()):
            attempt=slots[key]['attempts'][-1];identity=attempt.get('process')
            if identity_alive(identity):terminate_identity(identity)
            cleanup_attempt(slots[key],attempt);job['log'].close()
            attempt.update(returncode=job['process'].poll(),finished_at=timestamp(),coordinator_interrupted=True)
            slots[key]['status']='ERROR';slots[key]['error']='协调器中断，非有效任务失败'
            gate.finish(slots[key]['arm']);active.pop(key)
        if exporter is not None and exporter.poll() is None:terminate_identity(process_identity(exporter.pid))
        if export_log:export_log.close()
        after={str(p):pinned.hashes(p) for p in protected};write_json(ROOT/'source_after.json',after)
        lines=['# 原项目与原Bridge源码校验','']
        for p in protected:
            a,b=before[str(p)],after[str(p)];changed=[n for n in a.keys()|b.keys() if a.get(n)!=b.get(n)]
            lines.append(f'`{p}`：{len(a)}个跟踪文件，变化{len(changed)}个。')
            if changed:lines.append(str(changed))
        atomic_md(ROOT/'SOURCE_CHECK.md','\n\n'.join(lines)+'\n')
        manifest.update(status=final,finished_at=timestamp(),final_per_arm_limit=gate.limit,resource_events=gate.events,shared_service_restarts=service_restarts)
        write_json(ROOT/'MANIFEST.json',manifest);done.set();thread.join(timeout=5);update(final)


def self_check():
    plan=read(ROOT/'task_manifest.json');tasks=ordered_tasks(plan)
    assert len(tasks)==27 and len({slot_key(t,a) for t in tasks for a in ARMS})==54
    assert {t['suite'] for t in tasks[:3]}==set(SUITES)
    assert [r['task'] for r in plan['tasks'] if r['suite']=='libero_goal' and not r['selected']]==[0,5,7]
    gate=Admission()
    for arm in ARMS:
        for _ in range(4):gate.start(arm)
        assert not gate.can_start(arm)
    gate.set_limit(3,'CPU requested six-worker fixture')
    assert gate.active==dict(guardian=4,control=4)
    for arm in ARMS:
        gate.finish(arm)
        assert gate.active[arm]==3 and not gate.can_start(arm)
    gate.lower('CPU resource fixture')
    assert gate.active==dict(guardian=3,control=3)
    for arm in ARMS:
        assert not gate.can_start(arm)
        gate.finish(arm);assert not gate.can_start(arm)
        gate.finish(arm);assert gate.can_start(arm)
        gate.start(arm);assert gate.active[arm]==2 and not gate.can_start(arm)
    assert valid(dict(status='COMPLETE',official_success=False))
    assert not valid(dict(status='ERROR',official_success=False))
    from case_runner import calibration_for
    for suite in SUITES:
        profile=read(calibration_for(suite))
        expected='aee92ad5' if suite=='libero_object' else 'c039cf7b'
        assert profile['nominal_sha256'].startswith(expected)
        assert all('seed54' in group for group in profile['fit_episode_groups']+profile['threshold_episode_groups'])
    print('CPU scheduler/selection checks PASS: 27 tasks, 54 slots, 4+4 -> 3+3 -> 2+2 without preempting jobs')
    print('Suite-native calibration routing/integrity and independent seed54 provenance: PASS')


def main():
    ROOT.mkdir(parents=True,exist_ok=True)
    p=argparse.ArgumentParser(description='Three-suite matrix, four Guardian plus four control lanes, safe fallback.')
    p.add_argument('--background',action='store_true');p.add_argument('--prepare',action='store_true');p.add_argument('--resume',action='store_true')
    p.add_argument('--per-arm-limit',type=int,choices=(2,3,4))
    p.add_argument('--self-check',action='store_true');p.add_argument('--export-gifs',action='store_true');args=p.parse_args()
    if args.prepare:prepare();return
    if args.self_check:self_check();return
    if args.export_gifs:export_gifs();return
    if args.per_arm_limit is not None:
        previous_control=read(ROOT/'admission_config.json')
        write_json(ROOT/'admission_config.json',dict(revision=previous_control.get('revision',0)+1,per_arm_limit=args.per_arm_limit,
            requested_at=timestamp(),reason=f'用户要求{args.per_arm_limit*2}并发：{args.per_arm_limit} Guardian + {args.per_arm_limit} Control'))
        if not args.background and not args.resume:
            print('REQUESTED_PER_ARM_LIMIT',args.per_arm_limit,flush=True);return
    if args.background:
        if (ROOT/'launch.json').exists() and not args.resume:raise RuntimeError('ALREADY_LAUNCHED')
        if args.resume:
            old=read(ROOT/'launch.json')['process']
            if not identity_alive(old):raise RuntimeError('DISPATCHER_IDENTITY_CHANGED')
            if Path(f'/proc/{old["pid"]}/stat').read_text().split()[2] not in ('T','t'):os.kill(old['pid'],signal.SIGSTOP)
            deadline=time.monotonic()+10
            while True:
                if not identity_alive(old):raise RuntimeError('DISPATCHER_EXITED_DURING_PAUSE')
                if Path(f'/proc/{old["pid"]}/stat').read_text().split()[2] in ('T','t'):break
                if time.monotonic()>=deadline:raise RuntimeError('DISPATCHER_PAUSE_CONFIRMATION_TIMEOUT')
                time.sleep(.05)
        log_path=ROOT/(f'resume_supervisor_{time.strftime("%Y%m%d_%H%M%S")}.log' if args.resume else 'supervisor.log')
        with log_path.open('x') as log:
            process=subprocess.Popen([pinned.PYTHON,'-B',str(Path(__file__).resolve()),*(['--resume'] if args.resume else [])],cwd=ROOT,
                stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        write_json(ROOT/('resume_launch.json' if args.resume else 'launch.json'),dict(process=process_identity(process.pid),started_at=timestamp()),exclusive=not args.resume)
        print('BACKGROUND_PID',process.pid,'REPORT',ROOT/'REPORT.md',flush=True);return
    run(resume=args.resume)

if __name__=='__main__':main()
