

from __future__ import annotations
import argparse,json,os,signal,subprocess,sys,threading,time,shutil
from collections import Counter
from concurrent.futures import ThreadPoolExecutor,wait,FIRST_COMPLETED
from pathlib import Path
WORK=Path(__file__).resolve().parents[1];sys.path.insert(0,str(WORK))
from collision_guardian.common import read_json,write_json,timestamp,digest
from collision_guardian.jobs import process_identity,RunLock

EXPERIMENTS=Path('/disk/shepherd/experiments/pyrua_guardian_collision_port')
SOURCES=((EXPERIMENTS/'object_trajectory_board_v1_20261030_collection','object_manifest.json'),
         (EXPERIMENTS/'spatial_goal_trajectory_20261030_queue_r2','state.json'))


def export(root):
    from collision_guardian.object_workflow import publish_reference
    from collision_guardian.object_trajectory import candidates
    rows=[]
    for source,filename in SOURCES:
        manifest=read_json(source/filename)
        for key,old in manifest['rows'].items():
            if '__' in key:suite,task,seed=key.split('__')
            else:suite='libero_object';task,seed=key.split('_')
            name=f'{suite}__{task}__{seed}';folder=root/'cases'/name
            row=dict(case_id=name,suite=suite,task=int(task[1:]),seed=int(seed[1:]),original_status=old['status'],source_manifest=str(source/filename))
            pointer=old.get('pointer')
            if not pointer:
                old_ref=source/'cases'/key/'reference.json'
                pointer=read_json(old_ref)['source']['pointer']
            row['pointer']=pointer
            p=read_json(pointer)
            if p['status']!='CLEAN_SUCCEEDED':
                row.update(status=p['status']);rows.append(row);continue
            folder.mkdir(parents=True,exist_ok=True)
            try:
                refpath=folder/'reference.json'
                if refpath.exists():raise ValueError('EXPORT_REQUIRES_FRESH_OUTPUT')
                ref=publish_reference(pointer,refpath)
                proposal,rejections=candidates(ref)
                row.update(status='REFERENCE_READY',reference=str(refpath.resolve()),reference_sha256=digest(refpath),
                           transport=ref['transport'],cpu_candidates=len(proposal),cpu_rejections=rejections,
                           frames=len(ref['W']),official_success=True)
            except Exception as exc:
                row.update(status='REFERENCE_REJECTED',reason=type(exc).__name__+': '+str(exc)[:400])
            rows.append(row)
    result=dict(schema='pyrua-trajectory-board-index-v2',created_at=timestamp(),
                source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=WORK,text=True).strip(),
                rows=rows,counts=dict(Counter(row['status'] for row in rows)))
    write_json(root/'references.json',result,exclusive=True)
    return result


def summary(root,state):
    write_json(root/'state.json',state)
    lines=[f"# Transport trajectory board bank {state['policy']}",'',f"Status: {state['status']}",
           f"Finished: {len(state['rows'])}/{state['planned']}",'',
           '| Case | Status |','|---|---|']
    lines += [f"| {key} | {row['status']} |" for key,row in sorted(state['rows'].items())]
    (root/'REPORT.md').write_text('\n'.join(lines)+'\n')


def run(a):
    from collision_guardian.launcher import runtime_environment
    env=runtime_environment(a,verify_gpu=True)
    if os.environ.get('TRAJECTORY_BANK_BOOTSTRAPPED')!='1':
        env['TRAJECTORY_BANK_BOOTSTRAPPED']='1'
        os.execve(a.python,[a.python,'-B',str(Path(__file__).resolve()),*[x for x in sys.argv[1:] if x!='--background']],env)
    os.environ.update(env)
    from collision_guardian.generation import implementation_binding,require_implementation
    from collision_guardian.launcher import Services
    from collision_guardian.object_workflow import _command,validate_slot
    from collision_guardian.cli import baseline_audit
    from collision_guardian.object_trajectory import BOARD_SIZE
    from collision_guardian.transport_board_v3 import SIZES
    root=a.out
    if a.reuse_bank and not (root/'references.json').exists():
        write_json(root/'references.json',read_json(a.reuse_bank/'references.json'),exclusive=True)
    index=read_json(root/'references.json') if (root/'references.json').exists() else export(root)
    audit=baseline_audit();write_json(root/'source_audit.json',audit)
    if audit['unreviewed_changes']:raise ValueError('SOURCE_AUDIT_FAILED')
    pin=implementation_binding()['implementation_sha256']
    env.update(PYRUA_COLLISION_EXPECTED_IMPLEMENTATION=pin,COLLISION_GPU_OWNER_DIR=str(root/'gpu_owners'))
    os.environ.update(PYRUA_COLLISION_EXPECTED_IMPLEMENTATION=pin,COLLISION_GPU_OWNER_DIR=env['COLLISION_GPU_OWNER_DIR'])
    slots=[row for row in index['rows'] if row['status']=='REFERENCE_READY' and (not a.cases or row['case_id'] in a.cases)]
    state=dict(schema='pyrua-trajectory-board-validation-'+a.policy,status='STARTING_SERVICES',planned=len(slots),
               evidence_reuse=str(a.reuse_bank) if a.reuse_bank else None,rows={},active={},workers=a.workers,gpu=a.gpu,
               board_size_m=BOARD_SIZE if a.policy=='v2' else None,board_size_tiers_m=[BOARD_SIZE] if a.policy=='v2' else list(SIZES),
               reference_source_commit=index['source_commit'],source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=WORK,text=True).strip(),policy=a.policy,implementation_sha256=pin,supervisor=process_identity(os.getpid()),started_at=timestamp())
    lock=threading.RLock();stop=threading.Event()
    signal.signal(signal.SIGTERM,lambda *_:stop.set());signal.signal(signal.SIGINT,lambda *_:stop.set())
    def publish():
        with lock:state['heartbeat']=timestamp();summary(root,state)
    def heartbeat():
        while not stop.wait(20):publish()
    threading.Thread(target=heartbeat,daemon=True).start();publish()
    def worker(row,services):
        name=row['case_id'];folder=root/'cases'/name
        folder.mkdir(parents=True,exist_ok=True)
        if a.reuse_bank:
            previous=a.reuse_bank/'cases'/name
            if not (folder/'reference.json').exists():
                shutil.copy2(row['reference'],folder/'reference.json')
            generation=previous/'boards/generation.json'
            if generation.exists() and read_json(generation).get('candidates'):
                (folder/'boards').mkdir(exist_ok=True)
                shutil.copy2(generation,folder/'boards/generation.json')
            for control in previous.glob('validation_*/control'):
                if (control/'results.jsonl').exists():
                    target=folder/control.parent.name/'control';target.parent.mkdir(exist_ok=True)
                    if not target.exists():target.symlink_to(control.resolve(),target_is_directory=True)
        with lock:state['active'][name]=dict(stage='BUILD',started_at=timestamp());publish()
        try:
            require_implementation(pin)
            if digest(row['reference'])!=row['reference_sha256']:raise ValueError('REFERENCE_CHANGED')
            command=[a.python,'-B','-m','collision_guardian.object_witness','--build','--reference',row['reference'],'--out',str(folder/'boards')]
            if a.policy=='v3':command.append('--v3')
            if not (folder/'boards/generation.json').exists():
                proc=_command(a,services,command,folder/'build.log')
                if proc['returncode']:raise RuntimeError('BUILD_PROCESS_FAILED')
            generation=read_json(folder/'boards/generation.json')
            if not generation['candidates']:result=dict(status='NO_SAFE_BOARD',generation=generation)
            else:
                with lock:state['active'][name]['stage']='CONTROL_AND_WITNESS';publish()
                result=validate_slot(a,services,folder,paired=False)
            result['reference']=row['reference'];write_json(folder/'bank_result.json',result)
        except Exception as exc:
            result=dict(status='INFRA_ERROR',reason=type(exc).__name__+': '+str(exc)[:400]);stop.set()
            write_json(folder/'bank_result.json',result)
        with lock:state['rows'][name]=result;state['active'].pop(name,None);publish()
        return result
    try:
        with Services(a,env,root/'services') as services:
            services.ensure();state['status']='RUNNING';publish()
            with ThreadPoolExecutor(max_workers=a.workers) as pool:
                slots_iter=iter(slots);pending=set()
                def fill():
                    while len(pending)<a.workers and not stop.is_set():
                        try:row=next(slots_iter)
                        except StopIteration:break
                        pending.add(pool.submit(worker,row,services))
                fill()
                while pending:
                    done,_=wait(pending,return_when=FIRST_COMPLETED)
                    for future in done:future.result();pending.remove(future)
                    fill()
        state['status']='BLOCKED_INFRA_OR_STOPPED' if stop.is_set() else 'COMPLETE'
    except Exception as exc:state.update(status='INFRA_ERROR',reason=type(exc).__name__+': '+str(exc)[:400])
    finally:stop.set();state['finished_at']=timestamp();publish()
    return 0 if state['status']=='COMPLETE' else 2


def main():
    p=argparse.ArgumentParser(description='Export audited GT references and validate frozen transport boards, no Guardian.');p.add_argument('action',choices=['export','run','status'])
    p.add_argument('--reuse-bank',type=Path);p.add_argument('--cases',nargs='+');p.add_argument('--policy',choices=['v2','v3'],default='v3');p.add_argument('--out',type=Path,required=True);p.add_argument('--background',action='store_true');p.add_argument('--workers',type=int,default=4)
    p.add_argument('--gpu',type=int,default=1);p.add_argument('--python',default=sys.executable);p.add_argument('--robosuite-root',type=Path)
    p.add_argument('--planner-env',type=Path);p.add_argument('--model',default='openai-chat:glm-5.3-flash')
    p.add_argument('--vla-endpoint');p.add_argument('--sam3-endpoint');p.add_argument('--vla-checkpoint',type=Path);p.add_argument('--sam3-checkpoint',type=Path)
    a=p.parse_args()
    if not 1<=a.workers<=4:p.error('workers must be 1..4')
    from collision_guardian.gpu import physical_index
    physical_index(a.gpu)
    a.out.mkdir(parents=True,exist_ok=True)
    if a.action=='status':
        d=read_json(a.out/'state.json');print(json.dumps(dict(status=d['status'],planned=d['planned'],completed=len(d['rows']),active=d['active'],counts=dict(Counter(r['status'] for r in d['rows'].values())))));return 0
    if a.action=='export':print(json.dumps(export(a.out)['counts']));return 0
    if a.background:
        args=[x for x in sys.argv[1:] if x!='--background']
        with (a.out/'supervisor.log').open('x') as log:
            proc=subprocess.Popen([a.python,'-B',str(Path(__file__).resolve()),*args],cwd=WORK,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        write_json(a.out/'launch.json',dict(process=process_identity(proc.pid),out=str(a.out.resolve()),started_at=timestamp()),exclusive=True)
        print('BACKGROUND_PID',proc.pid,'OUT',a.out);return 0
    with RunLock(a.out/'supervisor.lock'):return run(a)

if __name__=='__main__':raise SystemExit(main())
