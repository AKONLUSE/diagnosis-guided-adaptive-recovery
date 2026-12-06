import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import tarfile
import tempfile
import time
import psutil
from board_protocol import GROUPS, PILOT_CELLS, PROTOCOL_VERSION, METRICS, capabilities, group_flags
from paper_report import write, report

CODE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(CODE/'main'))
from run_board_insert import select_cases
from run_full_disturbances import read_progress, failed, terminate_tree
DEFAULT_DATA=Path('/disk/shepherd/.robot-envs/libero-pro/lib/python3.11/site-packages/libero/libero')
DEFAULT_CREDENTIAL=Path('/disk/shepherd/bridge_validated_code_20261020/configs/recovery_agent_deepseek.local.json')


def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p,default=None):
    try:return json.loads(Path(p).read_text())
    except FileNotFoundError:return default

def occupied(port):
    with socket.socket() as s:
        s.settimeout(.25);return s.connect_ex(('127.0.0.1',port))==0

def latest(path):
    result={}
    if path.exists():
        for line in path.read_text().splitlines():
            try:r=json.loads(line)
            except json.JSONDecodeError:continue
            result[(r['group'],r['id'])]=r
    return result

def violations(r,group):
    ep=Path(r['artifact_dir']);c=capabilities(group);errors=[]
    text='\n'.join(p.read_text(errors='replace') for p in ep.glob('program_ep*.log'))
    forbidden=[]
    if not c['l1']:forbidden += ['TRANSLATED_GRASP_REPLAY','PLACEMENT_TEMPLATE_REANCHORED','LOCKED_GRASP_TRANSLATED','PROGRAM_PLACEMENT_REANCHORED']
    if not c['l2']:forbidden += ['CURRENT_GEOMETRY_REGRASP','BOUNDED_MODEL_GRASP_BEGIN','L2_COLLISION_RETREAT_BEGIN']
    if not c['l3']:forbidden += ['L3_COLLISION_BEGIN','[ENCORE_AGENT] {"code": "START"']
    if group=='original':forbidden+=['"code": "RECOVERY_BEGIN"']
    for word in forbidden:
        if word in text:errors.append('forbidden action '+word)
    if not c['l3'] and (list(ep.glob('agent_round_*/request.json')) or list(ep.glob('collision/**/http_timing.json'))):errors.append('forbidden model request')
    if not failed(r):
        for name in ('board_summary.json','board_contacts.jsonl','collision/motor_trace.npz','collision/gmo_reconfirm.jsonl',f"gt/clock_ep{r['seed']}.json",f"video_ep{r['seed']}.json"):
            if not (ep/name).is_file():errors.append('missing '+name)
        cfg=read(ep/'collision/reconfirm_config.json',{})
        if cfg.get('mode')!=('v5' if c['v5'] else 'off'):errors.append('V5 mode mismatch')
        if not text.count('[diagnostic]'):errors.append('Guardian diagnosis missing')
        b=r.get('physical_budget',{})
        if b.get('native_horizon')!=c['native_horizon'] or b.get('total_horizon')!=2000 or b.get('physical_steps',2001)>2000:errors.append('budget mismatch')
        t=r.get('pilot_telemetry',{})
        if t.get('task_elapsed_s') is None or t.get('task_physical_steps') is None or t.get('missing_events'):errors.append('task timing incomplete')
    return errors

def infrastructure(r,log):
    if not failed(r):return None
    if r.get('returncode') in (-9,-11,-15,137,139):return 'worker process crashed'
    text=' '.join(str(r.get(k) or '') for k in ('error','infra_error','program_error'))
    if log.exists():text+=' '+log.read_text(errors='replace')[-16000:]
    for word in ('out of memory','egl_bad_alloc','framebuffer is not complete','cannot allocate memory',
                 'pthread_create','coordinator timeout','connection refused','timed out','resource temporarily unavailable'):
        if word in text.lower():return word
    return None


class Study:
    def __init__(self,out):
        self.out=Path(out);self.cfg=read(self.out/'RUN.json');self.code=self.out/'code'
        self.results=latest(self.out/'ATTEMPTS.jsonl');self.pilot=latest(self.out/'PILOT_ATTEMPTS.jsonl')
        self.workers=self.cfg['workers'];self.process=None;self.services=[];self.stop=False;self.phase='STARTING'
        self.env=None

    def status(self,state):
        valid=[r for r in self.results.values() if not failed(r) and not r.get('capability_violations')]
        d=dict(state=state,phase=self.phase,scheduled=self.cfg['scheduled'],completed=len(self.results),valid=len(valid),
            successes=sum(bool(r.get('benchmark_success')) for r in valid),errors=len(self.results)-len(valid),
            pilot_completed=len(self.pilot),workers=self.workers,updated_at=datetime.now(timezone.utc).isoformat(),
            supervisor_pid=os.getpid(),runner_pid=self.process.pid if self.process and self.process.poll() is None else None,groups={})
        lines=['# V5 插板消融实时进度','',f"状态 {state}；阶段 {self.phase}；完成 {d['completed']}/{d['scheduled']}，有效 {len(valid)}，错误 {d['errors']}。",f"预检 {len(self.pilot)}/{len(self.cfg['groups'])*3}；并发上限 {self.workers}；物理 GPU {self.cfg['gpu']}。",'',
            '| 组别 | 完成 | 有效 | 成功 | 已完成有效 SR | 插板 | 接触 |','|---|---:|---:|---:|---:|---:|---:|']
        for g in self.cfg['groups']:
            allrows=[r for r in self.results.values() if r['group']==g];rs=[r for r in valid if r['group']==g]
            n=len(rs);s=sum(bool(r.get('benchmark_success')) for r in rs)
            d['groups'][g]=dict(completed=len(allrows),valid=n,successes=s)
            lines.append(f"| {g} | {len(allrows)} | {n} | {s} | {s/n:.2%} | {sum(r.get('board_insert',{}).get('inserted',False) for r in rs)} | {sum(r.get('board_insert',{}).get('contact_seen',False) for r in rs)} |" if n else f'| {g} | {len(allrows)} | 0 | 0 | — | 0 | 0 |')
        lines+=['','六组均启用 Guardian/GMO；Original、L1-only 的碰撞报警只诊断，不中断运动。',
            '未插入和无接触保留在最终分母；预检单独报告。正式完成后自动生成碰撞插板_V5消融报告.md。']
        write(self.out/'STATUS.json',d);tmp=self.out/'STATUS.md.tmp';tmp.write_text('\n'.join(lines)+'\n');tmp.replace(self.out/'STATUS.md')
        return d

    def verify_source(self):
        for rel,sha in self.cfg['source_hashes'].items():
            if digest(self.code/rel)!=sha:raise RuntimeError('source snapshot drift: '+rel)
        if digest(self.out/'manifest.json')!=self.cfg['manifest_sha256']:raise RuntimeError('manifest drift')
        if digest(self.code/'ablation/board_protocol.py')!=self.cfg['protocol_sha256']:raise RuntimeError('protocol drift')

    def environment(self):
        gpu=str(self.cfg['gpu']);data=Path(self.cfg['libero_data'])
        env={k:v for k,v in os.environ.items() if not k.startswith(('GD_','FAIR_','DIMURE_','OPENAI_','DEEPSEEK_','AGENT_','LLM_'))
             and k not in ('PYTHONPATH','GIT_DIR','GIT_WORK_TREE') and not k.upper().endswith(('_API_KEY','_SECRET','_PASSWORD','_ACCESS_TOKEN'))}
        env.update(DIMURE_ENCORE_ROOT=str(self.code/'dependencies/encore'),DIMURE_POSE_ROOT=str(self.code/'dependencies/pose'),
          DIMURE_LIBERO_SOURCE=str(self.code/'dependencies/libero_python'),DIMURE_LIBERO_ASSETS=str(data/'assets'),
          DIMURE_OUTPUT_ROOT=str(self.out/'jobs'),LIBERO_CONFIG_PATH=str(self.out/'libero_config'),
          DIMURE_GRASP_CALIBRATION=str(self.code/'dependencies/gvla/universal_camera_geometry_20261010.json'),
          DIMURE_SAM3_URL='http://127.0.0.1:'+str(self.cfg['sam3_port']),LLM_FINAL_PLANNER_MODEL='deepseek-flash',
          DIMURE_BOARD_LEAD_STEPS='60',DIMURE_PAPER_AUDIT='1',CUDA_VISIBLE_DEVICES=gpu,MUJOCO_EGL_DEVICE_ID=gpu,MUJOCO_GL='egl',
          OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1',PYTHONUNBUFFERED='1',
          VLA_STORAGE_PATH='/disk/shepherd/.models/graspvla-storage',SAM3_CHECKPOINT_PATH='/disk/shepherd/.models/sam3/sam3.pt',
          HF_HOME='/disk/shepherd/.models/hf',HF_HUB_CACHE='/disk/shepherd/.models/hf/hub',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
        credential=Path(self.cfg['credential_config']);cfg=read(credential);key=Path(cfg['api_key_file'])
        if not key.is_absolute():key=credential.parent/key
        env.update(OPENAI_BASE_URL=cfg['base_url'],OPENAI_API_KEY=key.read_text().strip())
        return env

    def start_services(self):
        gpu=str(self.cfg['gpu']);port=self.cfg['sam3_port']
        if occupied(port) or occupied(6666):raise RuntimeError('service port occupied; unrelated service left untouched')
        commands=[('sam3',['/disk/shepherd/.robot-envs/sam3-only/bin/python','-u',str(self.code/'dependencies/service_entrypoints/sam3_nohash_gpu1_server.py'),
                   '--host','127.0.0.1','--port',str(port),'--cuda-device',gpu]),
                  ('graspvla',[str(self.code/'run_official.sh'),'--graspvla','-u','-m','vla_network.scripts.serve','--port','6666','--batch-size','1',
                   '--path','/disk/shepherd/.models/graspvla/checkpoint/model.safetensors'])]
        self.phase='SERVICES';self.status('STARTING')
        for name,cmd in commands:
            with (self.out/'services'/f'{name}_{int(time.time())}.log').open('x') as log:
                p=subprocess.Popen(cmd,cwd=self.code,env=self.env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            self.services.append(p);write(self.out/'services'/f'{name}.json',dict(pid=p.pid,create_time=psutil.Process(p.pid).create_time(),command=cmd,gpu=int(gpu)))
        deadline=time.monotonic()+240
        while not (occupied(port) and occupied(6666)):
            if self.stop or any(p.poll() is not None for p in self.services):raise RuntimeError('service startup interrupted or failed')
            if time.monotonic()>deadline:raise TimeoutError('service startup timeout')
            self.status('STARTING');time.sleep(2)

    def run_cases(self,group,rows,phase):
        table=self.pilot if phase=='pilot' else self.results
        pending=[r for r in rows if (group,r['id']) not in table or failed(table[(group,r['id'])])]
        for attempt in range(1,4):
            if not pending:return
            existing=[table.get((group,r['id']),{}).get('attempt',0) for r in pending]
            if max(existing,default=0)>=3:raise RuntimeError('infrastructure retry limit exhausted')
            actual=max(existing,default=0)+1;tag=f'{phase}_{group}_a{actual:02d}'
            if (self.out/'jobs'/tag).exists():tag+='_'+str(int(time.time()))
            self.phase=tag
            manifest=self.out/'manifests'/f'{tag}.json';write(manifest,pending)
            cmd=[str(self.code/'run_official.sh'),'main/run_suite.py','--manifest',str(manifest),'--tag',tag,
                 '--concurrency',str(min(self.workers,len(pending))),'--gpu',str(self.cfg['gpu']),*group_flags(group)]
            write(self.out/'commands'/f'{tag}.json',cmd);seen=set();folder=self.out/'jobs'/tag
            def collect():
                for cid,row in read_progress(folder/'progress.jsonl').items():
                    if cid in seen:continue
                    seen.add(cid);r=dict(row,group=group,artifact_dir=str(folder/cid),attempt=actual,batch=phase)
                    r['capability_violations']=violations(r,group);r['resource_error']=infrastructure(r,folder/(cid+'.runner.log'))
                    table[(group,cid)]=r
                    with (self.out/('PILOT_ATTEMPTS.jsonl' if phase=='pilot' else 'ATTEMPTS.jsonl')).open('a') as f:f.write(json.dumps(r)+'\n')
                    if r['capability_violations']:raise RuntimeError('capability or required metric violation: '+cid+' '+str(r['capability_violations']))
                    if failed(r) and not r['resource_error']:raise RuntimeError('non-retryable runtime error: '+cid+' '+str(r.get('error') or r.get('program_error')))
            with (self.out/f'{tag}.log').open('x') as log:
                self.process=subprocess.Popen(cmd,cwd=self.code,env=self.env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            write(self.out/'ACTIVE_RUN.json',dict(pid=self.process.pid,create_time=psutil.Process(self.process.pid).create_time(),command=cmd))
            while self.process.poll() is None:
                collect();self.status('RUNNING')
                if self.stop:raise InterruptedError('stop requested')
                if any(p.poll() is not None for p in self.services):raise RuntimeError('owned service exited')
                if psutil.disk_usage(self.out).free<12*1024**3:raise RuntimeError('less than 12 GiB free disk')
                time.sleep(3)
            collect()
            if self.process.returncode:raise RuntimeError('runner exited '+str(self.process.returncode))
            if len(seen)!=len(pending):raise RuntimeError('missing episode output')
            pending=[r for r in pending if failed(table[(group,r['id'])])]
            if pending:
                reasons=' '.join(table[(group,r['id'])].get('resource_error') or '' for r in pending)
                if any(x in reasons for x in ('memory','egl','framebuffer','crashed','pthread','resource')):
                    self.workers=next((n for n in (20,16,12,8) if n<self.workers),8)
        if pending:raise RuntimeError('unresolved infrastructure errors')

    def run(self):
        for sig in (signal.SIGTERM,signal.SIGINT):signal.signal(sig,lambda n,f:setattr(self,'stop',True))
        try:
            self.verify_source()
            actual=subprocess.check_output(['nvidia-smi','--id='+str(self.cfg['gpu']),'--query-gpu=index,uuid','--format=csv,noheader'],text=True).strip()
            if actual!=self.cfg['physical_gpu']:raise RuntimeError('physical GPU mapping drift')
            self.env=self.environment()
            self.phase='CPU_CHECKS';self.status('CHECKING')
            with (self.out/'validation/pytest.log').open('w') as log:
                result=subprocess.run([str(self.code/'run_official.sh'),'-m','pytest','-q','tests'],cwd=self.code,env=self.env,stdout=log,stderr=subprocess.STDOUT)
            if result.returncode:raise RuntimeError('CPU/interface validation failed; see validation/pytest.log')
            self.start_services()
            rows=read(self.out/'manifest.json')
            pilot=[r for r in rows if r['cell'] in PILOT_CELLS and r['seed']==52]
            if len(pilot)!=3:raise RuntimeError('three fixed suite pilots required; formal study includes seed52 and fixed tasks')
            with tempfile.TemporaryDirectory(prefix='dimure-board-paper-',dir='/tmp') as rpc:
                self.env['DIMURE_RPC_TMP']=rpc
                for group in self.cfg['groups']:self.run_cases(group,pilot,'pilot')
                self.phase='PILOT_REPORT';self.status('CHECKING')
                audit=report(self.out/'pilot_report',list(self.pilot.values()),3)
                if not audit['passed']:raise RuntimeError('pilot report completeness failed')
                write(self.out/'LAUNCH_ACCEPTANCE.json',dict(passed=True,cases=len(self.pilot),report='pilot_report/碰撞插板_V5消融报告.md'))
                self.verify_source()
                for group in self.cfg['groups']:self.run_cases(group,rows,'formal')
            self.phase='REPORT';self.status('REPORTING')
            result=report(self.out,list(self.results.values()),self.cfg['per_group'])
            all_attempts=[]
            for filename in ('ATTEMPTS.jsonl','PILOT_ATTEMPTS.jsonl'):
                for line in (self.out/filename).read_text().splitlines():
                    r=json.loads(line);all_attempts.append(dict(scope=filename,group=r['group'],id=r['id'],attempt=r['attempt'],requests=__import__('paper_metrics').model_requests(r['artifact_dir'])))
            write(self.out/'analysis/all_attempt_usage.json',all_attempts)
            if len(self.results)!=self.cfg['scheduled'] or not result['passed']:raise RuntimeError('final acceptance failed')
            if any(failed(r) or r.get('capability_violations') for r in self.results.values()):raise RuntimeError('invalid formal episodes')
            self.verify_source();d=self.status('COMPLETE')
            write(self.out/'SUMMARY.json',dict(d,results=list(self.results.values())))
            write(self.out/'COMPLETE.json',d)
            if (self.out/'FAILED.json').exists():(self.out/'FAILED.json').unlink()
        except BaseException as exc:
            if self.process and self.process.poll() is None:terminate_tree(self.process)
            write(self.out/'FAILED.json',dict(error=type(exc).__name__+': '+str(exc),phase=self.phase));self.status('FAILED');raise
        finally:
            for p in self.services:
                if p.poll() is None:terminate_tree(p)
            write(self.out/'SERVICES_STOPPED.json',dict(owned_pids=[p.pid for p in self.services],stopped=True))


def launch_supervisor(out):
    cfg=read(out/'RUN.json')
    active=read(out/'SUPERVISOR.json',{})
    try:
        p=psutil.Process(active['pid'])
        if p.create_time()==active['create_time'] and p.is_running() and p.status()!=psutil.STATUS_ZOMBIE:raise RuntimeError('study already running')
    except (psutil.NoSuchProcess,KeyError):pass
    cmd=[sys.executable,'-B',str(out/'code/ablation/board_study.py'),'--supervise','--out',str(out)]
    with (out/'supervisor.log').open('a') as log:
        p=subprocess.Popen(cmd,cwd=out/'code',stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    write(out/'SUPERVISOR.json',dict(pid=p.pid,create_time=psutil.Process(p.pid).create_time(),command=cmd))
    print(json.dumps(dict(pid=p.pid,scheduled=cfg['scheduled'],status=str(out/'STATUS.md'),out=str(out))))


def main():
    p=argparse.ArgumentParser(description='Official board ablation supervisor. Owns only its children and artifacts.')
    p.add_argument('--study',choices=['board_insert'],default='board_insert')
    action=p.add_mutually_exclusive_group(required=True)
    for name in ('check','dry-run','run','resume','report','supervise'):action.add_argument('--'+name,action='store_true')
    p.add_argument('--groups',nargs='+',choices=GROUPS,default=list(GROUPS));p.add_argument('--seeds',nargs='+',type=int,default=[51,52,53])
    p.add_argument('--cells',nargs='+');p.add_argument('--concurrency',type=int,default=20);p.add_argument('--gpu',type=int,default=1)
    p.add_argument('--tag',default='board_v5_paper');p.add_argument('--out',type=Path)
    p.add_argument('--libero-data',type=Path,default=DEFAULT_DATA);p.add_argument('--credential-config',type=Path,default=DEFAULT_CREDENTIAL)
    p.add_argument('--sam3-port',type=int,default=52545)
    args=p.parse_args()
    if args.gpu < 0:
        p.error('choose a nonnegative GPU index')
    if not 1<=args.concurrency<=20:p.error('total concurrency must be between 1 and 20')
    if len(args.groups)!=len(set(args.groups)):p.error('duplicate groups')
    if Path(args.tag).name!=args.tag or args.tag in ('.','..'):p.error('plain tag required')
    if args.supervise:
        Study(args.out).run();return 0
    if args.resume or args.report:
        if args.out is None:p.error('--out required')
        if args.resume:
            Study(args.out).verify_source();launch_supervisor(args.out)
        else:
            cfg=read(args.out/'RUN.json');report(args.out,list(latest(args.out/'ATTEMPTS.jsonl').values()),cfg['per_group'])
        return 0
    rows=select_cases(args.seeds,args.cells)
    cfg=dict(protocol=PROTOCOL_VERSION,groups=args.groups,seeds=args.seeds,per_group=len(rows),scheduled=len(rows)*len(args.groups),
             capabilities={g:capabilities(g) for g in args.groups},workers=args.concurrency,gpu=args.gpu,entry='ablation/run_suite.py --study board_insert')
    sys.path.insert(0,str(CODE/'main/runtime'))
    from vendor.reconfirm_v5_bound import ALLOWED, canonical_calibration_sha256, _v5_source_ok
    if not _v5_source_ok:raise RuntimeError('V5 frozen rule mismatch')
    for family in ('object','spatial_goal'):
        c=read(CODE/f'main/runtime/calibrations/{family}.json')
        if ALLOWED.get(canonical_calibration_sha256(c))!=c['nominal_sha256']:raise RuntimeError('V5 calibration mismatch')
    if args.check or args.dry_run:
        if args.dry_run:cfg['cases']=rows
        print(json.dumps(cfg,indent=2));return 0
    if 52 not in args.seeds or args.cells is not None and not set(PILOT_CELLS)<=set(args.cells):p.error('study run requires three fixed suite pilots at seed52')
    for name in ('assets','init_files'):
        if not (args.libero_data/name).is_dir():p.error('missing LIBERO data '+name)
    subprocess.run(['git','diff','--exit-code','HEAD','--quiet'],cwd=CODE,check=True)
    commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=CODE,text=True).strip()
    gpu=subprocess.check_output(['nvidia-smi','--id='+str(args.gpu),'--query-gpu=index,uuid','--format=csv,noheader'],text=True).strip()
    if int(gpu.split(',')[0])!=args.gpu:raise RuntimeError('physical GPU mapping mismatch')
    out=(args.out or Path('/disk/shepherd/experiments/DiMuRe_Encore_repo_with_collision')/args.tag).resolve();out.mkdir(parents=True,exist_ok=False)
    code=out/'code';code.mkdir()
    archive=subprocess.check_output(['git','archive',commit],cwd=CODE)
    with tarfile.open(fileobj=io.BytesIO(archive)) as bundle:bundle.extractall(code,filter='data')
    for name in ('.venv','.venv-graspvla'):(code/name).symlink_to(CODE/name,target_is_directory=True)
    for name in ('services','libero_config','manifests','commands','validation','jobs'):(out/name).mkdir()
    for r in rows:r['bddl']=str(code/'dependencies/bddl'/Path(*Path(r['bddl']).parts[-2:]))
    write(out/'manifest.json',rows)
    cfg.update(source_commit=commit,physical_gpu=gpu,libero_data=str(args.libero_data.resolve()),credential_config=str(args.credential_config.resolve()),
       sam3_port=args.sam3_port,model='deepseek-flash',source_hashes={str(f.relative_to(code)):digest(f) for f in code.rglob('*') if f.is_file()},
       manifest_sha256=digest(out/'manifest.json'),protocol_sha256=digest(code/'ablation/board_protocol.py'))
    write(out/'RUN.json',cfg);write(out/'METRIC_CONTRACT.json',METRICS)
    write(out/'libero_config/config.yaml',dict(benchmark_root=str(args.libero_data),assets=str(args.libero_data/'assets'),
          init_states=str(args.libero_data/'init_files'),bddl_files=str(code/'dependencies/bddl'),datasets=str(args.libero_data/'datasets')))
    launch_supervisor(out);return 0

if __name__=='__main__':raise SystemExit(main())
