

from __future__ import annotations
import argparse, json, os, signal, subprocess, sys, threading, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

WORK=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(WORK))
from collision_guardian.common import Case, SEEDS, timestamp, write_json
from collision_guardian.jobs import identity_alive, process_identity

TASKS={'libero_spatial':(0,1,2,3,5,6,7,8,9),'libero_goal':(1,2,4,6,8,9)}

def main():
 p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--previous-run',type=Path,required=True)
 p.add_argument('--gpu',type=int,default=1);p.add_argument('--workers',type=int,default=4);p.add_argument('--planner-env',type=Path,required=True)
 p.add_argument('--robosuite-root',type=Path,required=True);p.add_argument('--python',default=sys.executable)
 p.add_argument('--model',default='openai-chat:glm-5.3-flash');p.add_argument('--vla-checkpoint',type=Path,required=True);p.add_argument('--sam3-checkpoint',type=Path,required=True)
 p.add_argument('--vla-endpoint');p.add_argument('--sam3-endpoint');p.add_argument('--background',action='store_true');a=p.parse_args()
 from collision_guardian.gpu import physical_index
 physical_index(a.gpu)
 if a.workers!=4:raise ValueError('FOUR_WORKERS_REQUIRED')
 if a.background:
  a.out.mkdir(parents=True,exist_ok=False)
  args=[x for x in sys.argv[1:] if x!='--background']
  with (a.out/'supervisor.log').open('x') as log:
   child=subprocess.Popen([a.python,'-B',str(Path(__file__).resolve()),*args],cwd=WORK,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
  write_json(a.out/'launch.json',dict(process=process_identity(child.pid),out=str(a.out.resolve()),created_at=timestamp()),exclusive=True)
  print('BACKGROUND_PID',child.pid,'OUT',a.out);return 0
 root=a.out;root.mkdir(parents=True,exist_ok=True)
 slots=[(suite,task,seed) for suite,tasks in TASKS.items() for task in tasks for seed in (51,52,53)]
 state=dict(schema='pyrua-spatial-goal-trajectory-collection-v1',status='WAITING_FOR_OBJECT',previous_run=str(a.previous_run.resolve()),workers=4,gpu=a.gpu,planned=len(slots),supervisor=process_identity(os.getpid()),source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=WORK,text=True).strip(),rows={},active={})
 lock=threading.RLock();stop=threading.Event()
 signal.signal(signal.SIGTERM,lambda *_:stop.set());signal.signal(signal.SIGINT,lambda *_:stop.set())
 def publish():
  with lock:state['heartbeat']=timestamp();write_json(root/'state.json',state)
 publish()
 prior=json.loads((a.previous_run/'object_manifest.json').read_text());ident=prior['supervisor']
 while identity_alive(ident):
  try:
   process_state=Path('/proc/%d/stat'%int(ident['pid'])).read_text().rsplit(')',1)[1].split()[0]
   if process_state in ('Z','X'):break
  except FileNotFoundError:break
  if stop.wait(10):state['status']='STOPPED';publish();return 2
  publish()
 if stop.is_set():state['status']='STOPPED';publish();return 2
 from collision_guardian.launcher import runtime_environment
 while True:
  try:env=runtime_environment(a,verify_gpu=True);break
  except RuntimeError as exc:
   if 'PHYSICAL_GPU_OCCUPIED' not in str(exc):raise
   state['status']='WAITING_FOR_GPU';publish()
   if stop.wait(10):state['status']='STOPPED';publish();return 2
 if os.environ.get('SPATIAL_GOAL_BOOTSTRAPPED')!='1':
  env['SPATIAL_GOAL_BOOTSTRAPPED']='1';env['SPATIAL_GOAL_PREVIOUS_DONE']='1'
  os.execve(a.python,[a.python,'-B',str(Path(__file__).resolve()),*[x for x in sys.argv[1:] if x!='--background']],env)
 os.environ.update(env);env.update(COLLISION_GPU_OWNER_DIR=str(root/'gpu_owners'))
 os.environ['COLLISION_GPU_OWNER_DIR']=env['COLLISION_GPU_OWNER_DIR']
 from collision_guardian.cli import catalog,preflight
 from collision_guardian.launcher import Services,record_clean
 from collision_guardian.object_workflow import publish_reference
 from collision_guardian.generation import implementation_binding,require_implementation
 a.suite=None;a.task=None;a.seeds=[51,52,53];a.disturbance_seeds=None;a.action='collect';a.encore_calibrations=None;a.calibration=None
 pin=implementation_binding()['implementation_sha256'];env['PYRUA_COLLISION_EXPECTED_IMPLEMENTATION']=pin;os.environ['PYRUA_COLLISION_EXPECTED_IMPLEMENTATION']=pin
 check=preflight(a,env,models=True);write_json(root/'preflight.json',check)
 if not check['ok']:state.update(status='PREFLIGHT_BLOCKED',reason=check['errors']);publish();return 2
 def worker(slot,services):
  suite,task,seed=slot;key=f'{suite}__t{task:02d}__s{seed}'
  with lock:state['active'][key]=dict(started_at=timestamp());publish()
  try:
   require_implementation(pin)
   case,cfg=catalog(Case(suite,task,seed,SEEDS[seed]));cfg['object_trajectory_reference']=True
   pointer=record_clean(case,cfg,root/'clean',services,max_retries=1)
   data=json.loads(pointer.read_text());status=data.get('status','CLEAN_INCOMPLETE')
   row=dict(status=status,pointer=str(pointer))
   if status=='CLEAN_SUCCEEDED':
    folder=root/'cases'/key;folder.mkdir(parents=True,exist_ok=True)
    try:
     publish_reference(pointer,folder/'reference.json');row.update(status='REFERENCE_READY',reference=str(folder/'reference.json'))
    except ValueError as exc:row.update(status='NO_GT_TRANSPORT',reason=str(exc))
   if status=='INFRA_ERROR':stop.set()
  except Exception as exc:
   row=dict(status='INFRA_ERROR',reason=type(exc).__name__+': '+str(exc)[:400]);stop.set()
  with lock:state['rows'][key]=row;state['active'].pop(key,None);publish()
  return row
 state['status']='STARTING_SERVICES';publish()
 try:
  with Services(a,env,root/'services') as services:
   services.ensure();state['status']='RUNNING';publish()
   with ThreadPoolExecutor(max_workers=4) as pool:
    pending={};iterator=iter(slots)
    def fill():
     while len(pending)<4 and not stop.is_set():
      try:slot=next(iterator)
      except StopIteration:break
      pending[pool.submit(worker,slot,services)]=slot
    fill()
    while pending:
     future=next(as_completed(pending));future.result();pending.pop(future);fill()
  state['status']='BLOCKED_INFRA_OR_STOPPED' if stop.is_set() else 'COMPLETE'
 except Exception as exc:state.update(status='INFRA_ERROR',reason=type(exc).__name__+': '+str(exc)[:400])
 state['finished_at']=timestamp();publish();return 0 if state['status']=='COMPLETE' else 2

if __name__=='__main__':raise SystemExit(main())
