from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
import argparse
import hashlib
import os
import json
import shutil
import signal
import subprocess
import sys
import time
from budget_config import budget_settings, full_budget_settings
from board_contract import validate_spec
from runtime.official_runtime import check_runtime

ROOT=Path(__file__).resolve().parent
ENCORE=Path(os.environ['DIMURE_ENCORE_ROOT'])
POSE=Path(os.environ['DIMURE_POSE_ROOT'])


def suite_budget(args):
    enabled=args.planner=='on' and args.arm=='bridge'
    if args.arm=='bridge':
        return full_budget_settings(args.native_horizon,args.llm_extra_steps,enabled=enabled)
    native=1000 if args.native_horizon is None else args.native_horizon
    return budget_settings(native,args.llm_extra_steps,enabled=enabled)


def pose_counts(results):
    rows=[r for r in results if r['kind']=='object_pose_change' and not r.get('clean')]
    valid=[r for r in rows if r.get('pose_change',{}).get('valid') is True]
    return dict(scheduled=len(rows),valid=len(valid),invalid=len(rows)-len(valid),
        applied=sum(bool(r['pose_change'].get('applied')) for r in valid),
        realized=sum(bool(r['pose_change'].get('realized')) for r in valid),
        not_applied=sum(not r['pose_change'].get('applied') for r in valid),
        realized_successes=sum(bool(r['pose_change'].get('realized') and r.get('benchmark_success')) for r in valid))


def collision_enabled(args):
    if args.collision=='on' and args.arm!='bridge':
        raise ValueError('collision requires the bridge Guardian')
    return args.arm=='bridge' and (args.collision=='on' or
                                  args.collision=='auto' and args.planner=='on')


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--arm',choices=['bridge','unified','legacy','bare'],default='bridge')
    ap.add_argument('--manifest',required=True);ap.add_argument('--tag',required=True)
    ap.add_argument('--concurrency',type=int,default=2)
    ap.add_argument('--passive',action='store_true');ap.add_argument('--clean',action='store_true')
    ap.add_argument('--planner',choices=['on','off'],default='on')
    ap.add_argument('--collision',choices=['auto','on','off'],default='auto')
    ap.add_argument('--gmo-reconfirm',choices=['off','v5'],default='v5')
    ap.add_argument('--collision-recovery',choices=['on','off'],default='on')
    ap.add_argument('--ablation-layer',choices=['l1','l2'],default=None)
    ap.add_argument('--ablation-group',choices=['original','l1','l2','local','full','full_v5_off'],default=None)
    ap.add_argument('--memory',choices=['on','off'],default='on',help='frozen prior-method retrieval; episode facts always retained')
    ap.add_argument('--gpu',default='1')
    ap.add_argument('--native-horizon',type=int,default=None,
                    help='native budget; Full defaults to 1600 with L3 or 2000 without L3')
    ap.add_argument('--llm-extra-steps',type=int,default=400,
                    help='additional physical-step allowance exposed after LLM handoff')
    args=ap.parse_args()
    if not args.gpu.isdecimal():
        ap.error('choose a nonnegative GPU index')
    check_runtime(ROOT.parent)
    if args.ablation_layer and (args.arm!='bridge' or args.planner!='off'):
        ap.error('single-layer ablation requires bridge and planner off')
    if args.ablation_layer=='l1':args.collision_recovery='off'
    if args.passive:args.collision_recovery='off'
    try:collision=collision_enabled(args)
    except ValueError as exc:ap.error(str(exc))
    try:physical_budget=suite_budget(args)
    except ValueError as exc:ap.error(str(exc))
    args.native_horizon=physical_budget['native_horizon']
    if Path(args.tag).name!=args.tag or args.tag in ('.','..'):ap.error('new plain output tag required')
    rows=json.loads(Path(args.manifest).read_text())
    if len({r['id'] for r in rows})!=len(rows):raise ValueError('duplicate case ID')
    for row in rows:
        if row['kind']=='board_insert':validate_spec(row['board'])
    runtime_pythonpath=os.pathsep.join((str(POSE),str(ENCORE),os.environ['DIMURE_LIBERO_SOURCE']))
    preflight=subprocess.run([sys.executable,str(ROOT/'runtime/coordinator_preflight.py')],
        env=dict(os.environ,PYTHONPATH=runtime_pythonpath),capture_output=True,text=True)
    if preflight.returncode:
        raise RuntimeError('coordinator dependency preflight failed: '+preflight.stderr[-2000:])
    out=Path(os.environ['DIMURE_OUTPUT_ROOT'])/args.tag;out.mkdir(parents=True,exist_ok=False)
    (out/'schedule.json').write_text(json.dumps(rows,indent=2))
    (out/'coordinator_preflight.json').write_text(preflight.stdout)
    (out/'runner_config.json').write_text(json.dumps(dict(vars(args),physical_budget=physical_budget),indent=2))
    src=out/'source';src.mkdir()
    source=ROOT/('system' if args.arm=='bridge' else 'reference/'+args.arm)
    if args.arm!='bare':
        for p in source.glob('*.py'):shutil.copy2(p,src/p.name)
        shutil.copy2(ROOT/'guardian_shim.py',src/'guardian_shim.py')
    runtime=out/'runtime';runtime.mkdir()
    for p in (ROOT/'runtime').glob('*.py'):shutil.copy2(p,runtime/p.name)
    for name in ('vendor','calibrations'):
        shutil.copytree(ROOT/'runtime'/name,runtime/name,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    for destination in (src,runtime):shutil.copy2(ROOT/'plan_contract.py',destination/'plan_contract.py')
    for destination in (src,runtime):shutil.copy2(ROOT/'agent_contract.py',destination/'agent_contract.py')
    for destination in (src,runtime):shutil.copy2(ROOT/'budget_config.py',destination/'budget_config.py')
    shutil.copy2(ROOT/'board_contract.py',runtime/'board_contract.py')
    if not args.clean:
        for row in rows:
            if row['kind']=='board_insert':
                folder=runtime/'board_specs';folder.mkdir(exist_ok=True)
                if Path(row['id']).name!=row['id']:raise ValueError('plain board case ID required')
                (folder/(row['id']+'.json')).write_text(json.dumps(row['board'],indent=2)+'\n')
    shutil.copy2(ROOT/'system/plan_state.py',runtime/'plan_state.py')
    shutil.copy2(ROOT/'run_recorded.py',out/'run_recorded.py')
    experience=ROOT/'experience/catalog.json'
    if experience.is_file():shutil.copy2(experience,out/'experience.json')
    (out/'source_inventory.json').write_text(json.dumps([dict(path=str(p.relative_to(out)),bytes=p.stat().st_size,
                  sha256=hashlib.sha256(p.read_bytes()).hexdigest())
                  for p in list(src.glob('*.py'))+[p for p in runtime.rglob('*') if p.is_file()]],indent=2))

    def episode(row):
        ep=out/row['id']
        llm_extra=physical_budget['llm_extra_steps']
        total_horizon=physical_budget['total_horizon']
        env={k:v for k,v in os.environ.items() if not k.startswith(('GD_','FAIR_'))}
        env.update(MUJOCO_GL='egl',MUJOCO_EGL_DEVICE_ID=args.gpu,CUDA_VISIBLE_DEVICES=args.gpu,
                   OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONUNBUFFERED='1',
                   PYTHONPATH=runtime_pythonpath,UNIFIED_RUNTIME_SOURCE=str(runtime),
                   FAIR_EXT_TARGET=row.get('target',''),FAIR_EXT_RECEPTACLE=row.get('receiver',''),
                   GD_GUARD_FROZEN=str(ROOT/'programs'/row['cell']/'program.py'),
                   GD_HORIZON=str(args.native_horizon),GD_NATIVE_HORIZON=str(args.native_horizon),
                   GD_LLM_EXTRA_STEPS=str(llm_extra),GD_TOTAL_HORIZON=str(total_horizon),
                   GD_GENERIC_ACTIONS='0' if args.passive else '1',GD_BOUNDED_VLA='1',
                   GD_LLM_FINAL_ENABLED='1' if physical_budget['llm_enabled'] else '0')
        if args.ablation_layer:env['GD_ABLATION_LAYER']=args.ablation_layer
        env.update(GD_COLLISION_RECOVERY='1' if args.collision_recovery=='on' else '0',
                   GD_GMO_RECONFIRM=args.gmo_reconfirm,
                   GD_BOUNDED_VLA='0' if args.passive or args.ablation_layer=='l1' else '1')
        calibration='object' if Path(row['bddl']).parent.name=='libero_object' else 'spatial_goal'
        env.update(GD_COLLISION='1' if collision else '0',GD_COLLISION_CALIBRATION=calibration)
        env.update(GD_AGENT_MEMORY='1' if args.memory=='on' else '0',
                   GD_AGENT_EXPERIENCE_PATH=str(out/'experience.json') if (out/'experience.json').is_file() else '')
        metadata=ROOT/('services/sam3_gpu%s_instance.json'%args.gpu)
        sam3_url=os.environ.get('DIMURE_SAM3_URL') or (json.loads(metadata.read_text())['url'] if metadata.is_file() else '')
        if sam3_url:
            env.update(AGENT_SAM3_URL=sam3_url,GD_AGENT_SAM3='1')
        if row['kind']=='object_pose_change':
            pose=row['pose']
            env.update(FAIR_POSE_LIBRARY=str(POSE/'results/pose_library_full_v4.jsonl'),
                       FAIR_POSE_PKG=str(POSE),FAIR_POSE_SUITE=pose['suite'],
                       FAIR_POSE_TASK_ID=str(pose['task_id']),FAIR_POSE_ASSET=pose['asset'],
                       FAIR_POSE_MODE=pose['mode'],FAIR_POSE_TARGET=pose['moved_token'])
        program=(ROOT/'programs'/row['cell']/'program.py' if args.arm=='bare' else src/'guardian_shim.py')
        cmd=[sys.executable,str(out/'run_recorded.py'),'program','--seed-episodes',
             '--bddl',row['bddl'],'--language',row['language'],'--program',str(program),
             '--split','debug','--episode-list',str(row['seed']),'--max-commands','600','--horizon',str(total_horizon),
             '--gt-dir',str(ep/'gt'),'--tmp-root',os.environ['DIMURE_RPC_TMP'],'--out',str(ep)]
        if not args.clean and row['kind']!='clean':cmd+=['--disturb',row['kind'],'--disturb-seed','700']
        if not args.clean and row['kind']=='board_insert':
            cmd+=['--board-spec',str(runtime/'board_specs'/(row['id']+'.json'))]
        start=time.time();infra=None
        with (out/(row['id']+'.runner.log')).open('x') as log:
            proc=subprocess.Popen(cmd,cwd=str(ENCORE),env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            try:code=proc.wait(timeout=600)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid,signal.SIGTERM);code=proc.wait(timeout=30);infra='coordinator timeout'
        result=dict(id=row['id'],cell=row['cell'],seed=row['seed'],kind=row['kind'],arm=args.arm,
                    ablation_group=args.ablation_group,ablation_layer=args.ablation_layer,
                    collision_enabled=collision,collision_recovery=args.collision_recovery,
                    gmo_reconfirm=args.gmo_reconfirm,
                    physical_budget_plan=physical_budget,
                    clean=args.clean or row['kind']=='clean',returncode=code,infra_error=infra,
                    wall_s=round(time.time()-start,2),command=cmd)
        f=ep/'results.jsonl'
        if f.is_file():
            records=[json.loads(l) for l in f.read_text().splitlines() if l.strip()]
            if len(records)==1:result.update(records[0])
        board_summary=ep/'board_summary.json'
        if row['kind']=='board_insert' and board_summary.is_file():
            result['board_insert']=json.loads(board_summary.read_text())
        pose_summary=ep/'pose_summary.json'
        if row['kind']=='object_pose_change' and pose_summary.is_file():
            result['pose_change']=json.loads(pose_summary.read_text())
            if not result['pose_change']['valid']:
                result['error']=result['pose_change']['error']
                result['benchmark_success']=False
        with (out/'progress.jsonl').open('a') as f:f.write(json.dumps(result)+'\n')
        print(json.dumps({k:v for k,v in result.items() if k!='command'}),flush=True);return result
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        results=[f.result() for f in as_completed([pool.submit(episode,row) for row in rows])]
    results.sort(key=lambda x:x['id'])
    summary=dict(scheduled=len(rows),completed=len(results),physical_budget_plan=physical_budget,
                 successes=sum(bool(x.get('benchmark_success')) for x in results),
                 errors=sum(x['returncode']!=0 or x['infra_error'] is not None or 'benchmark_success' not in x
                            or bool(x.get('error')) or bool(x.get('program_error')) for x in results),results=results)
    summary['pose_change']=pose_counts(results)
    (out/'SUMMARY.json').write_text(json.dumps(summary,indent=2))
    print('COMPLETE',args.tag,summary['successes'],'/',len(rows),'errors',summary['errors'])


if __name__=='__main__':main()
