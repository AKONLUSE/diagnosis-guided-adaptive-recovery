from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
import argparse
import os
import json
import shutil
import signal
import subprocess
import sys
import time

if __name__=='__main__' and any(a.split('=')[0]=='--study' for a in sys.argv[1:]):
    from board_study import main as board_study_main
    raise SystemExit(board_study_main())

from budget_config import budget_settings

ROOT=Path(__file__).resolve().parent
ENCORE=Path(os.environ['DIMURE_ENCORE_ROOT'])
POSE=Path(os.environ['DIMURE_POSE_ROOT'])


def suite_budget(args):
    return budget_settings(args.native_horizon,args.llm_extra_steps,
                           enabled=args.planner=='on' and args.arm=='bridge')


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--arm',choices=['bridge','unified','legacy','bare'],default='bridge')
    ap.add_argument('--manifest',required=True);ap.add_argument('--tag',required=True)
    ap.add_argument('--concurrency',type=int,default=2)
    ap.add_argument('--passive',action='store_true');ap.add_argument('--clean',action='store_true')
    ap.add_argument('--planner',choices=['on','off'],default='on')
    ap.add_argument('--ablation-layer',choices=['l1','l2'],default=None,
                    help='isolated recovery-layer ablation; unset preserves frozen method')
    ap.add_argument('--memory',choices=['on','off'],default='on',help='frozen prior-method retrieval; episode facts always retained')
    ap.add_argument('--gpu',default='1')
    ap.add_argument('--native-horizon',type=int,default=1000,
                    help='original native-control budget before online planning')
    ap.add_argument('--llm-extra-steps',type=int,default=400,
                    help='additional physical-step allowance exposed after LLM handoff')
    args=ap.parse_args()
    sys.path.insert(0,str(ROOT.parent/'main'))
    from runtime.official_runtime import check_runtime
    check_runtime(ROOT.parent)
    if not args.gpu.isdecimal():
        ap.error('choose a nonnegative GPU index')
    if args.ablation_layer and (args.arm!='bridge' or args.planner!='off'):
        ap.error('--ablation-layer requires --arm bridge --planner off')
    try:physical_budget=suite_budget(args)
    except ValueError as exc:ap.error(str(exc))
    if Path(args.tag).name!=args.tag or args.tag in ('.','..'):ap.error('new plain output tag required')
    rows=json.loads(Path(args.manifest).read_text())
    if len({r['id'] for r in rows})!=len(rows):raise ValueError('duplicate case ID')
    out=Path(os.environ['DIMURE_OUTPUT_ROOT'])/args.tag;out.mkdir(parents=True,exist_ok=False)
    (out/'schedule.json').write_text(json.dumps(rows,indent=2))
    (out/'runner_config.json').write_text(json.dumps(dict(vars(args),physical_budget=physical_budget),indent=2))
    src=out/'source';src.mkdir()
    source=ROOT/('system' if args.arm=='bridge' else 'reference/'+args.arm)
    if args.arm!='bare':
        for p in source.glob('*.py'):shutil.copy2(p,src/p.name)
        shutil.copy2(ROOT/'guardian_shim.py',src/'guardian_shim.py')
    runtime=out/'runtime';runtime.mkdir()
    for p in (ROOT/'runtime').glob('*.py'):shutil.copy2(p,runtime/p.name)
    for destination in (src,runtime):shutil.copy2(ROOT/'plan_contract.py',destination/'plan_contract.py')
    for destination in (src,runtime):shutil.copy2(ROOT/'agent_contract.py',destination/'agent_contract.py')
    for destination in (src,runtime):shutil.copy2(ROOT/'budget_config.py',destination/'budget_config.py')
    shutil.copy2(ROOT/'system/plan_state.py',runtime/'plan_state.py')
    shutil.copy2(ROOT/'run_recorded.py',out/'run_recorded.py')
    experience=ROOT/'experience/catalog.json'
    if experience.is_file():shutil.copy2(experience,out/'experience.json')
    (out/'source_inventory.json').write_text(json.dumps([dict(path=str(p.relative_to(out)),bytes=p.stat().st_size)
                  for p in list(src.glob('*.py'))+list(runtime.glob('*.py'))],indent=2))

    def episode(row):
        ep=out/row['id']
        llm_extra=physical_budget['llm_extra_steps']
        total_horizon=physical_budget['total_horizon']
        env={k:v for k,v in os.environ.items() if not k.startswith(('GD_','FAIR_'))}
        env.update(MUJOCO_GL='egl',MUJOCO_EGL_DEVICE_ID=args.gpu,CUDA_VISIBLE_DEVICES=args.gpu,
                   OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONUNBUFFERED='1',
                   PYTHONPATH=os.pathsep.join((str(POSE),str(ENCORE),os.environ['DIMURE_LIBERO_SOURCE'])),UNIFIED_RUNTIME_SOURCE=str(runtime),
                   FAIR_EXT_TARGET=row.get('target',''),FAIR_EXT_RECEPTACLE=row.get('receiver',''),
                   GD_GUARD_FROZEN=str(ROOT/'programs'/row['cell']/'program.py'),
                   GD_HORIZON=str(args.native_horizon),GD_NATIVE_HORIZON=str(args.native_horizon),
                   GD_LLM_EXTRA_STEPS=str(llm_extra),GD_TOTAL_HORIZON=str(total_horizon),
                   GD_GENERIC_ACTIONS='0' if args.passive else '1',GD_BOUNDED_VLA='1',
                   GD_LLM_FINAL_ENABLED='1' if physical_budget['llm_enabled'] else '0')
        if args.ablation_layer:
            env['GD_ABLATION_LAYER']=args.ablation_layer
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
        start=time.time();infra=None
        with (out/(row['id']+'.runner.log')).open('x') as log:
            proc=subprocess.Popen(cmd,cwd=str(ENCORE),env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            try:code=proc.wait(timeout=600)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid,signal.SIGTERM);code=proc.wait(timeout=30);infra='coordinator timeout'
        result=dict(id=row['id'],cell=row['cell'],seed=row['seed'],kind=row['kind'],arm=args.arm,
                    physical_budget_plan=physical_budget,
                    clean=args.clean or row['kind']=='clean',returncode=code,infra_error=infra,
                    wall_s=round(time.time()-start,2),command=cmd)
        f=ep/'results.jsonl'
        if f.is_file():
            records=[json.loads(l) for l in f.read_text().splitlines() if l.strip()]
            if len(records)==1:result.update(records[0])
        with (out/'progress.jsonl').open('a') as f:f.write(json.dumps(result)+'\n')
        print(json.dumps({k:v for k,v in result.items() if k!='command'}),flush=True);return result
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        results=[f.result() for f in as_completed([pool.submit(episode,row) for row in rows])]
    results.sort(key=lambda x:x['id'])
    summary=dict(scheduled=len(rows),completed=len(results),physical_budget_plan=physical_budget,
                 successes=sum(bool(x.get('benchmark_success')) for x in results),
                 errors=sum(x['returncode']!=0 or x['infra_error'] is not None or 'benchmark_success' not in x
                            or bool(x.get('error')) or bool(x.get('program_error')) for x in results),results=results)
    (out/'SUMMARY.json').write_text(json.dumps(summary,indent=2))
    print('COMPLETE',args.tag,summary['successes'],'/',len(rows),'errors',summary['errors'])


if __name__=='__main__':main()
