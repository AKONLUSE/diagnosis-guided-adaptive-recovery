
from pathlib import Path
import argparse,asyncio,json,os,subprocess,sys,time
from types import SimpleNamespace as NS
sys.path.insert(0,str(Path(__file__).resolve().parent))
from full_matrix import CODE,MODEL,source_hashes,optional,case_run
import run as native
from run_spatial_subset import probe_model
from collision_guardian.common import write_json,timestamp
from collision_guardian.launcher import Services,runtime_environment
from collision_guardian.jobs import process_identity,identity_alive,terminate_identity


def main(args):
    root=args.out.resolve();root.mkdir(parents=True,exist_ok=False)
    if args.background:
        command=[native.PYTHON,'-B',str(Path(__file__).resolve()),'--out',str(root/'run'),
                 '--planner-env',str(args.planner_env),'--task',str(args.task)]
        with (root/'supervisor.log').open('x') as log:
            p=subprocess.Popen(command,cwd=CODE,env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1'),
                stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        write_json(root/'launch.json',process_identity(p.pid));print('PILOT_PID',p.pid);return
    write_json(root/'source_manifest.json',source_hashes())
    manifest=dict(status='PREFLIGHT',started_at=timestamp(),code=str(CODE),task=args.task,seed=51,
        suite='libero_spatial',arm='guardian',all_guardians=True,terminal_agent=True,gpu=1,model=MODEL)
    write_json(root/'MANIFEST.json',manifest)
    service_args=NS(gpu=1,planner_env=args.planner_env,robosuite_root=native.ROBOSUITE,python=native.PYTHON,
        vla_endpoint=None,sam3_endpoint=None,vla_checkpoint=Path('/disk/shepherd/.models/pi05-libero'),
        sam3_checkpoint=Path('/disk/shepherd/.models/sam3/sam3.pt'))
    process=None
    try:
        env=runtime_environment(service_args)
        env.update(COLLISION_GPU_OWNER_DIR=str(root/'gpu_owners'),COLLISION_OWNED_GPU_PIDS=str(os.getpid()),
            HF_HUB_OFFLINE='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',
            PYTHONPATH=os.pathsep.join([str(CODE),str(CODE/'runtime'),env['PYTHONPATH']]))
        for key in ('HTTP_PROXY','HTTPS_PROXY','NO_PROXY'):
            if key in env:os.environ[key]=env[key]
        asyncio.run(probe_model(env,root,MODEL))
        with Services(service_args,env,root/'services') as services:
            services.ensure();services.probe()
            terminal_env=dict(services.env,BRIDGE_AGENT_BASE_URL=env['OPENAI_BASE_URL'],BRIDGE_AGENT_API_KEY=env['OPENAI_API_KEY'],
                BRIDGE_AGENT_MODEL='deepseek-flash',AGENT_SAM3_URL=services.sam,
                BRIDGE_AGENT_THINKING_MODE='disabled',BRIDGE_AGENT_REASONING_EFFORT='none',BRIDGE_AGENT_MAX_TOKENS='16384',
                PYTHONPATH=env['PYTHONPATH'])
            subprocess.run([native.PYTHON,'-B',str(CODE/'benchmark/full_matrix.py'),'--probe-agent','--out',str(root)],
                env=terminal_env,cwd=CODE,check=True,timeout=180)
            command=[native.PYTHON,'-B',str(CODE/'benchmark/full_matrix.py'),'--case','--out',str(root/'episode'),
                '--planner-env',str(args.planner_env),'--suite','libero_spatial','--task',str(args.task),
                '--seed','51','--arm','guardian','--vla-endpoint',services.vla,'--sam3-endpoint',services.sam]
            (root/'episode').mkdir();manifest.update(status='RUNNING',services=dict(vla=services.vla,sam3=services.sam))
            with (root/'case.log').open('x') as log:
                process=subprocess.Popen(command,cwd=CODE,env=dict(services.env,PYTHONPATH=env['PYTHONPATH']),
                    stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                manifest['case_process']=process_identity(process.pid);write_json(root/'MANIFEST.json',manifest)
                while process.poll() is None:
                    case=root/'episode/cases'/f'task{args.task:02d}'
                    state=optional(root/'episode/state.json');agent=optional(case/'evidence/recovery_agent/agent_result.json')
                    (root/'PROGRESS.md').write_text(f'# 全Guardian＋末级Agent单例预检\n\n更新时间：{timestamp()}；任务Spatial {args.task} seed51；GPU1；状态：运行中。\n\n原入口执行，禁止强制前级失败。\n\n'+json.dumps(dict(active=state.get('active'),agent=agent),ensure_ascii=False,indent=2)+'\n')
                    time.sleep(10)
            manifest['returncode']=process.returncode
            case=root/'episode/cases'/f'task{args.task:02d}'
            row=optional(case/'result.json');agent=optional(case/'evidence/recovery_agent/agent_result.json')
            manifest.update(status='COMPLETE' if process.returncode==0 and row.get('status')=='COMPLETE' else 'ERROR',
                official_success=row.get('official_success'),physical_steps=row.get('sim_steps'),agent_result=agent)
    except BaseException as exc:
        manifest.update(status='ERROR',error_type=type(exc).__name__)
        raise
    finally:
        if process is not None and process.poll() is None:terminate_identity(process_identity(process.pid))
        manifest['finished_at']=timestamp();write_json(root/'MANIFEST.json',manifest)
        (root/'PROGRESS.md').write_text('# 全Guardian＋末级Agent单例预检\n\n'+json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
        print('PILOT_RESULT',json.dumps(manifest,ensure_ascii=False),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description='One natural native episode with all recovery layers before the full panel.');p.add_argument('--out',required=True,type=Path)
    p.add_argument('--planner-env',type=Path,default=CODE/'private/deepseek.env');p.add_argument('--task',type=int,default=7)
    p.add_argument('--background',action='store_true');main(p.parse_args())
