
from pathlib import Path
import argparse,os,sys,json,hashlib,subprocess
from catalog_plan import ROOT,CODE,pinned,SUITES
from collision_guardian.common import write_json
from collision_guardian.jobs import append_jsonl,process_identity
import run_paired as bridge

def calibration_for(suite):
    profile=bridge.CALIBRATION
    if suite=='libero_object':profile=profile.parent/'aee92ad5eaa0d1587267504d9f24e61d1ef7c259ebea4e3fa0de90e33fe52c61.json'
    data=json.loads(profile.read_text())
    if data.get('backend')!='pyrua-rpent' or hashlib.sha256(data['nominal_xml'].encode()).hexdigest()!=data['nominal_sha256']:
        raise ValueError('NATIVE_PROFILE_INTEGRITY_FAILED')
    return profile

def main():
    p=argparse.ArgumentParser(description='One case through the pinned project launcher, sharing matrix services.')
    p.add_argument('--suite',choices=SUITES,required=True);p.add_argument('--task',type=int,required=True)
    p.add_argument('--arm',choices=('guardian','control'),required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--vla-endpoint',required=True);p.add_argument('--sam3-endpoint',required=True)
    args=p.parse_args();args.out=args.out.resolve()
    calibration=calibration_for(args.suite)
    plan=bridge.read_json(ROOT/'task_manifest.json')
    if not any(r['selected'] and (r['suite'],r['task'])==(args.suite,args.task) for r in plan['tasks']):raise ValueError('TASK_NOT_SELECTED')
    launcher=pinned.load_launcher()
    from board_policy import install_launcher,GEOMETRY_POLICY
    install_launcher(launcher,CODE)
    original_spawn=launcher.Services.spawn
    def spawn(services,name,command,**kwargs):
        command=list(command);env=dict(kwargs.get('env') or services.env)
        services.env['COLLISION_GPU_OWNER_DIR']=str(ROOT/'gpu_owners')
        env['COLLISION_GPU_OWNER_DIR']=str(ROOT/'gpu_owners')
        if '-m' in command and command[command.index('-m')+1]=='collision_guardian.env_server':
            command[command.index('-m')+1]='baseline_env'
            env['PYTHONPATH']=os.pathsep.join([str(ROOT),str(CODE),env['PYTHONPATH']])
        kwargs['env']=env
        process=original_spawn(services,name,command,**kwargs)
        append_jsonl(args.out/'env_jobs.jsonl',process_identity(process.pid))
        return process
    launcher.Services.spawn=spawn
    original_run=launcher.run_process
    def run_agent(command,**kwargs):
        from tool_serialization import agent_command
        command=agent_command(command,args.arm)
        if '-m' in command and command[command.index('-m')+1] in ('bridge_agent','control_agent'):
            kwargs['env']=dict(kwargs['env'],PYTHONPATH=str(CODE)+os.pathsep+kwargs['env']['PYTHONPATH'])
        return original_run(command,**kwargs)
    launcher.run_process=run_agent
    original_analyze=launcher.analyze
    def analyze(case):
        result=original_analyze(case);result['bridge']=pinned.analyze_handoff(case);return result
    launcher.analyze=analyze
    original_write=launcher.write_json
    def write(path,value,**kwargs):
        if Path(path)==args.out/'MANIFEST.json':
            value=dict(value,matrix_root=str(ROOT),geometry_policy=GEOMETRY_POLICY,
                bridge_source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=CODE,text=True).strip(),phase_distance_tolerance_m=.03,
                top_above_tcp_m=.07,extra_top_above_tcp_m=0.,table_clearance_m=.01,
                bridge_goal_proximity_m=.05 if args.arm=='guardian' else None,
                bridge_closing_gripper_protected=args.arm=='guardian',vla_contact_goal_required=args.arm=='guardian',
                insertion_contract='transport-first; phase tolerance 3cm; fixed midpoint/normal; private GT stage; table+1cm to TCP+7cm; original no-penetration fitting',
                shared_inference_services=True)
            value.update(matrix_case_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=CODE,text=True).strip(),
                case_runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                calibration_nominal_sha256=json.loads(calibration.read_text())['nominal_sha256'])
        return original_write(path,value,**kwargs)
    launcher.write_json=write
    sys.argv=[str(pinned.WORK/'scripts/run_online_handoff.py'),'--out',str(args.out),'--suite',args.suite,
        '--tasks',str(args.task),'--seed','51','--arm',args.arm,'--workers','1','--gpu','1',
        '--planner-env',str(bridge.PLANNER_ENV),'--calibration',str(calibration),'--robosuite-root',pinned.ROBOSUITE,
        '--python',pinned.PYTHON,'--board-policy','ab-midpoint-v1','--vla-endpoint',args.vla_endpoint,
        '--sam3-endpoint',args.sam3_endpoint,'--vla-checkpoint',str(bridge.VLA_CHECKPOINT),
        '--sam3-checkpoint',str(bridge.SAM3_CHECKPOINT)]
    launcher.main()

if __name__=='__main__':main()
