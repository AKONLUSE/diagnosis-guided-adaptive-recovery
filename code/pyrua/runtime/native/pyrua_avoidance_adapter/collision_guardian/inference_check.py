
from pathlib import Path
from types import SimpleNamespace as NS
import json
import os
import sys
import time
from .common import write_json
from .launcher import Services,runtime_environment
from .evaluator import make_clients,EvidenceSession
from .native import NativeConfig,NativeRobot
from .runtime import PyruaDetour


def run(config,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    args=NS(gpu=1,python=sys.executable,planner_env=None,model=None,
        robosuite_root=Path('/disk/shepherd/experiments/pyrua_guardian_collision_port/runtime/robosuite141'),
        vla_endpoint=None,sam3_endpoint=None,
        vla_checkpoint=Path('/disk/shepherd/RPent/checkpoints/RLinf-Pi05-LIBERO-130-fullshot-SFT'),
        sam3_checkpoint=Path('/disk/shepherd/.models/sam3/sam3.pt'))
    env=runtime_environment(args)
    with Services(args,env,out/'services') as services:
        print('LOADING_PROJECT_MODEL_SERVICES',flush=True)
        services.ensure()
        os.environ.update(services.env)
        print('PROJECT_MODEL_SERVICES_READY',flush=True)
        robot=NativeRobot(NativeConfig.load(config))
        evidence=None
        try:
            model,sam=make_clients(services.vla,services.sam)
            robot.bind_primitives(model=model,sam3_client=sam)
            evidence=EvidenceSession(robot,out/'native')
            rec=PyruaDetour.__new__(PyruaDetour)
            rec.robot=robot;rec.owner=NS(monitor=NS(ceiling=10))
            def budget():
                if robot.sim_steps>=10:raise RuntimeError('FIXTURE_BUDGET_EXHAUSTED')
            def event(name,**fields):
                from .common import json_default
                with (out/'events.jsonl').open('a') as stream:
                    stream.write(json.dumps(dict(event=name,native_step=robot.sim_steps,
                        monotonic_s=time.monotonic(),**fields),default=json_default)+'\n')
            rec.budget=budget;rec.event=event
            result=rec.vla_takeover()
            print('BOUNDED_PI05_FINISHED',result,flush=True)
            from PIL import Image
            image=out/'current_rgb.png'
            Image.fromarray(robot.obs['agentview_image'][::-1]).save(image)
            segment=sam.segment(image,text_prompt='cabinet')
            checks=dict(real_pi05_executed=result['steps']==10 and robot.sim_steps==10,
                real_sam3_responded=isinstance(segment.found,bool))
            summary=dict(scope='actual local inference and 10 native actions; not naturally triggered recovery or full-task success',
                checks=checks,pi05=result,sam3=dict(found=segment.found,score=segment.score),
                official_task_success_claimed=False,status='PASS' if all(checks.values()) else 'FAIL')
            write_json(out/'INFERENCE_CHECK.json',summary)
            print(json.dumps(summary,indent=2),flush=True)
            return summary
        finally:
            if evidence is not None:evidence.finish()
            robot.shutdown()


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    args=p.parse_args();run(args.config,args.out)
