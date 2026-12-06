
from pathlib import Path
import json
import time
import numpy as np
from .common import read_json,write_json
from .native import NativeRobot,NativeConfig
from .evaluator import EvidenceSession
from .runtime import Runtime
from .vendor.bridge_collision import GMOv2Monitor


def run(reference_root,out):
    from .vendor.encore.tools.collision_scenarios import restore_snapshot
    root,out=Path(reference_root),Path(out)
    out.mkdir(parents=True,exist_ok=False)
    robot=NativeRobot(NativeConfig.load(root/'config.json'))
    runtime=evidence=None
    scope='real native control; synthetic alarm + fixed proposals; no model/task-success claim'
    try:
        restore_snapshot(robot,root/'private_initial_snapshot.json')
        prim=robot.bind_primitives()
        scenario=read_json(root/'generation/scenario.json')
        evidence=EvidenceSession(robot,out,scenario=scenario)
        class Pulse:
            def __init__(self,robot,*a,**k):
                self.robot=robot;self.fired=False
                self.alarm=type('Alarm',(),{'threshold':1.})()
            def pop(self):
                if not self.fired and self.robot.sim_steps>=12:
                    self.fired=True
                    return [dict(score=2.,phase='open',internal_time_s=float(self.robot.env.env.sim.data.time))]
                return []
            def close(self):return dict(detector='synthetic-pulse-fixture')
        class FixedWorker:
            def query(self,prompt,images,folder):
                folder=Path(folder);folder.mkdir(parents=True,exist_ok=False)
                
                
                response=dict(frame='world',units='m',waypoints_world=[
                    dict(id='W1',xyz=[-.22,-.0075,1.42]),dict(id='W2',xyz=[.003,-.0075,1.42])])
                write_json(folder/'response.json',response)
                return response
        profile=out/'fixture_profile.json'
        write_json(profile,dict(backend='pyrua-rpent',fixture_only=True))
        runtime=Runtime(robot,out/'collision',profile,worker=FixedWorker(),fixture=True,
            monitor_factory=lambda *a,**kw:GMOv2Monitor(*a,stream_factory=Pulse,**kw))
        command=read_json(root/'program.json')['commands'][0]
        try:
            with evidence.command(command['name'],command['kwargs']):
                result=prim.move_to(**command['kwargs'])
            results=dict(scope=scope,status='PASS' if result.get('avoidance',{}).get('status')=='recovered' else 'FAIL',
                result=result,native_steps=robot.sim_steps,official_task_success_claimed=False)
        except Exception as exc:
            results=dict(scope=scope,status='FAIL',error_type=type(exc).__name__,reason=str(exc))
        write_json(out/'CONTROL_CHECK.json',results)
        return results
    finally:
        if runtime is not None:runtime.close()
        if evidence is not None:evidence.finish()
        robot.shutdown()


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--reference-root',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    print(json.dumps(run(args.reference_root,args.out),indent=2))
