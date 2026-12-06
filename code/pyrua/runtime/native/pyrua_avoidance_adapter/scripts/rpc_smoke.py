
import argparse
import json
from pathlib import Path
import numpy as np


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--endpoint',required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--task',type=int,default=6)
    parser.add_argument('--seed',type=int,default=0)
    parser.add_argument('--detector',default='collect')
    parser.add_argument('--with-guardian',action='store_true')
    parser.add_argument('--alarm-fixture',action='store_true',help='synthetic sensor-pulse interface test, never a physical collision benchmark')
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    from rpent.utils.http_rpc import HttpRpcClient
    from rpent.utils.rpc import wait_for_ready
    from robots.libero.env_client import LiberoEnvClient
    from robots.libero.tools import LiberoPrimitives
    from avoidance.config import Config
    from guardian_avoidance_rpent import install,load_legacy
    client=HttpRpcClient(args.endpoint)
    wait_for_ready(client)
    env=LiberoEnvClient(client,expected_meta=dict(suite='libero_goal',task=args.task,seed=args.seed,max_episode_steps=10000),return_all_frames=True)
    prim=LiberoPrimitives(env,model=None,sam3_client=None)
    native_call=client.call
    if args.alarm_fixture:
        def fixture_call(method,*a,**kw):
            response=native_call(method,*a,**kw)
            if method=='env.avoidance_state':
                response=dict(response,detector='gmo-v2')
                if response['native_step']>=4:
                    response['alert']=dict(event_id=1,score=2.,threshold=1.,phase='open',internal_time_s=.20)
            return response
        client.call=fixture_call
    legacy=load_legacy() if args.with_guardian else None
    managers=install(primitive_class=LiberoPrimitives,legacy=legacy,
                    config=Config(detector='gmo-v2' if args.alarm_fixture else args.detector,
                                  passive=not args.alarm_fixture,out=args.out))
    prim.reset()
    prim.start_recording()
    initial=np.asarray(prim._last_obs_eef_pos,float).copy()
    if args.alarm_fixture:
        def fixture_factory(p,out):
            def answer(prompt):
                current=np.asarray(p._last_obs_eef_pos,float).copy();current[2]+=.12
                return dict(mode='over',frame='world',units='m',waypoints_world=[dict(id='W1',xyz=current.tolist())])
            from avoidance.planner import Planner
            return Planner(p,out,query=answer)
        managers[prim].planner_factory=fixture_factory
    before=client.call('env.avoidance_state')
    results=[]
    for delta in [[0,0,.06],[.04,0,.06],[0,0,.06],[0,0,0]]:
        results.append(prim.move_to((initial+delta).tolist(),max_steps=35,gripper=-1.))
    pre_capture=client.call('env.avoidance_state')
    captures=client.call('env.avoidance_capture',timeout_s=120)
    from avoidance.planner import Planner
    def fixture_query(prompt):
        request=json.loads(prompt.split('INPUT_JSON:\n',1)[1])
        current=np.asarray(prim._last_obs_eef_pos,float)
        current[2]+=.12
        return dict(mode='over',frame='world',units='m',waypoints_world=[dict(id='W1',xyz=current.tolist())])
    planner=Planner(prim,args.out/'scene_fixture',query=fixture_query)
    points=planner.propose('over',initial+np.asarray([.05,0,.05]),[],False)
    post_capture=client.call('env.avoidance_state')
    video=prim.stop_recording_and_save(str(args.out/'native_smoke.mp4'))
    for frame in captures['frames']:
        from PIL import Image
        Image.fromarray(frame['rgb']).save(args.out/(frame['camera']+'.png'))
    result=dict(status='PASS',kind='native-interface-smoke',physical_steps=post_capture['native_step']-before['native_step'],
        results=results,video=video,motor_status=post_capture['status'],motor_samples=post_capture['motor_samples'],
        packet=post_capture,capture_steps=post_capture['native_step']-pre_capture['native_step'],
        cameras=[f['camera'] for f in captures['frames']],table_z=captures['table_z'],
        task_success_claim=False,model_planner_called=False,proposal_fixture_points=[p.tolist() for p in points],
        synthetic_alarm_fixture=args.alarm_fixture,
        shared_diagnoser=(managers[prim].diagnoser is legacy.diagnoser) if legacy else None,
        detector=args.detector)
    if result['capture_steps']!=0 or (args.detector=='collect' and (result['motor_status']!='READY' or result['motor_samples']<100)):
        result['status']='FAIL'
    if args.alarm_fixture and not any(x.get('avoidance',{}).get('status')=='recovered' for x in results):
        result['status']='FAIL'
    (args.out/'SUMMARY.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))
    if result['status']!='PASS':
        raise SystemExit(1)


if __name__=='__main__':
    main()
