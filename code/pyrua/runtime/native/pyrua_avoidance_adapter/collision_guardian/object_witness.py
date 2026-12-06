
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
from .common import read_json,write_json
from .object_trajectory import build_candidates,state_row,pose_error


def witness(reference_path, scenario_path, direction, out):
    from .native import NativeConfig,NativeRobot
    from .evaluator import EvidenceSession
    from .vendor.encore.tools.collision_scenarios import restore_snapshot
    from .object_workflow import read_rows
    ref,scene=read_json(reference_path),read_json(scenario_path)
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    robot=NativeRobot(NativeConfig.load(ref['source']['config']))
    evidence=None; result=dict(verified=False,direction=direction,scenario_sha256=scene['sha256'],
                               task_certified=False,full_substep_audit=False)
    try:
        restore_snapshot(robot,ref['source']['snapshot']);robot.bind_primitives()
        evidence=EvidenceSession(robot,out,scenario=scene)
        raw=read_rows(Path(ref['source']['reference'])/'reference_steps.jsonl')
        for row in raw[1:scene['activation_step']+1]:
            if row.get('native_action') is None:raise ValueError('MISSING_RAW_ACTION')
            robot.step_raw(row['native_action'])
        injector=evidence.session.injector
        injector.before_action(np.zeros(7),{})
        if not injector.placed:raise ValueError('WITNESS_ACTIVATION_FAILED')
        current=state_row(robot);payload=scene['payload'];end=scene['rejoin_index']
        target=np.asarray(ref['W'][end]['eef_pose']);start=np.asarray(current['eef_pose'])
        from .gt_state import geometry_state
        geometry=geometry_state(robot)
        points=np.asarray(geometry['tool_points_world']+geometry.get('payload_points_world',[]),float)
        offset=np.zeros(3)
        if direction=='over':
            bottom=float(points[:,2].min()-start[2,3])
            offset[2]=max(0.,scene['center'][2]+.08+.03-bottom-start[2,3],
                          scene['center'][2]+.08+.03-bottom-target[2,3])
        else:
            tangent=np.asarray(scene['rotation'])[:,0]
            spread=float(np.max(np.abs((points-start[:3,3])@tangent)))
            offset=tangent*(.10+spread+.04)*(1 if direction=='left' else -1)
        route=[start[:3,3]+offset,target[:3,3]+offset,target[:3,3]]
        bounds=np.asarray(current['workspace'])
        if any(np.any(p<bounds[0]) or np.any(p>bounds[1]) for p in route):raise ValueError('WITNESS_ROUTE_OUTSIDE_WORKSPACE')
        for p in route:
            robot.move_pose('arm',p,target[:3,:3],seconds=4.)
            if robot.terminated:break
        actual=state_row(robot)
        if not robot.task_success:
            distance,angle=pose_error(actual['eef_pose'],target)
            if distance>.012 or angle>.05:raise ValueError('WITNESS_REJOIN_NOT_CONVERGED')
            if payload not in actual['hold_gt']['bodies']:raise ValueError('WITNESS_PAYLOAD_LOST')
            for row in raw[end+1:]:
                if robot.terminated:break
                if row.get('native_action') is None:raise ValueError('MISSING_SUFFIX_ACTION')
                robot.step_raw(row['native_action'])
        result['official_success']=bool(robot.env.check_success())
        result['route']=[p.tolist() for p in route]
    except Exception as exc:
        result['error']=type(exc).__name__+': '+str(exc)[:400]
    finally:
        if evidence is not None:
            try:
                result['diagnostic']=evidence.finish()
                contacts=read_rows(out/'private_contacts.jsonl')
                result['board_contact_steps']=sum(bool(r.get('moving_board_contacts')) for r in contacts)
                result['verified']=bool(result.get('official_success') and not result.get('error') and
                                        result['board_contact_steps']==0 and evidence.session.injector.placed)
            except Exception as exc:result['artifact_error']=str(exc)[:300]
        result['sim_steps']=int(robot.sim_steps)
        robot.shutdown();write_json(out/'witness.json',result)
    return result


def main():
    p=argparse.ArgumentParser(description='Private fixed-route feasibility check; never an online Guardian input.')
    p.add_argument('--build',action='store_true');p.add_argument('--v3',action='store_true');p.add_argument('--reference',type=Path,required=True)
    p.add_argument('--scenario',type=Path);p.add_argument('--direction',choices=['over','left','right','under'])
    p.add_argument('--out',type=Path,required=True);p.add_argument('--continuation',choices=['eef','payload','raw'],default='eef')
    p.add_argument('--rejoin-policy',choices=['early','late'],default='early')
    p.add_argument('--route-policy',choices=['compact','clearance'],default='compact');args=p.parse_args()
    if args.build:
        if args.v3:
            from .transport_board_v3 import build
            build(args.reference,args.out)
        else:build_candidates(args.reference,args.out)
        return 0
    if args.scenario is None or args.direction is None:p.error('witness requires scenario and direction')
    if read_json(args.scenario).get('schema')=='pyrua-transport-board-v3':
        from .transport_witness_v3 import witness as execute
        result=execute(args.reference,args.scenario,args.direction,args.out,continuation=args.continuation,
                       rejoin_policy=args.rejoin_policy,route_policy=args.route_policy)
    else:result=witness(args.reference,args.scenario,args.direction,args.out)
    return 0 if result['verified'] else 2


if __name__=='__main__':raise SystemExit(main())
