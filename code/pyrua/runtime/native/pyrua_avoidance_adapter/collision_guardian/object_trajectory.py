
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from .common import read_json, write_json, identity

SCHEMA = 'pyrua-object-trajectory-v1'
BOARD_SCHEMA = 'pyrua-object-trajectory-board-v1'
BOARD_SIZE = [0.20, 0.012, 0.16]


def pose_error(actual, expected):
    a, b = np.asarray(actual, float), np.asarray(expected, float)
    distance = float(np.linalg.norm(a[:3, 3]-b[:3, 3]))
    angle = float(np.arccos(np.clip((np.trace(a[:3, :3] @ b[:3, :3].T)-1)/2, -1, 1)))
    return distance, angle


def state_row(robot):
    from .gt_state import grasp_state
    from .vendor.encore.tools.floating_board_scenarios import bounds
    sim = robot.env.env.sim
    objects = {}
    for j in range(sim.model.njnt):
        if int(sim.model.jnt_type[j]) != 0:
            continue
        b = int(sim.model.jnt_bodyid[j]); name = sim.model.body(b).name
        p = np.eye(4); p[:3, :3] = np.asarray(sim.data.body_xmat[b]).reshape(3, 3)
        p[:3, 3] = sim.data.body_xpos[b]; objects[name] = p.tolist()
    
    inner = robot.env.env
    for entity in getattr(inner, 'fixtures_dict', {}):
        body_id = getattr(inner, 'obj_body_id', {}).get(entity)
        if body_id is None:
            continue
        body_id = int(body_id); name = sim.model.body(body_id).name
        if not name:
            continue
        pose = np.eye(4); pose[:3, :3] = np.asarray(sim.data.body_xmat[body_id]).reshape(3, 3)
        pose[:3, 3] = sim.data.body_xpos[body_id]; objects[name] = pose.tolist()
    tool = np.eye(4); tool[:3, :3] = robot.get_tool_rotation(); tool[:3, 3] = robot.get_cartesian()
    return dict(step=int(robot.sim_steps), time_s=float(sim.data.time),
                eef_pose=tool.tolist(), object_poses=objects, hold_gt=grasp_state(robot),
                table_z_m=float(robot.table_z), workspace=bounds(robot).tolist())


class ReferenceRecorder:
    
    def __init__(self, robot, session, out):
        self.robot = robot
        self.stream = (Path(out)/'object_steps.jsonl').open('x')
        self.last = None
        from .gt_state import goal_entities
        goal = (getattr(robot.env.env, 'parsed_problem', None) or {}).get('goal_state', [])
        write_json(Path(out)/'object_identity.json', dict(goal_state=goal), exclusive=True)
        self.capture()
        original = session.private.observe
        def observe(row):
            audit = original(row)
            self.capture()
            return audit
        session.private.observe = observe

    def capture(self):
        if self.last == self.robot.sim_steps:
            return
        row = state_row(self.robot)
        self.stream.write(json.dumps(row)+'\n'); self.stream.flush()
        self.last = self.robot.sim_steps

    def close(self):
        self.stream.close()


def extract_reference(rows, payload, receiver, *, official_success):
    if not official_success:
        raise ValueError('CLEAN_OFFICIAL_SUCCESS_REQUIRED')
    if len(rows) < 4 or any(b['step'] != a['step']+1 for a,b in zip(rows, rows[1:])):
        raise ValueError('INCOMPLETE_WORLD_TRAJECTORY')
    if payload not in rows[0]['object_poses'] or receiver not in rows[0]['object_poses']:
        raise ValueError('OBJECT_IDENTITY_UNAVAILABLE')
    initial = np.asarray(rows[0]['object_poses'][payload], float)
    
    
    spans = []; run_start = None
    for i in range(len(rows)+1):
        held = (i < len(rows) and rows[i]['hold_gt'].get('confirmed')
                and payload in rows[i]['hold_gt'].get('bodies', []))
        if held and run_start is None:
            run_start = i
        if not held and run_start is not None:
            end = i-1
            start = next((j for j in range(run_start+2, end+1)
                          if np.asarray(rows[j]['object_poses'][payload])[2, 3]-initial[2, 3] >= .03), None)
            if start is not None:
                spans.append(dict(start=start, end=end,
                    end_reason=('OFFICIAL_SUCCESS_WHILE_HELD' if end == len(rows)-1 else 'GT_HOLD_ENDED'),
                    continuous_gt_start=run_start))
            run_start = None
    if not spans:
        raise ValueError('NO_GT_VERIFIED_LIFTED_PAYLOAD')
    qualified = [span for span in spans if span['end']-span['start'] >= 4]
    if not qualified:
        raise ValueError('TRANSPORT_TOO_SHORT')
    
    
    final_xy = np.asarray(rows[-1]['object_poses'][payload], float)[:2, 3]
    axis = final_xy-initial[:2, 3]
    norm = float(np.linalg.norm(axis))
    axis = axis/norm if norm > 1e-8 else np.zeros(2)
    def progress(span):
        a = np.asarray(rows[span['start']]['object_poses'][payload])[:2, 3]
        b = np.asarray(rows[span['end']]['object_poses'][payload])[:2, 3]
        return float((b-a)@axis), span['end']
    selected = max(qualified, key=progress)
    start, end = selected['start'], selected['end']
    return dict(schema=SCHEMA, coordinate_frame='libero-world', length_unit='m',
                rotation='matrix-3x3-in-homogeneous-pose',
                A=dict(body=payload, pose=initial.tolist()),
                B=dict(body=receiver, initial_pose=rows[0]['object_poses'][receiver],
                       placement_pose=rows[-1]['object_poses'][payload]),
                W=rows, transport=selected, extraction_policy='dominant-continuous-gt-transport-v2',
                transport_attempts=spans, official_success=True)


def candidates(reference):
    
    rows = reference['W']; payload = reference['A']['body']
    start, end = (reference['transport'][k] for k in ('start','end'))
    points = np.asarray([np.asarray(r['object_poses'][payload])[:3,3] for r in rows])
    arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(points[start:end+1, :2],axis=0),axis=1))]
    if arc[-1] < .10:
        return [], [dict(reason='HORIZONTAL_TRANSPORT_TOO_SHORT')]
    result=[]; rejected=[]; seen=set()
    for fraction in (.50,.45,.55):
        i = start+int(np.argmin(np.abs(arc-fraction*arc[-1])))
        if i in seen:continue
        seen.add(i)
        
        
        local = i-start
        left = max(0, int(np.searchsorted(arc, arc[local]-.02, side='right'))-1)
        right = min(len(arc)-1, int(np.searchsorted(arc, arc[local]+.02)))
        delta = points[start+right]-points[start+left]
        distance = np.linalg.norm(delta[:2])
        if distance < .02 or abs(delta[2]) > distance:
            rejected.append(dict(index=i, reason='NO_STABLE_HORIZONTAL_TANGENT'));continue
        normal = np.r_[delta[:2]/distance,0.]
        tangent = np.array([normal[1],-normal[0],0.])
        rotation = np.column_stack((tangent,normal,[0.,0.,1.]))
        center=points[i].copy(); center[2]=max(center[2],rows[i]['table_z_m']+.005+BOARD_SIZE[2]/2)
        
        distances=(points[start:end+1]-center)@normal
        if not (np.any(distances[:i-start] < -.006) and np.any(distances[i-start+1:] > .006)):
            rejected.append(dict(index=i,reason='NO_PLANE_CROSSING'));continue
        from scipy.spatial.transform import Rotation
        q=Rotation.from_matrix(rotation).as_quat()
        activation=[start+j for j,s in enumerate(arc) if .20*arc[-1] <= s <= (fraction-.10)*arc[-1]]
        if not activation:
            rejected.append(dict(index=i,reason='NO_EARLY_ACTIVATION'));continue
        result.append(dict(candidate_index=len(result), fraction=fraction, intercept_index=i,
                           activation_indices=activation, center=center.tolist(),normal=normal.tolist(),
                           rotation=rotation.tolist(),quat_wxyz=[float(q[3]),*map(float,q[:3])],
                           board_size_m=list(BOARD_SIZE)))
    return result,rejected


def seal(scene):
    value=dict(scene);value.pop('sha256',None);return identity(value)


def build_candidates(reference_path, out):
    
    from .native import NativeConfig, NativeRobot
    from .vendor.encore.tools.collision_scenarios import restore_snapshot
    from .vendor.encore.tools.floating_board_scenarios import GeometryValidator, PARK
    from .vendor.encore.tools.task_preserving_injection import physical_model_signature
    reference_path, out=Path(reference_path),Path(out); ref=read_json(reference_path)
    meta=ref['source']; rows=ref['W']; payload=ref['A']['body']
    proposals,rejected=candidates(ref); accepted=[]
    cfg=NativeConfig.load(meta['config']); robot=NativeRobot(cfg)
    try:
        restore_snapshot(robot,meta['snapshot']); validator=GeometryValidator(robot)
        validator.resize(BOARD_SIZE); signature=physical_model_signature(robot.env.env.sim.model)
        with np.load(Path(meta['reference'])/'private_reference_states.npz',allow_pickle=False) as arrays:
            for proposal in proposals:
                i=proposal['intercept_index']; validator.restore_step(arrays,i)
                validator.pin(proposal['center'],proposal['quat_wxyz'])
                
                hits=validator.overlaps(clearance=0.)
                if not any(h['body'].startswith('gripper0') or h['body']==payload for h in hits):
                    rejected.append(dict(index=i,reason='FINITE_BOARD_MISSES_PAYLOAD_AND_TOOL'));continue
                found=None
                for a in proposal['activation_indices']:
                    validator.pin(PARK,[1.,0.,0.,0.]);validator.restore_step(arrays,a)
                    validator.pin(proposal['center'],proposal['quat_wxyz'])
                    if validator.overlaps(clearance=.01):continue
                    
                    target=np.asarray(ref['B']['placement_pose'])[:3,3]
                    relative=np.asarray(rows[a]['eef_pose'])[:3,3]-np.asarray(rows[a]['object_poses'][payload])[:3,3]
                    if validator.goal_overlaps(target+relative,np.asarray(rows[a]['eef_pose'])[:3,3], [payload]):continue
                    corners=np.array([[x,y,z] for x in (-.1,.1) for y in (-.006,.006) for z in (-.08,.08)])
                    corners=corners@np.asarray(proposal['rotation']).T+proposal['center']
                    bounds=np.asarray(rows[a]['workspace'])
                    if np.any(corners<bounds[0]) or np.any(corners>bounds[1]):continue
                    found=a;break
                if found is None:
                    rejected.append(dict(index=i,reason='NO_SAFE_ACTIVATION_OR_GOAL_CLEARANCE'));continue
                scene=dict(schema=BOARD_SCHEMA,status='EXPLORATORY_READY',profile_status='UNCERTIFIED',
                           **proposal, activation_index=found, activation_step=rows[found]['step'],
                           activation_state=rows[found],payload=payload,receiver=ref['B']['body'],
                           physical_model_sha256=signature,source=meta,
                           rejoin_index=ref['transport']['end'])
                scene.pop('activation_indices');scene['sha256']=seal(scene)
                path=out/f'candidate_{len(accepted):02d}.json';write_json(path,scene,exclusive=True)
                accepted.append(str(path.resolve()))
                validator.pin(PARK,[1.,0.,0.,0.])
    finally:robot.shutdown()
    write_json(out/'generation.json',dict(candidates=accepted,rejections=rejected))
    return accepted
