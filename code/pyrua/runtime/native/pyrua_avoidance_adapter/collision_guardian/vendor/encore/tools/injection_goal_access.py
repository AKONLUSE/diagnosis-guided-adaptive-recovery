




from __future__ import annotations
from itertools import product
import numpy as np
from scipy.spatial import ConvexHull,QhullError

SCHEMA='encore-goal-access-columns-v1'
SCOPE='current-and-remaining-native-command-goals'


def convex_xy(points):
    points=np.asarray(points,float)
    if points.ndim!=2 or points.shape[1]!=2 or not len(points) or not np.isfinite(points).all():
        raise ValueError('INVALID_GOAL_FOOTPRINT')
    points=np.unique(points,axis=0)
    if len(points)<=2:return points
    try:return points[ConvexHull(points).vertices]
    except QhullError:
        axis=int(np.argmax(np.ptp(points,axis=0)));order=np.argsort(points[:,axis])
        return points[[order[0],order[-1]]]


def _edges(polygon):
    if len(polygon)==1:return polygon,polygon
    if len(polygon)==2:return polygon[:1],polygon[1:]
    return polygon,np.roll(polygon,-1,axis=0)


def _cross(a,b):return a[...,0]*b[...,1]-a[...,1]*b[...,0]


def _inside(point,polygon):
    if len(polygon)<3:return False
    a,b=_edges(polygon);turn=_cross(b-a,point-a)
    return bool(np.all(turn>=-1e-12) or np.all(turn<=1e-12))


def polygon_distance(a,b):
    a,b=convex_xy(a),convex_xy(b)
    if _inside(a[0],b) or _inside(b[0],a):return 0.
    a0,a1=_edges(a);b0,b1=_edges(b)
    da,db=a1-a0,b1-b0
    o1=_cross(da[:,None],b0[None]-a0[:,None]);o2=_cross(da[:,None],b1[None]-a0[:,None])
    o3=_cross(db[None],a0[:,None]-b0[None]);o4=_cross(db[None],a1[:,None]-b0[None])
    overlap=np.all(np.maximum(np.minimum(a0,a1)[:,None],np.minimum(b0,b1)[None])<=
        np.minimum(np.maximum(a0,a1)[:,None],np.maximum(b0,b1)[None])+1e-12,axis=2)
    if np.any((o1*o2<=1e-24)&(o3*o4<=1e-24)&overlap):return 0.
    def point_edges(points,first,last):
        edge=last-first;norm=np.square(edge).sum(axis=1)
        t=np.sum((points[:,None]-first[None])*edge[None],axis=2)/np.maximum(norm,1e-30)[None]
        closest=first[None]+np.clip(t,0.,1.)[...,None]*edge[None]
        return float(np.linalg.norm(points[:,None]-closest,axis=2).min())
    return min(point_edges(a,b0,b1),point_edges(b,a0,a1))


class GoalAccessConstraint:
    def __init__(self,goals,*,margin_m=.005):
        self.margin=float(margin_m)
        if not np.isfinite(self.margin) or self.margin<0:raise ValueError('INVALID_GOAL_MARGIN')
        self.goals=[];seen=set()
        for record in goals:
            cid=record['command_id'];goal=np.asarray(record['goal_xyz'],float)
            if not isinstance(cid,int) or cid in seen or goal.shape!=(3,) or not np.isfinite(goal).all():
                raise ValueError('INVALID_PROTECTED_GOAL')
            seen.add(cid)
            footprint=convex_xy(np.concatenate([np.asarray(record['footprint_xy'],float),goal[None,:2]]))
            self.goals.append(dict(record,goal_xyz=goal.tolist(),footprint_xy=footprint.tolist()))
        if not self.goals:raise ValueError('NO_PROTECTED_GOALS')
        self.polygons=[np.asarray(goal['footprint_xy']) for goal in self.goals]
        self.low=np.asarray([poly.min(axis=0) for poly in self.polygons]);self.high=np.asarray([poly.max(axis=0) for poly in self.polygons])

    def from_command(self,command_id):
        return GoalAccessConstraint([goal for goal in self.goals if goal['command_id']>=command_id],margin_m=self.margin)

    def record(self):
        return dict(schema=SCHEMA,scope=SCOPE,margin_m=self.margin,height_policy='unbounded-vertical-column',goals=self.goals)

    @classmethod
    def from_record(cls,record):
        if record.get('schema')!=SCHEMA or record.get('scope')!=SCOPE or record.get('height_policy')!='unbounded-vertical-column':
            raise ValueError('INVALID_GOAL_ACCESS_SCHEMA')
        return cls(record['goals'],margin_m=record['margin_m'])

    def violations(self,center,rotation,size):
        center,rotation,size=np.asarray(center,float),np.asarray(rotation,float),np.asarray(size,float)
        if (center.shape!=(3,) or rotation.shape!=(3,3) or size.shape!=(3,) or
            not all(np.isfinite(value).all() for value in (center,rotation,size)) or np.any(size<=0)):
            raise ValueError('INVALID_OBSTACLE_GEOMETRY')
        signs=np.asarray(list(product((-1.,1.),repeat=3)))
        projected=(center+(signs*size/2.)@rotation.T)[:,:2]
        low,high=projected.min(axis=0),projected.max(axis=0)
        broad=np.all(self.high+self.margin>=low,axis=1)&np.all(self.low-self.margin<=high,axis=1)
        if not broad.any():return []
        polygon=convex_xy(projected)
        return [self.goals[index]['command_id'] for index in np.flatnonzero(broad)
            if polygon_distance(polygon,self.polygons[index])<=self.margin+1e-12]

    def overlaps(self,center,rotation,size):return bool(self.violations(center,rotation,size))


def build_goal_access(verifier):
    
    from collision_guardian.vendor.encore.tools.private_sim_state import capture_integration_state,restore_integration_state
    from collision_guardian.vendor.encore.tools.floating_board_detours import geom_corners
    sim=verifier.geometry.sim;m=sim.model;before=capture_integration_state(sim)
    goals=[]
    try:
        model=verifier.robot.env.env.robots[0].robot_model;names=model.eef_name
        native=next(iter(names.values())) if isinstance(names,dict) else names
        body=int(m.body_name2id(native))
        at_step={row['sim_steps']:row for row in verifier.trace}
        terminal=max(item['sim_steps'] for item in verifier.trace)
        for cid,command in verifier.commands.items():
            
            if command['step_start']>=terminal and command['step_end']<=command['step_start']:continue
            row=at_step.get(command['step_end'])
            if row is None:raise ValueError('GOAL_REFERENCE_STATE_UNAVAILABLE')
            verifier.geometry.restore_step(verifier.arrays,row['state_index'])
            initial=at_step.get(command['step_start'],row)
            carried=set(initial.get('carried_bodies',[]))
            ids=[g for g in verifier.geometry.physical if
                (m.body(int(m.geom_bodyid[g])).name or '').startswith('gripper0') or
                m.body(int(m.geom_bodyid[g])).name in carried]
            if not ids:raise ValueError('GOAL_TOOL_GEOMETRY_UNAVAILABLE')
            cloud=np.concatenate([geom_corners(sim,g) for g in ids])
            actual=np.asarray(row['eef']);goal=np.asarray(command['goal'],float)
            turn=np.eye(3)
            if command.get('rotation') is not None:
                native_turn=np.asarray(sim.data.body_xmat[body]).reshape(3,3)
                turn=np.asarray(command['rotation'],float)@native_turn.T
            cloud=(cloud-actual)@turn.T+goal
            goals.append(dict(command_id=cid,goal_xyz=goal.tolist(),
                footprint_xy=convex_xy(np.r_[cloud[:,:2],goal[None,:2]]).tolist(),
                carried_bodies=sorted(carried),reference_step=command['step_end']))
    finally:restore_integration_state(sim,before)
    return GoalAccessConstraint(goals,margin_m=verifier.config.get('goal_access_margin_m',.005))


def scene_goal_access_valid(scene,clean=None):
    
    import hashlib,json
    from pathlib import Path
    if not scene.get('sampling_policy',{}).get('goal_access_constraint_required'):return True
    try:
        constraint=scene['generation_constraint'];path=Path(constraint['goal_access_file'])
        if hashlib.sha256(path.read_bytes()).hexdigest()!=constraint['goal_access_file_sha256']:return False
        guard=GoalAccessConstraint.from_record(json.loads(path.read_text()))
        current=scene['reference']['command_id'];goals={goal['command_id']:goal for goal in guard.goals}
        if (guard.margin<.005 or current not in goals or any(cid<current for cid in goals) or
            not np.allclose(goals[current]['goal_xyz'],scene['reference']['goal'],atol=1e-9,rtol=0)):
            return False
        if clean is not None:
            clean=Path(clean)
            commands=[json.loads(line) for line in (clean/'commands.jsonl').read_text().splitlines() if line.strip()]
            rows=[json.loads(line) for line in (clean/'reference_steps.jsonl').read_text().splitlines() if line.strip()]
            terminal=max(row['sim_steps'] for row in rows)
            expected={command['command_id']:command for command in commands if command['command_id']>=current and
                (command['step_start']<terminal or command['step_end']>command['step_start'])}
            if set(expected)!=set(goals):return False
            if any(not np.allclose(goals[cid]['goal_xyz'],command['goal'],atol=1e-9,rtol=0)
                for cid,command in expected.items()):return False
        from scipy.spatial.transform import Rotation
        quat=scene['quat_wxyz'];rotation=Rotation.from_quat([*quat[1:],quat[0]]).as_matrix()
        return not guard.overlaps(scene['center'],rotation,scene['board_size_m'])
    except (OSError,ValueError,TypeError,KeyError):return False
