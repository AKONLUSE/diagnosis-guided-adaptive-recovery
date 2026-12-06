
from __future__ import annotations

import itertools
import json
import math
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import binary_closing, binary_dilation, label

from .collision_geometry import RouteRejected, check_bounds, project

MODES = ('over', 'left', 'right')
GRID = .01                 
DEPTH_MARGIN = .02
MOVE_TOL = .012
SURFACE_GAP = .03
REPAIR_XY = .03
REPAIR_TOTAL = .05


def world_waypoint_prompt(request):
    
    if request.get("schema") == "encore-world-waypoints-v3":
        from .collision_instance_planning import instance_waypoint_prompt
        return instance_waypoint_prompt(request)
    text = '''You are the waypoint-planning agent for a robot-arm detour.

Read INPUT_JSON and propose 1 or 2 ordered tool-center waypoints for
task.method. The controller will execute:
S -> W1 -> optional W2 -> G
S is state.current_position_xyz. G is task.destination_xyz.
Consecutive positions are connected by direct straight-line movements.

INPUT CONTRACT

All positions use the declared world frame and meters; +Z is up.
Positions refer to the gripper/tool center.

scene.obstacles contains conservative, table-supported, axis-aligned
bounding boxes estimated from calibrated dual-view RGB-D.
min_xyz and max_xyz are the minimum and maximum corners.
The boxes do not include the tool envelope or clearance margins.
Obstacle IDs are local to this request. Missing or occluded geometry
is unknown, not proven free.

hard_constraints are mandatory. planning_hints are suggestions.
Use the current state and scene for this proposal.

PLANNING RULES

C1. Preserve task.destination_xyz and follow the gripper and rotation
policies in hard_constraints. When holding an object, keep holding it.
When the gripper is empty, preserve its original state and the original
commanded orientation. Output positions only.

C2. Place every waypoint inside hard_constraints.workspace and at or
above hard_constraints.minimum_tool_center_z_m.
Choose X, Y and Z independently for every waypoint.
The recommended waypoint height is not a fixed plane.

C3. Account for the tool and held-object envelope along EVERY segment,
including S->W1 and the final waypoint->G.
Clear endpoints alone are insufficient. Do not connect clear points
with a straight segment that cuts through an obstacle.

C4. Use tool_envelope_m.xy_padding as the final horizontal clearance
distance from the tool center to each obstacle's XY rectangle.
It already includes the horizontal measurement and movement margins.
Do not add radius or these margins again.

For each position along a segment, clearance from an obstacle requires
at least one of:
- XY distance to its rectangle is >= xy_padding;
- tool-center Z is STRICTLY GREATER than that obstacle's value in
  clearance.above_obstacle_min_tool_z_m;
- tool-center Z is STRICTLY LESS than
  obstacle.min_xyz[2] - tool_envelope_m.up - clearance.depth_margin_m.

The precomputed above-obstacle value equals:
obstacle.max_xyz[2] + tool_envelope_m.down
+ clearance.depth_margin_m + clearance.movement_tolerance_m.
Do not add these terms again to the precomputed value.
Minimum waypoint height and workspace bounds still apply.

C5. Follow task.method:
- over: rise sufficiently near S before crossing above the obstacles,
  then approach G. Check obstacles near S as well as those ahead.
- left: establish sufficient leftward clearance before advancing,
  and pass the blocking obstacles on the left.
- right: establish sufficient rightward clearance before advancing,
  and pass the blocking obstacles on the right.

Left/right are relative to the current S-to-G direction. Use the
direction vectors in planning_hints. Small side shifts near S and G
alone do not establish a lateral detour.

C6. Before answering, self-check all proposed segments against all
current obstacle boxes using the envelope and clearance rules.
If a segment fails this check, revise the waypoints before answering.
scene.runtime_checks describes the program's actual verification.
Endpoint checking does not certify connecting segments or the whole arm.

FEEDBACK

Use feedback.failures only as recorded evidence.
An output-format failure does not establish a geometric failure.
Historical obstacle IDs belong to their previous requests; do not assume
they identify the current boxes with the same IDs.
Do not invent collision locations, measurements, or validation results.

OUTPUT CONTRACT

Return exactly one JSON object with:
- mode: exactly task.method.
- frame: "world".
- units: "m".
- waypoints_world: 1 or 2 objects, each containing id and xyz.

Use ordered IDs "W1", then "W2" if needed.
xyz must contain three finite JSON numbers in [x, y, z] order.
Do not include explanations, reasoning, code, additional fields,
pixel coordinates, relative displacements, rotation commands,
or a modified destination.

INPUT_JSON:
'''
    if not request.get('hard_constraints', {}).get('workspace_z_upper_enforced', True):
        text=text.replace(
            'C2. Place every waypoint inside hard_constraints.workspace and at or\n'
            'above hard_constraints.minimum_tool_center_z_m.\n',
            'C2. Keep waypoint X/Y inside hard_constraints.workspace and keep every\n'
            'waypoint above hard_constraints.minimum_tool_center_z_m. The configured\n'
            'workspace Z upper bound is advisory only.\n')
        text=text.replace('Minimum waypoint height and workspace bounds still apply.',
                          'Minimum waypoint height and X/Y workspace bounds still apply; the Z upper bound is advisory.')
    return text + json.dumps(request, ensure_ascii=False, separators=(',', ':'))


def envelope(signature):
    if 'envelope' in signature:
        shape={k:float(signature['envelope'][k]) for k in ('radius','xy_padding','down','up')}
        if not all(np.isfinite(v) and .005<=v<=.5 for v in shape.values()):
            raise RouteRejected('INVALID_TOOL_ENVELOPE')
        return shape
    foot, height = float(signature.get('foot', .07)), float(signature.get('h', .08))
    radius = max(.08, .5 * math.sqrt(2 * foot**2 + height**2) + .04)
    return dict(radius=radius, xy_padding=radius + DEPTH_MARGIN + MOVE_TOL,
                down=max(.10, height + .04), up=radius)


def self_uncertain(frame):
    mask = np.asarray(getattr(frame, 'robot_self_mask', np.zeros(frame.rgb.shape[:2], bool)))
    return binary_dilation(mask, iterations=2)


class PlanningScene:
    

    def __init__(self, frames, bounds, signature, start, goal, table_z=0., *,
                 enforce_workspace_z_upper_bound=True):
        self.frames, self.bounds = frames, tuple(np.asarray(x, float) for x in bounds)
        self.enforce_workspace_z_upper_bound=bool(enforce_workspace_z_upper_bound)
        self.holding=bool(signature.get('holding',True))
        self.start, self.goal = np.asarray(start, float), np.asarray(goal, float)
        self.table_z, self.shape = float(table_z), envelope(signature)
        xy = self.goal[:2] - self.start[:2]
        self.length = float(np.linalg.norm(xy))
        self.heading_policy='start_to_goal_xy' if self.length>=.03 else 'world_x_for_vertical_or_short_xy'
        self.forward = xy / self.length if self.length>=.03 else np.array([1.,0.])
        self.left = np.array([-self.forward[1], self.forward[0]])
        self.nx, self.ny = np.ceil((self.bounds[1][:2]-self.bounds[0][:2])/GRID).astype(int)
        self.nx, self.ny = int(self.nx), int(self.ny)
        self.cell_size = (self.bounds[1][:2]-self.bounds[0][:2])/np.array([self.nx,self.ny])
        clouds = []
        for frame in frames:
            depth = np.asarray(frame.depth)
            v, u = np.indices(depth.shape)
            valid = np.isfinite(depth) & (depth > .01) & ~self_uncertain(frame)
            valid[1::2] = False
            valid[:,1::2] = False
            pix = np.stack([u[valid],v[valid],np.ones(np.count_nonzero(valid))])
            local = (np.linalg.solve(frame.intrinsics,pix)*depth[valid]).T
            t = frame.t_base_cam
            world = local@t[:3,:3].T+t[:3,3]
            inside=((world[:,:2]>=self.bounds[0][:2]) & (world[:,:2]<=self.bounds[1][:2])).all(axis=1)
            inside &= world[:,2]>=self.bounds[0][2]
            if self.enforce_workspace_z_upper_bound:
                inside &= world[:,2]<=self.bounds[1][2]
            clouds.append(world[inside])
        self.cloud = np.concatenate(clouds)
        if len(self.cloud) < 30:
            raise RouteRejected('INSUFFICIENT_SCENE_DEPTH')
        height = np.full((self.ny,self.nx),-np.inf)
        x,y = self.cells(self.cloud[:,:2])
        np.maximum.at(height,(y,x),self.cloud[:,2])
        self.height = np.where(np.isfinite(height),height,np.nan)
        occupied = np.isfinite(self.height) & (self.height>self.table_z+.015)
        components, count = label(binary_closing(occupied,structure=np.ones((3,3))),structure=np.ones((3,3)))
        self.components = []
        for ident in range(1,count+1):
            yy,xx = np.where((components==ident) & occupied)
            if len(xx)<3:
                continue
            xy = self.grid_xy(xx,yy)
            lo = np.r_[xy.min(axis=0)-self.cell_size/2,self.table_z]
            hi = np.r_[xy.max(axis=0)+self.cell_size/2,np.nanmax(self.height[yy,xx])]
            along = (xy-self.start[:2])@self.forward
            lateral = (xy-self.start[:2])@self.left
            self.components.append(dict(id=f'O{len(self.components)+1}',minimum=lo.tolist(),
                maximum=hi.tolist(),height=float(hi[2]),front=float(along.min()),
                back=float(along.max()),left=float(lateral.max()),right=float(lateral.min())))
        extra = SURFACE_GAP+DEPTH_MARGIN+MOVE_TOL
        self.z_floor = self.table_z+self.shape['down']+extra
        self.z_carry = max(self.start[2],self.goal[2],self.z_floor)
        
        
        
        pad = self.shape['xy_padding']
        self.relevant = [c for c in self.components
            if c['back']>-pad and c['front']<self.length+pad
            and c['right']<pad and c['left']>-pad
            and c['height']>=self.z_carry-self.shape['down']-DEPTH_MARGIN-MOVE_TOL]
        self.obstacle_top = max((c['height'] for c in self.relevant),default=self.table_z)
        clearance = self.obstacle_top+self.shape['down']+DEPTH_MARGIN+MOVE_TOL
        self.z_over = math.ceil((max(self.z_carry,clearance)+1e-8)/.05)*.05

    def cells(self,xy):
        cells = np.floor((np.asarray(xy)-self.bounds[0][:2])/self.cell_size).astype(int)
        return np.clip(cells[:,0],0,self.nx-1),np.clip(cells[:,1],0,self.ny-1)

    def grid_xy(self,x,y):
        return self.bounds[0][:2]+(np.column_stack([x,y])+.5)*self.cell_size

    def mode_height(self,mode):
        if mode not in MODES:
            raise RouteRejected('INVALID_MODE')
        z = self.z_over if mode=='over' else self.z_carry
        if self.enforce_workspace_z_upper_bound and z>self.bounds[1][2]:
            raise RouteRejected('HEIGHT_OUTSIDE_WORKSPACE',z=z)
        return z

    def world_points(self,reply,mode):
        if not isinstance(reply,dict) or reply.get('mode')!=mode:
            raise RouteRejected('MODE_MISMATCH')
        if any(key in reply for key in ('waypoints_top','waypoints_agent','offsets')):
            raise RouteRejected('WORLD_COORDINATES_REQUIRED')
        if reply.get('frame')!='world':
            raise RouteRejected('COORDINATE_FRAME_MISMATCH')
        if reply.get('units')!='m':
            raise RouteRejected('COORDINATE_UNITS_MISMATCH')
        marked=reply.get('waypoints_world')
        if not isinstance(marked,list) or not 1<=len(marked)<=2:
            raise RouteRejected('INVALID_WAYPOINT_COUNT')
        result=[]
        for i,item in enumerate(marked,1):
            if not isinstance(item,dict) or item.get('id')!=f'W{i}':
                raise RouteRejected('WAYPOINT_ID_MISMATCH')
            xyz=item.get('xyz')
            if (not isinstance(xyz,list) or len(xyz)!=3 or
                any(isinstance(v,(bool,np.bool_)) or not isinstance(v,(int,float,np.integer,np.floating)) for v in xyz)):
                raise RouteRejected('INVALID_3D_POINT',id=f'W{i}')
            point=np.asarray(xyz,float)
            if not np.isfinite(point).all():
                raise RouteRejected('INVALID_3D_POINT',id=f'W{i}')
            result.append((item['id'],point))
        return result

    def point_check(self,point):
        p = np.asarray(point,float)
        if p.shape!=(3,) or not np.isfinite(p).all():
            raise RouteRejected('INVALID_3D_POINT')
        check_bounds(p,self.bounds,enforce_z_upper_bound=self.enforce_workspace_z_upper_bound)
        if p[2]<self.z_floor-1e-8:
            raise RouteRejected('FLOOR_CLEARANCE',point=p.tolist(),min_z=self.z_floor,
                                required_raise_m=float(self.z_floor-p[2]))
        shape = self.shape
        hits=[]; deficits=[]
        for item in self.components:
            lo,hi = np.asarray(item['minimum']),np.asarray(item['maximum'])
            horizontal = np.maximum(np.maximum(lo[:2]-p[:2],p[:2]-hi[:2]),0.)
            vertical = (p[2]-shape['down']-DEPTH_MARGIN-MOVE_TOL<=hi[2]
                        and p[2]+shape['up']+DEPTH_MARGIN>=lo[2])
            if vertical and np.linalg.norm(horizontal)<shape['xy_padding']:
                hits.append(item['id'])
                deficits.append(dict(obstacle=item['id'],
                    additional_xy_m=float(shape['xy_padding']-np.linalg.norm(horizontal)),
                    additional_up_m=float(max(0.,hi[2]+shape['down']+DEPTH_MARGIN+MOVE_TOL-p[2]))))
        if hits:
            raise RouteRejected('POINT_OBSERVED_COLLISION',point=p.tolist(),obstacles=hits,
                                clearance_deficits=deficits,min_tool_z=self.z_floor,proxy=shape)
        return dict(status='passed',point_visibility_check='NOT_PERFORMED',scope='3D endpoint proxy only')

    def repair_point(self,point):
        p=np.asarray(point,float)
        try:
            return p,self.point_check(p),dict(applied=False,displacement_m=0.)
        except RouteRejected as failure:
            cause=dict(reason=failure.reason,details=failure.details)
        offsets=[]
        for dx,dy,dz in itertools.product(range(-3,4),range(-3,4),range(6)):
            delta=np.array([dx,dy,dz],float)*.01
            if np.linalg.norm(delta[:2])<=REPAIR_XY+1e-9 and 0<np.linalg.norm(delta)<=REPAIR_TOTAL+1e-9:
                offsets.append(delta)
        offsets.sort(key=lambda d:(float(d@d),float(np.linalg.norm(d[:2])),float(d[2]),float(d[0]),float(d[1])))
        for delta in offsets:
            try:
                q=p+delta; check=self.point_check(q)
                return q,check,dict(applied=True,original_point=p.tolist(),corrected_point=q.tolist(),
                    delta_m=delta.tolist(),displacement_m=float(np.linalg.norm(delta)),original_failure=cause)
            except RouteRejected:
                continue
        raise RouteRejected('NO_LOCAL_POINT_REPAIR',original_point=p.tolist(),original_failure=cause,
                            max_xy_m=REPAIR_XY,max_total_m=REPAIR_TOTAL)

    def strategy_hints(self,points,mode):
        hints=[]
        if mode=='over':
            if np.linalg.norm(points[0][:2]-self.start[:2])>.15:
                hints.append('FIRST_POINT_FAR_FROM_START: rising diagonal is unvalidated')
            if np.linalg.norm(points[-1][:2]-self.goal[:2])>.15:
                hints.append('LAST_POINT_FAR_FROM_GOAL: descending diagonal is unvalidated')
        else:
            for i,p in enumerate(points):
                lateral=float((p[:2]-self.start[:2])@self.left)
                if (mode=='left' and lateral<0) or (mode=='right' and lateral>0):
                    hints.append(f'W{i+1} is opposite the preferred {mode} side; physical clearance decides')
        return hints

    def validate(self,reply,mode):
        marked=self.world_points(reply,mode)
        points,checks=[],[]
        for name,original in marked:
            p,check,repair=self.repair_point(original)
            points.append(p)
            checks.append(dict(id=name,requested_point=original.tolist(),point=p.tolist(),repair=repair,**check))
        hints=self.strategy_hints(points,mode)
        for check in checks: check['strategy_hints']=hints
        return [p.tolist() for p in points],checks

    def metadata(self,mode):
        return dict(geometry='conservative table-supported 3D boxes from current RGB-D',
            internal_grid_m=GRID,bounds=[b.tolist() for b in self.bounds],
            workspace_z_upper_enforced=self.enforce_workspace_z_upper_bound,mode=mode,
            start=self.start.tolist(),goal=self.goal.tolist(),forward_world_xy=self.forward.tolist(),
            left_world_xy=self.left.tolist(),
            planning_input='structured-world-text',frame='world',units='m',
            point_format='1-2 gripper-center world XYZ points; agent selects XYZ',
            shape=self.shape,z_floor=self.z_floor,recommended_waypoint_z_m=self.mode_height(mode),
            z_carry=self.z_carry,z_over=self.z_over,obstacle_top=self.obstacle_top,
            relevant_obstacles=[c['id'] for c in self.relevant],obstacles=self.components,
            xy_region_gate='REMOVED',point_visibility_check='NOT_PERFORMED',
            unknown='occluded geometry is not reconstructed; no point visibility rejection',
            repair_limits=dict(xy_m=REPAIR_XY,total_m=REPAIR_TOTAL),
            route_check='NOT_PERFORMED',whole_arm_check='NOT_PERFORMED')

    def planning_request(self,mode,feedback):
        if mode not in MODES:
            raise RouteRejected('INVALID_MODE')
        request=dict(schema='encore-world-waypoints-v2',frame='world',units='m',
            task=dict(method=mode,destination_xyz=self.goal.tolist(),
                waypoint_count=dict(minimum=1,maximum=2)),
            state=dict(current_position_xyz=self.start.tolist(),holding=self.holding),
            scene=dict(up_axis='+Z',source='calibrated_dual_view_rgbd',
                bbox_type='table_supported_conservative_aabb',
                bbox_includes_tool_envelope=False,bbox_includes_clearance_margins=False,
                obstacle_id_scope='current_request',unobserved_space='unknown',
                table_z_m=self.table_z,
                obstacles=[dict(id=c['id'],min_xyz=c['minimum'],max_xyz=c['maximum'])
                           for c in self.components],
                runtime_checks=dict(endpoint_proxy='enforced',connecting_segments='not_performed',
                    whole_arm='not_performed',point_visibility='not_performed')),
            hard_constraints=dict(preserve_destination=True,
                gripper_policy='keep_closed' if self.holding else 'preserve_original_state',
                rotation_policy='native_api_default' if self.holding else 'preserve_original_command',
                workspace=dict(min_xyz=self.bounds[0].tolist(),max_xyz=self.bounds[1].tolist()),
                workspace_z_upper_enforced=self.enforce_workspace_z_upper_bound,
                minimum_tool_center_z_m=self.z_floor,tool_envelope_m=self.shape,
                clearance=dict(depth_margin_m=DEPTH_MARGIN,movement_tolerance_m=MOVE_TOL,
                    above_obstacle_min_tool_z_m={
                        c['id']:c['height']+self.shape['down']+DEPTH_MARGIN+MOVE_TOL
                        for c in self.components})),
            planning_hints=dict(forward_world_xy=self.forward.tolist(),
                left_world_xy=self.left.tolist(),right_world_xy=(-self.left).tolist(),
                recommended_waypoint_z_m=self.mode_height(mode)),
            feedback=dict(obstacle_id_scope='previous_request',failures=feedback))
        if self.heading_policy!='start_to_goal_xy':
            request['planning_hints']['heading_policy']=self.heading_policy
        return request

    def photo(self,mode,camera_index):
        
        frame=self.frames[camera_index]
        image=Image.fromarray(frame.rgb.copy());draw=ImageDraw.Draw(image)
        try: font=ImageFont.truetype('DejaVuSans.ttf',13)
        except OSError: font=ImageFont.load_default()
        relevant={c['id'] for c in self.relevant};labels=[]
        for obj in self.components:
            lo,hi=np.asarray(obj['minimum']),np.asarray(obj['maximum'])
            corners=[np.array([x,y,z]) for x,y,z in itertools.product((lo[0],hi[0]),(lo[1],hi[1]),(lo[2],hi[2]))]
            uv=[project(frame,p) for p in corners]
            color=(255,160,50) if obj['id'] in relevant else (230,190,100)
            for i,j in itertools.combinations(range(8),2):
                if (i^j) in (1,2,4) and uv[i] is not None and uv[j] is not None:
                    draw.line([uv[i],uv[j]],fill=color,width=1)
            visible=[q for q in uv if q is not None and 0<=q[0]<image.width and 0<=q[1]<image.height]
            if not visible: continue
            x=max(2,min(image.width-125,min(q[0] for q in visible)))
            y=max(30,min(image.height-20,min(q[1] for q in visible)-18))
            for _ in range(20):
                rect=(x,y,x+124,y+17)
                if not any(rect[0]<r[2] and rect[2]>r[0] and rect[1]<r[3] and rect[3]>r[1] for r in labels): break
                y=min(image.height-19,y+18)
            labels.append(rect);draw.rectangle(rect,fill='black')
            draw.text((x+2,y),f"{obj['id']} top {obj['height']:.2f}m",fill=color,font=font)
        z=self.mode_height(mode)
        for name,p,color,hollow in [('S',self.start,'cyan',False),('G',self.goal,'lime',False),
            ('S_LIFT',np.r_[self.start[:2],z],'cyan',True),('G_ABOVE',np.r_[self.goal[:2],z],'lime',True)]:
            q=project(frame,p)
            if q is None: continue
            x,y=q
            draw.ellipse((x-6,y-6,x+6,y+6),outline=color,fill=None if hollow else color,width=2)
            draw.text((x+8,y-5),name,fill=color,font=font)
        draw.rectangle((0,0,image.width-1,27),fill='black')
        draw.text((5,3),f'{mode.upper()} | suggested z={z:.2f}m | diagnostic view',fill='white',font=font)
        return image
