from __future__ import annotations
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .collision_geometry import RouteRejected, check_bounds, project
from .collision_three_mode import PlanningScene, envelope
from .collision_scene_3d import DEFAULT_CONFIG, SceneState, build_scene, segment_box_distance


def instance_waypoint_prompt(request):
    text = '''You are the waypoint-planning agent for a robot-arm detour.
Return 1 or 2 ordered tool-center waypoints: S -> W1 -> optional W2 -> G.
All positions use world coordinates in meters; +Z is up. Preserve G exactly.
Read task.method (over, left, right), current S, workspace, gripper policy,
rotation policy, and the forward/left/right direction vectors.

scene.obstacles are oriented bounding boxes from multi-view RGB-D.
center_xyz is the center; half_extents_xyz contains HALF dimensions.
The COLUMNS of rotation_world_from_box are the local box axes in world.
For a world position p, its box coordinates are R^T * (p-center).
min_xyz/max_xyz are derived world AABBs for quick hints only. They do not
replace the oriented boxes.
The obstacle boxes contain NO tool envelope or safety margins.

Use the supplied rotation-invariant planning sphere centered at
S / the commanded tool center. Its radius is
hard_constraints.tool_envelope_m.rotation_invariant_radius_m.
Use that supplied size; do not infer another size from the holding flag.
Add clearance.depth_margin_m and clearance.movement_tolerance_m ONCE.
Every complete connecting segment must stay farther than that summed radius
from EVERY oriented obstacle. Check the segment interior, not only endpoints.
The program records non-enforcing continuous segment-to-OBB diagnostics from the planning
observation; it does not refresh geometry or veto each native short move.
It does not check the whole arm. GMO detects contact during actual motion.

Keep every waypoint inside workspace and above minimum_tool_center_z_m.
Choose X/Y/Z independently. The recommended height is a hint, not a plane.
For over, rise near S before crossing, then approach G. For left/right,
establish enough clearance on that side before advancing. Check all segments
including S->W1 and the final descent to G. Do not change the destination,
command orientation, release a held object, or add arbitrary actions.

Use feedback.failures as recorded evidence. Historical obstacle IDs are local
to their earlier requests. An output-format failure is not geometric evidence.

Return exactly one JSON object, without explanation or extra fields:
{"mode":"over|left|right","frame":"world","units":"m",
 "waypoints_world":[{"id":"W1","xyz":[x,y,z]}]}
Use exactly task.method for mode; optional W2 follows W1. All XYZ are finite.

INPUT_JSON:
'''
    if not request.get('hard_constraints', {}).get('workspace_z_upper_enforced', True):
        text=text.replace('Keep every waypoint inside workspace and above minimum_tool_center_z_m.',
                          'Keep every waypoint inside the X/Y workspace and above minimum_tool_center_z_m; the workspace Z upper bound is advisory.')
    return text + json.dumps(request, ensure_ascii=False, separators=(',', ':'))


class InstancePlanningScene(PlanningScene):
    def __init__(self, frames, bounds, signature, start, goal, table_z=0., *, tool_pose=None,
                 state=None, config=DEFAULT_CONFIG, enforce_workspace_z_upper_bound=True,
                 perception_bounds=None):
        self.frames = frames
        self.bounds = tuple(np.asarray(x, float) for x in bounds)
        self.enforce_workspace_z_upper_bound=bool(enforce_workspace_z_upper_bound)
        self.start, self.goal = np.asarray(start, float), np.asarray(goal, float)
        self.table_z, self.config = float(table_z), config
        self.holding = bool(signature.get('holding', True))
        self.fixed_tool = signature.get('payload_mode') == 'FIXED_TOOL'
        self.state = state if state is not None else SceneState()
        if self.fixed_tool:
            self.state.payload.clear()
        if tool_pose is None:
            tool_pose = np.eye(4)
            tool_pose[:3, 3] = start
        self.tool_pose = np.asarray(tool_pose, float)
        gripper_radius = math.hypot(.05, .07)
        radius = gripper_radius
        if not self.fixed_tool:
            base = envelope(signature) if self.state.payload.local_box is None else dict(radius=.05,down=.02,up=.07)
            radius = max(radius, self.state.payload.radius())
            if self.holding and self.state.payload.local_box is None:
                radius = max(radius, math.hypot(base['radius'], max(base['down'], base['up'])))
        self.radius = float(radius)
        self.padding = radius + config.safety_margin_m + config.movement_tolerance_m
        self.shape = dict(radius=radius, xy_padding=self.padding, down=radius, up=radius,
                          rotation_invariant_radius_m=radius)
        scene_bounds=self.bounds if perception_bounds is None else perception_bounds
        self.geometry = build_scene(frames, scene_bounds, self.tool_pose, self.state, config,
                                    table_z, max(.15, self.padding))
        if not self.fixed_tool:
            self.radius=max(self.radius,self.state.payload.radius())
        self.padding=self.radius+config.safety_margin_m+config.movement_tolerance_m
        self.shape=dict(radius=self.radius,xy_padding=self.padding,down=self.radius,up=self.radius,
                        rotation_invariant_radius_m=self.radius)
        self.cloud = self.geometry.cloud
        self.height = np.empty((0, 0))
        delta = self.goal[:2] - self.start[:2]
        self.length = float(np.linalg.norm(delta))
        self.heading_policy = 'start_to_goal_xy' if self.length >= .03 else 'world_x_for_vertical_or_short_xy'
        self.forward = delta / self.length if self.length >= .03 else np.array([1., 0.])
        self.left = np.array([-self.forward[1], self.forward[0]])
        self.eef_containing_obb_ids = [box.id for box in self.geometry.boxes
            if self.fixed_tool and np.all(
                np.abs((self.start-box.center) @ box.rotation) <= box.half + 1e-9)]
        self.planning_boxes = [box for box in self.geometry.boxes
                              if box.id not in self.eef_containing_obb_ids]
        self.components = []
        for box in self.planning_boxes:
            corners = box.corners()
            along = (corners[:, :2] - self.start[:2]) @ self.forward
            lateral = (corners[:, :2] - self.start[:2]) @ self.left
            self.components.append(dict(**box.to_dict(), minimum=corners.min(0).tolist(),
                maximum=corners.max(0).tolist(), height=float(corners[:, 2].max()),
                front=float(along.min()), back=float(along.max()),
                left=float(lateral.max()), right=float(lateral.min())))
        self.z_floor = table_z + self.padding + config.surface_gap_m
        self.z_carry = max(self.start[2], self.goal[2], self.z_floor)
        self.relevant = [b for b in self.components if b['back'] > -self.padding and
                         b['front'] < self.length + self.padding and
                         b['right'] < self.padding and b['left'] > -self.padding]
        self.obstacle_top = max((b['height'] for b in self.relevant), default=table_z)
        self.z_over = math.ceil((max(self.z_carry, self.obstacle_top + self.padding) + 1e-8)/.05)*.05
        self.last_route_check = None

    def mode_height(self, mode):
        if mode not in ('over','left','right'):
            raise RouteRejected('INVALID_MODE')
        height=self.z_over if mode=='over' else self.z_carry
        return float(min(self.bounds[1][2],height) if self.enforce_workspace_z_upper_bound else height)

    def point_check(self, point):
        p = np.asarray(point, float)
        if p.shape != (3,) or not np.isfinite(p).all():
            raise RouteRejected('INVALID_3D_POINT')
        return dict(status='passed', scope='finite 3D waypoint only',
                    obstacle_veto='NOT_ENFORCED')

    def world_points(self, reply, mode):
        if not isinstance(reply, dict) or reply.get('frame')!='world':
            raise RouteRejected('COORDINATE_FRAME_MISMATCH')
        if reply.get('units')!='m':
            raise RouteRejected('COORDINATE_UNITS_MISMATCH')
        raw=reply.get('waypoints_world')
        if not isinstance(raw, list):
            raise RouteRejected('INVALID_WAYPOINTS')
        result=[]
        for i,item in enumerate(raw, 1):
            xyz=item.get('xyz') if isinstance(item, dict) else item
            if (not isinstance(xyz, list) or len(xyz)!=3 or
                    any(isinstance(v,(bool,np.bool_)) or
                        not isinstance(v,(int,float,np.integer,np.floating)) for v in xyz)):
                raise RouteRejected('INVALID_3D_POINT',index=i)
            point=np.asarray(xyz,float)
            if not np.isfinite(point).all():
                raise RouteRejected('INVALID_3D_POINT',index=i)
            result.append((f'W{i}',point))
        return result

    def check_route(self, points):
        points = np.asarray(points, float)
        if points.ndim != 2 or points.shape[1] != 3 or len(points) < 2 or not np.isfinite(points).all():
            raise RouteRejected('INVALID_ROUTE')
        minimum = math.inf
        segments = []
        errors=[]
        for i, (start, end) in enumerate(zip(points[:-1], points[1:])):
            nearest = None
            for box in self.geometry.boxes:
                try:
                    distance, t = segment_box_distance(start, end, box)
                except Exception as exc:
                    errors.append(dict(segment=i,obstacle=box.id,error_type=type(exc).__name__))
                    continue
                if not np.isfinite(distance):
                    errors.append(dict(segment=i,obstacle=box.id,error_type='NONFINITE_DISTANCE'))
                    continue
                clearance = distance - self.padding
                if clearance < minimum:
                    minimum = clearance
                if nearest is None or clearance < nearest['clearance_m']:
                    nearest = dict(obstacle=box.id, clearance_m=clearance, segment_parameter=t)
            segments.append(dict(segment=i, start=start.tolist(), end=end.tolist(), nearest=nearest))
        result = dict(status='NOT_ENFORCED', method='continuous-segment-to-obb-diagnostic', segments=segments,
                      diagnostic_errors=errors,
                      minimum_clearance_m=None if math.isinf(minimum) else minimum,
                      tool_radius_m=self.radius, total_padding_m=self.padding,
                      support_height_scope='proposed_waypoints',whole_arm='not_performed')
        self.last_route_check = result
        return result

    def validate(self, reply, mode):
        marked=self.world_points(reply,mode)
        points=[p.tolist() for _,p in marked]
        checks=[dict(id=name,requested_point=p.tolist(),point=p.tolist(),
                     repair=dict(applied=False,displacement_m=0.),**self.point_check(p))
                for name,p in marked]
        self.check_route([self.start,*points,self.goal])
        return points, checks

    def metadata(self, mode):
        return dict(geometry='instances-v2', config=self.config.to_dict(), frame='world', units='m', mode=mode,
            start=self.start.tolist(), goal=self.goal.tolist(), obstacles=[b.to_dict() for b in self.geometry.boxes],
            attached_payload=self.state.payload.to_dict(self.tool_pose), shape=self.shape,
            table_plane=self.geometry.plane.tolist(), z_floor=self.z_floor,
            recommended_waypoint_z_m=self.mode_height(mode), route_check='NOT_ENFORCED',
            workspace_z_upper_enforced=self.enforce_workspace_z_upper_bound,
            whole_arm_check='NOT_PERFORMED', point_visibility_check='NOT_PERFORMED',
            raw_point_count=self.geometry.raw_count, environment_point_count=len(self.cloud),
            removed_payload_points=self.geometry.removed_payload_points,
            consolidation=self.geometry.consolidation,
            raw_instances=[b.to_dict() for b in self.geometry.raw_boxes],
            members_by_obstacle={b.id:list(b.members) for b in self.geometry.boxes},
            eef_containing_obb_ids=self.eef_containing_obb_ids,
            repair_limits='NOT_ENFORCED')

    def planning_request(self, mode, feedback):
        request = super().planning_request(mode, feedback)
        request['schema'] = 'encore-world-waypoints-v3'
        scene = request['scene']
        scene.update(source='multi_view_rgbd', bbox_type='oriented_observed_instances',
                     obstacles=[{k:v for k,v in box.to_dict().items() if k!='track_id'} for box in self.planning_boxes],
                     runtime_checks=dict(endpoint_proxy='not_enforced', connecting_segments='not_enforced',
                                         whole_arm='not_performed', point_visibility='not_performed'))
        scene.pop('unobserved_space', None)
        request['hard_constraints']['clearance']['depth_margin_m'] = self.config.safety_margin_m
        request['hard_constraints']['clearance']['movement_tolerance_m'] = self.config.movement_tolerance_m
        return request

    def photo(self, mode, camera_index):
        frame = self.frames[camera_index]
        image = Image.fromarray(frame.rgb.copy())
        draw = ImageDraw.Draw(image)
        items = [(box, (255, 160, 50), box.id) for box in self.geometry.boxes]
        if self.geometry.payload is not None:
            items.append((self.geometry.payload, (30, 220, 255), 'PAYLOAD'))
        for box, color, label in items:
            uv = [project(frame, p) for p in box.corners()]
            for i in range(8):
                for mask in (1, 2, 4):
                    j = i ^ mask
                    if i < j and uv[i] is not None and uv[j] is not None:
                        draw.line([uv[i], uv[j]], fill=color, width=2)
            visible = [p for p in uv if p is not None and 0 <= p[0] < image.width and 0 <= p[1] < image.height]
            if visible:
                x, y = min(visible, key=lambda p:p[1])
                draw.text((max(0, x), max(0, y-14)), label, fill=color, stroke_width=1, stroke_fill='black')
        for label, p, color in [('S', self.start, 'cyan'), ('G', self.goal, 'lime')]:
            uv = project(frame, p)
            if uv is not None:
                x, y = uv
                draw.ellipse((x-5, y-5, x+5, y+5), outline=color, width=2)
                draw.text((x+7, y), label, fill=color)
        return image

    def export(self, directory, mode):
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        labels = np.full(len(self.cloud), -1, np.int32)
        for i, box in enumerate(self.geometry.boxes):
            labels[box.point_indices] = i
        raw_labels=np.full(len(self.cloud),-1,np.int32)
        for i,box in enumerate(self.geometry.raw_boxes):raw_labels[box.point_indices]=i
        np.savez_compressed(path/'instance_cloud.npz', points=self.cloud, instance=labels,raw_instance=raw_labels,
                            camera=self.geometry.views, pixels=self.geometry.pixels,
                            tool_pose=self.tool_pose, table_plane=self.geometry.plane)
        np.savez_compressed(path/'payload_template.npz',
                            points_tool=(self.state.payload.local_points if self.state.payload.local_points is not None
                                         else np.empty((0, 3))), tool_pose=self.tool_pose)
        (path/'consolidation.json').write_text(json.dumps(self.geometry.consolidation,indent=2)+'\n')
        (path/'raw_instances.json').write_text(json.dumps([b.to_dict() for b in self.geometry.raw_boxes],indent=2)+'\n')
        for i, frame in enumerate(self.frames):
            self.photo(mode, i).save(path/f'{frame.camera}_obb.png')
        write_viewer(path/'scene.html', self)


def write_viewer(path, scene):
    p = scene.cloud[::max(1, math.ceil(len(scene.cloud)/20000))]
    boxes = [dict(label=b.id, corners=b.corners().tolist(), color='#ffad42') for b in scene.geometry.boxes]
    if scene.geometry.payload is not None:
        b = scene.geometry.payload
        boxes.append(dict(label='PAYLOAD', corners=b.corners().tolist(), color='#24dfff'))
    data = json.dumps(dict(points=np.round(p, 5).tolist(), boxes=boxes,
                           center=((scene.bounds[0]+scene.bounds[1])/2).tolist()))
    html = '''<!doctype html><meta charset="utf-8"><title>Encore 3D scene</title>
<style>body{margin:0;background:#111a26;color:#edf3fb;font:15px system-ui}header{padding:14px}canvas{display:block;width:100vw;height:88vh}label{margin:12px}</style>
<header>Encore 3D · Drag to rotate · Scroll to zoom <label><input id="cloud" type="checkbox" checked>Point cloud</label></header><canvas></canvas>
<script>const data=DATA;const c=document.querySelector('canvas'),x=c.getContext('2d');let yaw=.7,pitch=.6,zoom=650,drag=false,px=0,py=0;
function project(p){let a=p.map((v,i)=>v-data.center[i]);let u=Math.cos(yaw)*a[0]-Math.sin(yaw)*a[1],v=Math.sin(yaw)*a[0]+Math.cos(yaw)*a[1];return[c.width/2+zoom*u,c.height/2+zoom*(Math.sin(pitch)*v-Math.cos(pitch)*a[2])];}
function draw(){c.width=c.clientWidth*devicePixelRatio;c.height=c.clientHeight*devicePixelRatio;x.fillStyle='#111a26';x.fillRect(0,0,c.width,c.height);if(document.querySelector('#cloud').checked){x.fillStyle='#8ba5bd';for(const p of data.points){let a=project(p);x.fillRect(a[0],a[1],2,2);}}for(const b of data.boxes){let ps=b.corners.map(project);x.strokeStyle=b.color;x.fillStyle=b.color;x.lineWidth=2;for(let i=0;i<8;i++)for(const m of [1,2,4]){let j=i^m;if(i<j){x.beginPath();x.moveTo(...ps[i]);x.lineTo(...ps[j]);x.stroke();}}x.fillText(b.label,ps[0][0],ps[0][1]);}}
c.onpointerdown=e=>{drag=true;px=e.clientX;py=e.clientY;c.setPointerCapture(e.pointerId)};c.onpointerup=()=>drag=false;c.onpointermove=e=>{if(drag){yaw+=(e.clientX-px)*.01;pitch=Math.max(-1.5,Math.min(1.5,pitch+(e.clientY-py)*.01));px=e.clientX;py=e.clientY;draw()}};c.onwheel=e=>{e.preventDefault();zoom*=Math.exp(-e.deltaY*.001);draw()};document.querySelector('#cloud').onchange=draw;window.onresize=draw;draw();</script>'''
    Path(path).write_text(html.replace('DATA', data))
