from __future__ import annotations
from collections import deque
from contextlib import contextmanager
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import time
from zoneinfo import ZoneInfo

import numpy as np
from PIL import Image, ImageDraw

from .collision_geometry import (RouteRejected, check_bounds, normalized_points, paired_waypoints,
                                     project, ray, sample_route, verify_route, tracked_held_offset, verify_retreat_escape)

from collision_backend import activate, model_python
ROOT = activate()
COLORS = [(255, 205, 0), (240, 130, 0)]
THREE_MODE_RETREAT_M = .10
RETREAT_STEP_M = .025


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False,
                               default=lambda x: x.tolist() if isinstance(x, np.ndarray) else str(x))+'\n')


@contextmanager
def _planning_failure_stage(stage, waypoints=None):
    try:
        yield
    except RouteRejected as exc:
        exc.planning_stage = ('output_contract' if stage == 'service'
                              and exc.reason == 'INVALID_AGENT_JSON' else
                              'segment_geometry' if exc.reason.startswith('SEGMENT_') else stage)
        if waypoints is not None and not hasattr(exc,"previous_waypoints_world"):
            exc.previous_waypoints_world = waypoints
        raise


def unwrap_agent_answer(result):
    if not isinstance(result,dict) or set(result)!={'answer'}:
        return result,None
    inner=result['answer']
    encoded=isinstance(inner,str)
    if encoded:
        try:
            inner=json.loads(inner)
        except ValueError:
            return result,None
    if not isinstance(inner,dict):
        return result,None
    return inner,dict(wrapper='answer',decoded_json_string=encoded)


def calibration(frames):
    return {f.camera: dict(K=f.intrinsics.tolist(), T_world_camera=f.t_base_cam.tolist(),
                          width=f.rgb.shape[1], height=f.rgb.shape[0],
                          convention='RGB top-left; u right/v down; CV camera +z forward') for f in frames}


def link_observation_artifacts(source, path, frames):
    names=['calibration.json','state.json','instance_cloud.npz','payload_template.npz',
           'consolidation.json','raw_instances.json','scene.html']
    for i,frame in enumerate(frames):
        label='TOP' if i==0 else 'AGENT' if i==1 else frame.camera
        names.extend(f'{label}{suffix}' for suffix in
            ('_rgb.png','_depth.npy','_robot_self_mask.npy','_depth.png'))
        names.append(f'{frame.camera}_obb.png')
    for name in names:
        original=source/name
        if original.is_file():
            (path/name).symlink_to(os.path.relpath(original,path))


def overlay(frame, start, goal, points=(), grid=True):
    image = Image.fromarray(frame.rgb.copy())
    draw = ImageDraw.Draw(image)
    if grid:
        for x in range(0, image.width, 64):
            draw.line([(x,0),(x,image.height)], fill=(110,110,110), width=1)
            draw.text((x+2,2), str(x), fill='white')
        for y in range(0, image.height, 64):
            draw.line([(0,y),(image.width,y)], fill=(110,110,110), width=1)
            draw.text((2,y+2), str(y), fill='white')
    projected = []
    for label, p, color in [('S',start,'blue'), *[(f'W{i+1}', p, COLORS[i%len(COLORS)]) for i,p in enumerate(points)],
                             ('G',goal,'lime')]:
        uv = project(frame, p)
        if uv is not None:
            x,y = uv
            draw.ellipse((x-5,y-5,x+5,y+5), fill=color)
            draw.text((x+6,y+4),label,fill=color)
            projected.append(uv)
    if len(projected)>1:
        draw.line(projected, fill='yellow', width=2)
    return image


def epipolar_image(top, agent, marked, bounds, start, goal):
    image = overlay(agent, start, goal)
    draw = ImageDraw.Draw(image)
    for i, (name, normalized) in enumerate(marked):
        pixel = normalized*np.array([top.rgb.shape[1]-1,top.rgb.shape[0]-1])
        origin,direction = ray(top,pixel)
        path=[]
        for z in np.arange(bounds[0][2], bounds[1][2]+.001, .05):
            if abs(direction[2]) < 1e-9:
                continue
            distance=(z-origin[2])/direction[2]
            if distance<=0:
                continue
            p=origin+distance*direction
            if np.any(p[:2]<bounds[0][:2]) or np.any(p[:2]>bounds[1][:2]):
                continue
            uv=project(agent,p)
            if uv is not None:
                path.append(uv)
                x,y=uv
                draw.ellipse((x-2,y-2,x+2,y+2),fill=COLORS[i])
                draw.text((x+3,y),f'{name} z={z:.2f}m',fill=COLORS[i])
        if len(path)>1:
            draw.line(path,fill=COLORS[i],width=2)
    return image


class VisualWorker:
    def __init__(self, config=ROOT/'configs/libero.yaml', python=None):
        self.config, self.python = str(config), str(python or model_python())

    def query(self, prompt, images, out):
        out=Path(out)
        out.mkdir(parents=True,exist_ok=True)
        request=dict(config=self.config,prompt=prompt,images=images)
        save_json(out/'request.json',request)
        started=time.monotonic()
        start_wall=time.time()
        result=None
        try:
            result=subprocess.run([self.python,str(Path(__file__).with_name('collision_vlm_worker.py')),
                                   str(out/'request.json'),str(out/'response.json')],
                                  stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,
                                  timeout=180 if not images else 120)
        except subprocess.TimeoutExpired:
            raise RouteRejected('VISION_TIMEOUT') from None
        finally:
            finished=time.monotonic()
            save_json(out/'timing.json',dict(elapsed_s=finished-started,image_count=len(images),
                                           started_monotonic_s=started,finished_monotonic_s=finished,
                                           started_wall_s=start_wall,finished_wall_s=time.time(),
                                           returncode=getattr(result,'returncode',None),
                                           input_modality='text-only' if not images else 'text-and-images'))
        if not (out/'response.json').is_file():
            raise RouteRejected('VISION_WORKER_FAILED')
        response=json.loads((out/'response.json').read_text())
        if not response.get('ok'):
            details={k:response[k] for k in ('error_type','provider_http','provider_code','provider_message','safe_message') if k in response}
            raise RouteRejected(response.get('error','VISION_SERVICE_ERROR'),**details)
        value,normalization=unwrap_agent_answer(response['result'])
        if normalization is not None:
            save_json(out/'normalized_response.json',dict(normalization=normalization,result=value))
        return value

    def preflight(self, out, with_images=True):
        out=Path(out)
        out.mkdir(parents=True,exist_ok=True)
        if not with_images:
            return self.query('Connectivity check for the structured world-coordinate waypoint planner. '
                              'Return JSON only: {"status":"ready"}.',[],out)
        Image.new('RGB',(32,32),(0,100,240)).save(out/'probe.png')
        return self.query('Read this blue image. Return only {"status":"ready"}.',
                          [dict(name='PROBE',path=str(out/'probe.png'))],out)


class CollisionRecovery:
    def __init__(self, robot, out, *, config, trigger='force-on-stall', start_mode='strategy',
                 worker=None, vla_endpoint='http://127.0.0.1:28113', deadline=None, verification='enforce',
                 planner='legacy', calibration_file=None, test_mode=None, hold_min_gap_m=None,
                 blocked_motion=None, geometry=None, staged=False):
        self.robot,self.out=robot,Path(out)
        self.out.mkdir(parents=True,exist_ok=True)
        self.trigger,self.start_mode=trigger,start_mode
        if verification not in ('off','enforce'):
            raise ValueError('unknown collision verification mode')
        self.verification=verification
        self.hold_min_gap_m=hold_min_gap_m
        if planner not in ('legacy','three-mode'):
            raise ValueError('unknown collision planner')
        if test_mode is not None and (planner!='three-mode' or test_mode not in ('over','left','right')):
            raise ValueError('collision test mode requires three-mode and over/left/right')
        self.planner=planner
        self.staged=bool(staged)
        self.enforce_workspace_z_upper_bound=bool(getattr(getattr(getattr(robot,'cfg',None),'safety',None),
            'guardian_enforce_workspace_z_upper_bound',False))
        self.geometry=geometry or ('instances-v2' if planner=='three-mode' else 'heightmap-v1')
        if self.geometry not in ('heightmap-v1','instances-v2'):
            raise ValueError('unknown collision geometry')
        if planner=='legacy':
            self.geometry='heightmap-v1'
        from .collision_scene_3d import SceneState
        observer=getattr(robot,'_collision_observer',getattr(robot,'_collision_sensor',None))
        self.scene_state=observer.scene_state if observer is not None else SceneState()
        self._captured_scene=None
        self._planning_observation=None
        self.test_mode=test_mode
        self.calibration_file=Path(calibration_file) if calibration_file else None
        self.worker=worker or VisualWorker(config)
        self.vla_endpoint=vla_endpoint
        self.deadline=deadline or time.time()+1200
        self._started_monotonic=time.monotonic()
        self.used=False
        self._sequence=None
        self.transport_snapshot=None
        self._held_offset=None
        self.blocked_motion=dict(blocked_motion) if blocked_motion is not None else None
        self.result={'schema':'encore-collision-recovery-v1','status':'not_triggered',
                     'forced_recovery':trigger=='force-on-stall','start_mode':start_mode,
                     'verification':verification,'attempts':[],'vla_triggered':False}
        self.result.update(planner=planner, geometry=self.geometry, test_mode=test_mode,
                           workspace_z_upper_enforced=self.enforce_workspace_z_upper_bound,
                           retreat_policy='toward-command-start',
                           planning_input='structured-world-text' if planner=='three-mode' else 'calibrated-rgb',
                           waypoint_frame='world',waypoint_units='m',
                           point_constraints=('NOT_ENFORCED' if planner=='three-mode' and self.geometry=='instances-v2'
                                              else 'enforce' if planner=='three-mode' else verification),
                           point_visibility_check='NOT_PERFORMED' if planner=='three-mode' else verification,
                           route_check=('NOT_ENFORCED' if self.geometry=='instances-v2' else 'NOT_PERFORMED') if planner=='three-mode' else verification,
                           whole_arm_check='NOT_PERFORMED',
                           rotation_policy='retreat-and-route-position-only-feedback-disabled')
        self.save()

    def record_transport_start(self):
        if self.used or self.transport_snapshot is not None:
            return
        frames,_=self.capture('transport_start')
        self.transport_snapshot=(frames,self.robot.get_cartesian('arm').copy())

    def save(self):
        save_json(self.out/'recovery.json',self.result)

    def event(self,event,**fields):
        monotonic=time.monotonic()
        row=dict(event=event,sim_steps=int(self.robot.sim_steps),
                 sim_time_s=float(self.robot.env.env.sim.data.time),
                 wall_time_s=round(time.time(),6),
                 monotonic_s=monotonic,timestamp=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
                 elapsed_monotonic_s=round(monotonic-self._started_monotonic,6),**fields)
        with (self.out/'events.jsonl').open('a') as stream:
            stream.write(json.dumps(row,default=lambda x:x.tolist() if isinstance(x,np.ndarray) else str(x))+'\n')

    def capture(self,name,*,build_scene=True):
        self.event('OBSERVATION_START',name=name)
        path=self.out/name
        path.mkdir(parents=True,exist_ok=False)
        before=self.robot.sim_steps
        from .collision_sensor_rig import capture_frames
        if self.geometry=='instances-v2' and getattr(self.robot,'_collision_sensor_rig',None) is not None:
            frames=capture_frames(self.robot,self.geometry,
                timing_callback=lambda event,**fields:self.event(event,name=name,**fields))
        else:
            frames=capture_frames(self.robot,self.geometry)
        if self.robot.sim_steps!=before:
            raise RouteRejected('UNSYNCHRONIZED_FRAMES')
        self.event('OBSERVATION_ARTIFACTS_START',name=name)
        cal=calibration(frames)
        if self.calibration_file:
            expected=json.loads(self.calibration_file.read_text())['cameras']
            for camera,item in cal.items():
                other=expected.get(camera,{})
                if not other and self.geometry=='instances-v2' and camera not in ('cam_top','cam_high'):
                    continue
                intrinsic=np.asarray(other.get('K',[]),float)
                if self.geometry=='instances-v2' and intrinsic.shape==(3,3):
                    intrinsic=np.diag([item['width']/other['width'],item['height']/other['height'],1.])@intrinsic
                if (intrinsic.shape!=(3,3) or
                    not np.allclose(item['K'],intrinsic,rtol=0,atol=1e-7) or
                    not np.allclose(item['T_world_camera'],other.get('T_world_camera',[]),rtol=0,atol=1e-7)):
                    raise RouteRejected('LIVE_CALIBRATION_MISMATCH',camera=camera)
        encoded=json.dumps(cal,sort_keys=True).encode()
        save_json(path/'calibration.json',dict(cameras=cal,sha256=hashlib.sha256(encoded).hexdigest(),
                                              sim_steps=before))
        save_json(path/'state.json',dict(eef=self.robot.get_cartesian('arm'),
                                        rotation=self.robot.get_tool_rotation('arm'),
                                        gripper=self.robot.get_gripper('arm')))
        for label,frame in zip(('TOP','AGENT',*[f.camera for f in frames[2:]]),frames):
            self.event('FRAME_ARTIFACTS_START',name=name,camera=frame.camera)
            Image.fromarray(frame.rgb).save(path/f'{label}_rgb.png')
            np.save(path/f'{label}_depth.npy',frame.depth)
            np.save(path/f'{label}_robot_self_mask.npy',frame.robot_self_mask)
            d=np.nan_to_num((frame.depth-.2)/1.8,nan=0,posinf=1)
            gray=(np.clip(d,0,1)*255).astype(np.uint8)
            rgb=np.repeat(gray[:,:,None],3,axis=2)
            rgb[~np.isfinite(frame.depth)]=(255,0,255)
            Image.fromarray(rgb).save(path/f'{label}_depth.png')
            self.event('FRAME_ARTIFACTS_FINISH',name=name,camera=frame.camera)
        self.event('OBSERVATION_ARTIFACTS_FINISH',name=name)
        if (build_scene and self.geometry=='instances-v2' and self.planner=='three-mode'
                and hasattr(self,'_signature')):
            self._captured_scene=self.instance_scene(frames,path,self.result['goal'])
        self.event('OBSERVATION_FINISH',name=name)
        self.event('OBSERVATION',name=name)
        return frames,path

    def instance_scene(self,frames,path,goal):
        from .collision_instance_planning import InstancePlanningScene
        from .collision_sensor_rig import tool_pose
        self.event('SCENE_BUILD_START')
        scene_bounds=self.bounds()
        perception_bounds=scene_bounds
        if not self.enforce_workspace_z_upper_bound:
            perception_bounds=(scene_bounds[0].copy(),scene_bounds[1].copy())
            perception_bounds[1][2]=np.inf
        self.event('SCENE_GEOMETRY_START')
        scene=InstancePlanningScene(frames,scene_bounds,self._signature,self.robot.get_cartesian('arm'),goal,
            table_z=float(getattr(self.robot.cfg,'table_z',0.)),tool_pose=tool_pose(self.robot),state=self.scene_state,
            enforce_workspace_z_upper_bound=self.enforce_workspace_z_upper_bound,
            perception_bounds=perception_bounds)
        self.event('SCENE_GEOMETRY_FINISH',instances=len(scene.geometry.boxes),points=len(scene.cloud))
        self.event('SCENE_EXPORT_START')
        save_json(path/'planning_geometry.json',scene.metadata('over'))
        scene.export(path,'over')
        self.event('SCENE_EXPORT_FINISH')
        self.event('SCENE_BUILD_FINISH',instances=len(scene.geometry.boxes),points=len(scene.cloud))
        return scene

    def held(self):
        if getattr(self,'generalized',False) and getattr(self,'phase','HELD_TRANSPORT')=='FREE_APPROACH':
            return True
        g=self.robot.get_gripper('arm')
        if self.hold_min_gap_m is not None:
            return bool(self.robot._grip_cmd>0 and float(g['width_m'])>self.hold_min_gap_m)
        return float(g['effort'])>1 and float(g['width_m'])>.005

    def budget(self):
        if self.robot.terminated:
            raise RouteRejected('EXEC_BUDGET',source='environment_terminated')
        if time.time()>=self.deadline:
            raise RouteRejected('EXEC_BUDGET',source='wall_timeout')

    def task_completed(self):
        reason='TASK_SUCCEEDED_DURING_RECOVERY'
        self.result.update(status='task_complete',reason=reason)
        self.event('RECOVERY_FINISH',status='task_complete',reason=reason)
        self.save()
        return dict(status='task_complete',reason=reason)

    def bounds(self):
        c=self.robot.cfg.safety
        return np.array([c.workspace_x[0],c.workspace_y[0],c.workspace_z[0]]),np.array([
            c.workspace_x[1],c.workspace_y[1],c.workspace_z[1]])

    def verify_or_record(self, stage, operation):
        try:
            value=operation()
            return dict(status='passed',enforced=self.verification=='enforce',result=value)
        except RouteRejected as exc:
            if self.verification=='enforce':
                raise
            self.event('VERIFICATION_DIAGNOSTIC',stage=stage,reason=exc.reason,details=exc.details,enforced=False)
            return dict(status='diagnostic_only',reason=exc.reason,details=exc.details,enforced=False)
        except Exception as exc:
            if self.verification=='enforce':
                raise
            self.event('VERIFICATION_DIAGNOSTIC',stage=stage,reason='DIAGNOSTIC_ERROR',error_type=type(exc).__name__,enforced=False)
            return dict(status='diagnostic_only',reason='DIAGNOSTIC_ERROR',enforced=False)

    def retreat(self,rotation):
        current=self.robot.get_cartesian('arm')
        target_distance=THREE_MODE_RETREAT_M if self.planner=='three-mode' else .05
        approach=getattr(self,'phase','HELD_TRANSPORT')=='FREE_APPROACH'
        if approach:target_distance=.06
        motion=self.blocked_motion if self.blocked_motion is not None else self.robot.last_motion_report
        try:
            start=np.asarray(motion['start'],dtype=float)
            goal=np.asarray(motion['goal'],dtype=float)
        except (KeyError,TypeError,ValueError):
            raise RouteRejected('RETREAT_DIRECTION_UNAVAILABLE') from None
        if (start.shape!=(3,) or goal.shape!=(3,) or
                not np.isfinite(start).all() or not np.isfinite(goal).all()):
            raise RouteRejected('RETREAT_DIRECTION_UNAVAILABLE')
        to_start=start-current
        length=float(np.linalg.norm(to_start))
        target_distance=min(target_distance,length)
        direction=to_start/length if length>1e-9 else np.zeros(3)
        path=[current.copy()]
        for distance in np.arange(RETREAT_STEP_M,target_distance-1e-9,RETREAT_STEP_M):
            path.append(current+direction*distance)
        if target_distance>=.012 and np.linalg.norm(path[-1]-(current+direction*target_distance))>1e-9:
            path.append(current+direction*target_distance)
        for point in path:
            check_bounds(point,self.bounds(),enforce_z_upper_bound=self.enforce_workspace_z_upper_bound)
        self.result['retreat_motion']=dict(command_id=motion.get('command_id'),source=motion.get('source'),
            start=start.tolist(),goal=goal.tolist(),direction=direction.tolist())
        self.event('RETREAT_DIRECTION_SELECTED',**self.result['retreat_motion'])
        instance_mode=self.planner=='three-mode' and self.geometry=='instances-v2'
        if instance_mode:
            frames=None
            observation_path=self.out/'retreat_check'
            self.event('RETREAT_CHECK_OBSERVATION_SKIPPED',reason='no_three_mode_route_check')
        else:
            frames,observation_path=self.capture('retreat_check')
        save_json(observation_path/'retreat_plan.json',dict(policy='toward-command-start',
                  motion=self.result['retreat_motion'],points=path,distance_m=target_distance,
                  requested_distance_m=target_distance,executed=False))
        escape=(dict(status='NOT_PERFORMED',reason='three-mode has no route check')
                if self.planner=='three-mode' else
                self.verify_or_record('retreat',lambda:verify_retreat_escape(
                    path,frames,self.bounds(),
                    enforce_z_upper_bound=self.enforce_workspace_z_upper_bound)))
        self.result['retreat_validation']=escape
        self.event('RETREAT_START',distance_m=target_distance,requested_distance_m=target_distance)
        if target_distance<.012:
            self.result.update(retreat_planned_distance_m=target_distance,retreat_actual_distance_m=0.,
                               retreat_completed=False,retreat_reason='ALREADY_NEAR_START')
            self.event('RETREAT_FINISH',eef=current,distance_m=0.,reason='ALREADY_NEAR_START',
                       clearance_verified=False)
            return
        yield from self.execute(path[1:],rotation,retreat=True)
        actual_distance=float(np.linalg.norm(current-self.robot.get_cartesian('arm')))
        self.result['retreat_planned_distance_m']=target_distance
        self.result['retreat_actual_distance_m']=actual_distance
        minimum_progress=.06 if self.planner=='three-mode' else .015
        if approach:minimum_progress=.02
        minimum_progress=min(minimum_progress,max(0.,target_distance-.012))
        if actual_distance<minimum_progress:
            raise RouteRejected('NO_RETREAT_PROGRESS',actual_m=actual_distance,
                                requested_m=target_distance)
        self.event('RETREAT_FINISH',eef=self.robot.get_cartesian('arm'),distance_m=actual_distance)
        self.result['retreat_completed']=True

    def execute(self,points,rotation,retreat=False):
        refresh_index = getattr(self, '_refresh_index', 0)
        for goal in np.asarray(points):
            self.budget()
            start = self.robot.get_cartesian('arm')
            subgoals = sample_route([start, goal], spacing=.04)[1:]
            for subgoal in subgoals:
                self.budget()
                if not self.held():
                    raise RouteRejected('HOLD_LOST')
                before=self.robot.get_cartesian('arm')
                if (not (self.planner=='three-mode' and self.geometry=='instances-v2') and
                        np.linalg.norm(subgoal-before)<.012):
                    continue
                if not retreat and self.planner=='legacy' and self.verification=='enforce':
                    refresh_index += 1
                    frames, _ = self.capture(f'execution_refresh_{refresh_index:03d}')
                    verify_route([before, subgoal], frames, self._radius,
                                 self.bounds(), held_signature=self._signature,held_offset=self._held_offset)
                tick=self.robot.sim_steps
                command_rotation=None
                labels=dict(mode=None if retreat else getattr(self,'_active_mode',None),
                            attempt=None if retreat else getattr(self,'_active_attempt',None))
                self.event('CONTROL_MOVE_REQUEST',eef=before,goal=subgoal,retreat=retreat,rotation=command_rotation,**labels)
                yield dict(status='move_required',xyz=subgoal.tolist(),rotation=command_rotation,seconds=2.)
                if self.robot.sim_steps<=tick:
                    actual=self.robot.get_cartesian('arm')
                    if (self.planner=='three-mode' and self.geometry=='instances-v2' and
                            np.linalg.norm(subgoal-actual)<.012):
                        self.event('CONTROL_MOVE_FINISH',eef=actual,goal=subgoal,retreat=retreat,
                                   motion_status='already_at_target',
                                   residual_m=float(np.linalg.norm(subgoal-actual)),**labels)
                        continue
                    raise RouteRejected('MOVE_NOT_EXECUTED')
                report=self.robot.last_motion_report
                reported_goal=np.asarray(report.get('goal',[]),dtype=float)
                if reported_goal.shape!=(3,) or not np.allclose(reported_goal,subgoal,atol=1e-8):
                    raise RouteRejected('MOVE_REPORT_MISMATCH')
                actual=self.robot.get_cartesian('arm')
                measured=np.asarray(list(getattr(self.robot,'_collision_history',())))[-max(1,self.robot.sim_steps-tick):]
                if not measured.size:measured=np.asarray([actual])
                direction=subgoal-before
                denominator=float(direction@direction)
                parameter=np.clip((measured-before)@direction/max(denominator,1e-15),0,1)
                line_error=np.linalg.norm(measured-(before+parameter[:,None]*direction),axis=1)
                self.event('CONTROL_TRAJECTORY',start=before.tolist(),goal=subgoal.tolist(),
                           xyz=measured.tolist(),max_tcp_line_deviation_m=float(line_error.max()),**labels)
                self.event('CONTROL_MOVE_FINISH',eef=actual,goal=subgoal,retreat=retreat,
                           motion_status=report.get('status'),residual_m=report.get('residual'),**labels)
                self.budget()
                if not self.held():
                    raise RouteRejected('HOLD_LOST')
                if report.get('status')=='stalled':
                    raise RouteRejected('RECOVERY_STALLED')
                if np.linalg.norm(subgoal-actual) >= .012:
                    raise RouteRejected('NOT_CONVERGED')
        self._refresh_index = refresh_index

    def propose(self,mode,attempt,goal,feedback):
        if self.planner=='three-mode':
            return self.propose_three_mode(mode,attempt,goal,feedback)
        frames,path=self.capture(f'{mode}_{attempt}_observation')
        start=self.robot.get_cartesian('arm')
        images=[]
        for label,frame in zip(('TOP','AGENT'),frames):
            overlay(frame,start,goal).save(path/f'{label}_annotated.png')
            images.append(dict(name=f'{label}_GRID',path=str(path/f'{label}_annotated.png')))
        common=(f'You are correcting a blocked transport while HOLDING the object. Original target G '
                f'must remain {np.asarray(goal).tolist()}; current gripper S is {start.tolist()}. '
                'Keep the gripper closed; motion uses the native API default without a fixed rotation. Propose a different, collision-free '
                'detour with ample clearance for gripper and carried object. No release or arbitrary code. '
                'TOP is the overhead camera, AGENT the third-person camera. Images are unmodified '
                '512px coordinates with u to the RIGHT, v DOWN; normalized [0,1]. '
                f'Previous failures: {json.dumps(feedback)}. Return JSON only. ')
        if mode=='strategy':
            reply=self.worker.query(common+'Freely propose 1-4 relative XYZ displacements in world meters '
                'from the CURRENT S, not chained increments. Return {"strategy":"...","offsets":[[dx,dy,dz],...]}.',
                images,path/'proposal')
            offsets=np.asarray(reply.get('offsets'),float)
            if offsets.ndim!=2 or offsets.shape[1]!=3 or not 1<=len(offsets)<=4 or not np.isfinite(offsets).all():
                raise RouteRejected('INVALID_RELATIVE_ROUTE')
            return (start+offsets).tolist(),frames,path,[]
        top_reply=self.worker.query(common+'Mark 1 or 2 ordered waypoint centers in TOP only. '
            'These may be in free space, not object surfaces. Return {"strategy":"...",'
            '"waypoints_top":[{"id":"W1","u":0.0,"v":0.0}]}. W2 is optional.',images,path/'top_proposal')
        marked=normalized_points(top_reply,'waypoints_top')
        epipolar_image(frames[0],frames[1],marked,self.bounds(),start,goal).save(path/'AGENT_epipolar.png')
        height_images=[images[0],
                       dict(name='AGENT_EPIPOLAR_HEIGHTS',path=str(path/'AGENT_epipolar.png')),
                       *[dict(name=f'{label}_DEPTH_0.2_TO_2m',path=str(path/f'{label}_depth.png'))
                         for label in ('TOP','AGENT')]]
        top_context=json.dumps(top_reply)
        agent_reply=self.worker.query(common+f'TOP proposal: {top_context}. For EACH SAME spatial waypoint, '
            'choose its AGENT pixel on its colored epipolar line, using height ticks and visible clearance. '
            'Do not select separate object centroids. Background depth is NOT waypoint depth. '
            'Preserve count/IDs/order. Return {"waypoints_agent":[{"id":"W1","u":0.0,"v":0.0}]}.',
            height_images,path/'agent_proposal')
        points,diagnostics=paired_waypoints(frames[0],frames[1],top_reply,agent_reply,self.bounds(),
            strict=self.verification=='enforce',
            enforce_z_upper_bound=self.enforce_workspace_z_upper_bound)
        return points,frames,path,diagnostics

    def propose_three_mode(self,mode,attempt,goal,feedback):
        from .collision_three_mode import PlanningScene, world_waypoint_prompt
        with _planning_failure_stage('scene'):
            name=f'{mode}_{attempt}_observation'
            state=(int(self.robot.sim_steps),tuple(np.asarray(self.robot.get_cartesian('arm'),float)),
                   getattr(self.robot,'_grip_cmd',None))
            cached=self._planning_observation if self.geometry=='instances-v2' else None
            reused=cached is not None and cached['state']==state
            if reused:
                frames,scene=cached['frames'],cached['scene']
                path=self.out/name
                path.mkdir(parents=True,exist_ok=False)
                link_observation_artifacts(cached['path'],path,frames)
                source=os.path.relpath(cached['path'],path)
                save_json(path/'observation_source.json',dict(status='REUSED_SAME_STATE',
                    source_observation=source,sim_steps=state[0]))
                self.event('OBSERVATION_REUSED',name=name,source_observation=source,
                           mode=mode,attempt=attempt)
            else:
                frames,path=self.capture(name)
            start=self.robot.get_cartesian('arm')
            self.event('SCENE_BUILD_START',mode=mode,attempt=attempt,geometry_reused=reused)
            if not reused:
                scene=((self._captured_scene or self.instance_scene(frames,path,goal))
                       if self.geometry=='instances-v2' else
                       PlanningScene(frames,self.bounds(),self._signature,start,goal,
                                     table_z=float(getattr(self.robot.cfg,'table_z',0.)),
                                     enforce_workspace_z_upper_bound=self.enforce_workspace_z_upper_bound))
            metadata=scene.metadata(mode)
            save_json(path/'planning_geometry.json',metadata)
            if scene.height.size:
                np.save(path/'height_map.npy',scene.height)
            np.save(path/'observed_cloud.npy',scene.cloud)
            image=scene.photo(mode,0)
            image.save(path/'TOP_context.png')
            scene.photo(mode,1).save(path/'AGENT_context.png')
            request=scene.planning_request(mode,feedback)
            save_json(path/'planning_request.json',request)
            self.event('SCENE_BUILD_FINISH',mode=mode,attempt=attempt,geometry_reused=reused)
            if self.geometry=='instances-v2' and not reused:
                self._planning_observation=dict(state=state,frames=frames,scene=scene,path=path)
        self.event('PROMPT_BUILD_START',mode=mode,attempt=attempt)
        prompt=world_waypoint_prompt(request)
        self.event('PROMPT_BUILD_FINISH',mode=mode,attempt=attempt)
        self.event('AGENT_REQUEST_START',mode=mode,attempt=attempt)
        def worker_return(ok):
            timing_file=path/'proposal/timing.json'
            timing=json.loads(timing_file.read_text()) if timing_file.is_file() else {}
            self.event('AGENT_WORKER_RETURN',mode=mode,attempt=attempt,ok=ok,
                       worker_finished_monotonic_s=timing.get('finished_monotonic_s'))
        try:
            with _planning_failure_stage('service'):
                reply=self.worker.query(prompt,[],path/'proposal')
        except Exception:
            worker_return(False)
            self.event('AGENT_REQUEST_FAILED',mode=mode,attempt=attempt)
            raise
        worker_return(True)
        self.event('AGENT_RESPONSE_READY',mode=mode,attempt=attempt)
        self.event('POINT_VALIDATION_START',mode=mode,attempt=attempt)
        if self.geometry=='instances-v2':self.event('ROUTE_VALIDATION_START',mode=mode,attempt=attempt)
        try:
            with _planning_failure_stage('output_contract'):
                marked=scene.world_points(reply,mode)
            candidate_waypoints=[dict(id=name,xyz=p.tolist()) for name,p in marked]
            save_json(path/'candidate_points.json',dict(mode=mode,frame='world',units='m',marked=reply,
                      computed_points=[p.tolist() for _,p in marked]))
            with _planning_failure_stage('point_geometry',candidate_waypoints):
                points,checks=scene.validate(reply,mode)
                if self.geometry=='instances-v2':
                    save_json(path/'route_validation.json',scene.last_route_check)
                    self.event('ROUTE_VALIDATION_FINISH',mode=mode,attempt=attempt,
                               status=scene.last_route_check['status'].lower())
        except RouteRejected as exc:
            if self.geometry=='instances-v2':self.event('ROUTE_VALIDATION_FINISH',mode=mode,attempt=attempt,status='rejected',reason=exc.reason)
            self.event('POINT_VALIDATION_FINISH',mode=mode,attempt=attempt,status='rejected',reason=exc.reason)
            save_json(path/'point_validation.json',dict(status='rejected',reason=exc.reason,
                      details=exc.details,route_check='NOT_ENFORCED' if self.geometry=='instances-v2' else 'NOT_PERFORMED'))
            raise
        self.event('POINT_VALIDATION_FINISH',mode=mode,attempt=attempt,
                   status='not_enforced' if self.geometry=='instances-v2' else 'passed')
        for check in checks:
            if check['repair']['applied']:
                self.event('POINT_REPAIRED',mode=mode,attempt=attempt,id=check['id'],**check['repair'])
        try:
            draw=ImageDraw.Draw(image)
            pixels=[project(frames[0],p) for p in [start,*points,goal]]
            for a,b in zip(pixels[:-1],pixels[1:]):
                if a is not None and b is not None: draw.line([a,b],fill='yellow',width=2)
            for i,(p,check) in enumerate(zip(points,checks)):
                uv=project(frames[0],p)
                if uv is None: continue
                x,y=uv;draw.ellipse((x-4,y-4,x+4,y+4),fill='yellow')
                draw.text((x+5,y+5),f'W{i+1} z={p[2]:.2f}',fill='yellow')
                if check['repair']['applied']:
                    old=project(frames[0],check['requested_point'])
                    if old is not None:
                        draw.ellipse((old[0]-5,old[1]-5,old[0]+5,old[1]+5),outline='red',width=2)
                        draw.line([old,uv],fill='red',width=2)
            image.save(path/'TOP_context_route.png')
        except Exception as exc:
            if self.geometry!='instances-v2':
                raise
            self.event('ROUTE_OVERLAY_FAILED',mode=mode,attempt=attempt,
                       error_type=type(exc).__name__)
        save_json(path/'point_validation.json',dict(
                  status='NOT_ENFORCED' if self.geometry=='instances-v2' else 'passed',
                  points=points,checks=checks,
                  route_check='NOT_ENFORCED' if self.geometry=='instances-v2' else 'NOT_PERFORMED',whole_arm_check='NOT_PERFORMED'))
        return points,frames,path,checks

    def recover(self,goal,rotation,signature):
        if self._sequence is None:
            if self.used:
                return dict(status='failed',reason='RECOVERY_ALREADY_USED')
            self._sequence=self._recover(goal,rotation,signature)
        try:
            return next(self._sequence)
        except StopIteration as finished:
            self._sequence=None
            return finished.value
        except Exception as exc:
            self.result.update(status='failed',reason='SENSOR_OR_CONTROLLER_ERROR',error_type=type(exc).__name__)
            self.event('RECOVERY_FAILED',reason='SENSOR_OR_CONTROLLER_ERROR',error_type=type(exc).__name__)
            self.save()
            self._sequence=None
            return dict(status='failed',reason='SENSOR_OR_CONTROLLER_ERROR')

    def _recover(self,goal,rotation,signature):
        if self.used:
            return dict(status='failed',reason='RECOVERY_ALREADY_USED')
        self.used=True
        for key in ('foot','h'):
            value=float(signature.get(key,.07 if key=='foot' else .08))
            if not np.isfinite(value) or not .005<=value<=.5:
                return dict(status='failed',reason='INVALID_HELD_SIGNATURE')
        self._signature = signature
        self.result.update(status='running',goal=goal,signature=signature)
        self.save()
        self.event('RECOVERY_START',forced_recovery=self.trigger=='force-on-stall')
        goal=np.asarray(goal,float)
        rotation=None
        radius=max(.08,.5*math.sqrt(2*float(signature.get('foot',.07))**2+float(signature.get('h',.08))**2)+.04)
        self._radius = radius
        retreat_start=int(self.robot.sim_steps)
        retreat_eef=np.asarray(self.robot.get_cartesian('arm'),float).copy()
        retreat_error=None
        instance_mode=self.planner=='three-mode' and self.geometry=='instances-v2'
        try:
            if not self.held():
                raise RouteRejected('HOLD_UNCONFIRMED')
            if instance_mode:
                self.capture('collision_stop',build_scene=False)
            else:
                self.capture('collision_stop')
            yield from self.retreat(rotation)
        except RouteRejected as exc:
            if exc.reason=='TASK_SUCCEEDED_DURING_RECOVERY':
                return self.task_completed()
            retreat_error=dict(reason=exc.reason,details=exc.details)
            if not self.staged:
                self.result.update(status='failed',**retreat_error)
                self.event('RECOVERY_FAILED',**retreat_error)
                self.save()
                return dict(status='failed',**retreat_error)
        if self.staged:
            retreat=dict(completed=bool(self.result.get('retreat_completed',False)),
                reason=(retreat_error['reason'] if retreat_error else self.result.get('retreat_reason','RETREAT_COMPLETED')),
                planned_distance_m=self.result.get('retreat_planned_distance_m'),
                actual_distance_m=float(np.linalg.norm(np.asarray(self.robot.get_cartesian('arm'))-retreat_eef)),
                physical_steps=int(self.robot.sim_steps)-retreat_start)
            self.result.update(status='retreat_finished',retreat=retreat)
            self.save()
            yield dict(status='retreat_finished',retreat=retreat)
        try:
            if instance_mode and signature.get('payload_mode')=='NEAR_EEF':
                from .collision_sensor_rig import tool_pose
                from .collision_scene_3d import bind_nearest_payload
                frames,path=self.capture('after_retreat',build_scene=False)
                initial_scene=self.instance_scene(frames,path,goal)
                selected=bind_nearest_payload(initial_scene.geometry,self.scene_state.payload,
                                              tool_pose(self.robot))
                self.scene_state.previous_boxes.clear()
                self.scene_state.previous_clouds.clear()
                self._captured_scene=self._planning_observation=None
                self.result['payload_selection']=selected
                self.event('PAYLOAD_NEAR_EEF_SELECTION',**selected)
                self.save()
            elif not instance_mode:
                fresh,_=self.capture('after_retreat')
                if self.planner=='legacy' and self.transport_snapshot is not None:
                    old_frames,old_eef=self.transport_snapshot
                    tracked=self.verify_or_record('held_tracking',lambda:tracked_held_offset(
                        old_frames,old_eef,fresh,self.robot.get_cartesian('arm'),signature))
                    if tracked['status']=='passed':
                        self._held_offset=tracked['result']
        except RouteRejected as exc:
            if exc.reason=='TASK_SUCCEEDED_DURING_RECOVERY':
                return self.task_completed()
            self.result.update(status='failed',reason=exc.reason,details=exc.details)
            self.event('RECOVERY_FAILED',reason=exc.reason,details=exc.details)
            self.save()
            return dict(status='failed',reason=exc.reason)
        feedback=[]
        modes=(([self.test_mode] if self.test_mode else ['over','left','right']) if self.planner=='three-mode' else
               ['strategy','waypoint'] if self.start_mode=='strategy' else ['waypoint'])
        for mode in modes:
            for candidate in range(1,2 if self.planner=='three-mode' else 4):
                attempt=modes.index(mode)+1 if self.planner=='three-mode' else candidate
                record=dict(mode=mode,attempt=attempt,executed=False)
                self.result['attempts'].append(record)
                failure_stage='unknown'
                try:
                    points,frames,path,diagnostics=self.propose(mode,attempt,goal,feedback)
                    route=[self.robot.get_cartesian('arm').tolist(),*points,goal.tolist()]
                    record.update(points=points,geometry=diagnostics)
                    record['validation']=(dict(status='GEOMETRY_NOT_ENFORCED' if self.geometry=='instances-v2' else 'POINTS_PASSED',route_check='NOT_ENFORCED' if self.geometry=='instances-v2' else 'NOT_PERFORMED',checks=diagnostics)
                        if self.planner=='three-mode' else
                        self.verify_or_record('route',lambda:verify_route(
                            route,frames,radius,self.bounds(),held_signature=signature,
                            held_offset=self._held_offset,
                            enforce_z_upper_bound=self.enforce_workspace_z_upper_bound)))
                    for label,frame in zip(('TOP','AGENT'),frames):
                        try:
                            overlay(frame,route[0],goal,points).save(path/f'{label}_route.png')
                        except Exception as exc:
                            if self.geometry!='instances-v2':
                                raise
                            self.event('ROUTE_OVERLAY_FAILED',mode=mode,attempt=attempt,
                                       camera=label,error_type=type(exc).__name__)
                    record['executed']=True
                    self._active_mode,self._active_attempt=mode,attempt
                    self.event('ROUTE_EXEC_START',mode=mode,attempt=attempt,points=points,start=route[0],goal=goal)
                    failure_stage='execution'
                    yield from self.execute([*points,goal],rotation)
                    residual=float(np.linalg.norm(self.robot.get_cartesian('arm')-goal))
                    if not self.held() or residual>=.012:
                        raise RouteRejected('TARGET_NOT_REACHED_HELD')
                    record['status']='recovered'
                    self.result.update(status='recovered',recovered_by=mode,residual=residual)
                    self.event('RECOVERY_FINISH',status='recovered')
                    self.save()
                    return dict(status='recovered',residual=residual)
                except RouteRejected as exc:
                    if exc.reason=='TASK_SUCCEEDED_DURING_RECOVERY':
                        record.update(status='task_complete',reason=exc.reason)
                        return self.task_completed()
                    record.update(status='rejected',reason=exc.reason,details=exc.details)
                    failure=dict(mode=mode,attempt=attempt,reason=exc.reason,details=exc.details)
                    if self.planner=='three-mode':
                        previous_waypoints=(
                            [dict(id=f'W{i+1}',xyz=p) for i,p in enumerate(record['points'])]
                            if 'points' in record else getattr(exc,'previous_waypoints_world',None))
                        failure.update(stage=getattr(exc,'planning_stage',failure_stage),
                            execution_started=record['executed'],
                            previous_waypoints_world=previous_waypoints)
                        record['failure_stage']=failure['stage']
                    feedback.append(failure)
                    self.event('ROUTE_REJECTED',**feedback[-1])
                    self.save()
                    if exc.reason in ('HOLD_LOST','EXEC_BUDGET'):
                        self.result.update(status='failed',reason=exc.reason)
                        self.save()
                        return dict(status='failed',reason=exc.reason)
        return self.terminal_fallback()

    def terminal_fallback(self):
        self.result['vla_triggered']=True
        self.save()
        try:
            result=self.vla_takeover()
            self.result.update(status='vla_taken_over',recovered_by='pi05',vla=result)
        except Exception as exc:
            self.result.update(status='failed',reason='VLA_TAKEOVER_FAILED',error_type=type(exc).__name__)
        self.save()
        return dict(status=self.result['status'],reason=self.result.get('reason'))

    def vla_takeover(self):
        raise NotImplementedError('use the shared-budget BridgeDetour VLA adapter')
