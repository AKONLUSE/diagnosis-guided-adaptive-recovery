




from __future__ import annotations

from collections import deque
from contextlib import contextmanager
from datetime import datetime
import json
from pathlib import Path
import shutil
import subprocess
import time
from zoneinfo import ZoneInfo

import numpy as np
from PIL import Image, ImageDraw, ImageFont

TIMEZONE = ZoneInfo('Asia/Shanghai')
WINDOW_STEPS = 5
MIN_PROGRESS_M = .006
MIN_RESIDUAL_M = .03
SHORT_WINDOW_STEPS = 2
SHORT_MIN_STEP_PROGRESS_M = .001
SHORT_ENABLED = True


def detector_config():
    return dict(window_steps=WINDOW_STEPS,min_progress_m=MIN_PROGRESS_M,
                min_residual_m=MIN_RESIDUAL_M,axes='XYZ',short_enabled=SHORT_ENABLED,
                short_window_steps=SHORT_WINDOW_STEPS,
                short_min_step_progress_m=SHORT_MIN_STEP_PROGRESS_M)


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def read_rows(path):
    path = Path(path)
    return [json.loads(s) for s in path.read_text().splitlines() if s.strip()] if path.is_file() else []


def clock_fields(step, sim_time):
    return dict(wall_time_s=time.time(), monotonic_s=time.monotonic(),
                timestamp=datetime.now(TIMEZONE).isoformat(), sim_steps=int(step),
                sim_time_s=float(sim_time))


class DiagnosticStop(Exception):
    
    def __init__(self, status):
        super().__init__(status)
        self.status = status


class XYZStallMonitor:
    
    def __init__(self, start, goal, *, short_enabled=SHORT_ENABLED,
                 min_progress_m=MIN_PROGRESS_M,
                 short_min_step_progress_m=SHORT_MIN_STEP_PROGRESS_M):
        self.start = np.asarray(start, float).copy()
        self.goal = np.asarray(goal, float).copy()
        delta = self.goal - self.start
        length = float(np.linalg.norm(delta))
        self.direction = delta / length if length > 1e-5 else None
        self.history = deque([self.start.copy()], maxlen=WINDOW_STEPS + 1)
        self.latched = False
        self.enabled = True
        self.short_enabled = bool(short_enabled)
        self.short_streak = 0
        self.min_progress_m = float(min_progress_m)
        self.short_min_step_progress_m = float(short_min_step_progress_m)

    def observe(self, position):
        point = np.asarray(position, float)
        residual = float(np.linalg.norm(self.goal - point))
        result = dict(monitored=self.direction is not None and self.enabled, residual_m=residual,
                      window_progress_m=None,step_progress_m=None,short_streak=0,
                      long_stalled=False,short_stalled=False,trigger_branches=[],
                      stalled=False, alarm=False)
        if self.direction is None or not self.enabled:
            return result
        step_progress = float(np.dot(point-self.history[-1],self.direction))
        far = residual > MIN_RESIDUAL_M
        self.short_streak = (self.short_streak+1 if self.short_enabled and far and
                             step_progress < self.short_min_step_progress_m else 0)
        self.history.append(point.copy())
        progress = (float(np.dot(self.history[-1]-self.history[0],self.direction))
                    if len(self.history)==WINDOW_STEPS+1 else None)
        long_stalled = progress is not None and progress < self.min_progress_m and far
        short_stalled = self.short_enabled and self.short_streak >= SHORT_WINDOW_STEPS and far
        stalled = bool(long_stalled or short_stalled)
        alarm = bool(stalled and not self.latched)
        branches = (['long_window'] if long_stalled else [])+(['short_window'] if short_stalled else [])
        result.update(window_progress_m=progress,step_progress_m=step_progress,
                      short_streak=self.short_streak,long_stalled=bool(long_stalled),
                      short_stalled=bool(short_stalled),trigger_branches=branches if alarm else [],
                      stalled=stalled,alarm=alarm)
        self.latched = bool(stalled)
        return result


class DirectionOnlyMonitor:
    
    def __init__(self,start,goal):
        delta=np.asarray(goal,float)-np.asarray(start,float)
        length=float(np.linalg.norm(delta))
        self.goal=np.asarray(goal,float)
        self.direction=delta/length if length>1e-5 else None
        self.enabled=True;self.short_enabled=False

    def observe(self,point):
        return dict(monitored=False,residual_m=float(np.linalg.norm(self.goal-point)),
            window_progress_m=None,step_progress_m=None,short_streak=0,
            long_stalled=False,short_stalled=False,trigger_branches=[],stalled=False,alarm=False)


class MP4Stream:
    def __init__(self, path, width, height, fps):
        self.path = Path(path)
        self.width, self.height = width, height
        self.frames = 0
        self.log = self.path.with_suffix('.encoder.log').open('w')
        self.process = subprocess.Popen([
            shutil.which('ffmpeg') or 'ffmpeg', '-nostdin', '-hide_banner', '-loglevel', 'error',
            '-n', '-f', 'rawvideo', '-pixel_format', 'rgb24', '-video_size', f'{width}x{height}',
            '-framerate', str(fps), '-i', 'pipe:0', '-an', '-c:v', 'libx264',
            '-threads', '1', '-preset', 'ultrafast', '-crf', '22', '-pix_fmt', 'yuv420p',
            '-movflags', '+faststart', str(self.path)], stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL, stderr=self.log)

    def write(self, frame):
        image = np.asarray(frame, dtype=np.uint8)
        if image.shape != (self.height, self.width, 3):
            raise ValueError(f'video frame shape {image.shape}')
        self.process.stdin.write(image.tobytes())
        self.frames += 1

    def close(self):
        self.process.stdin.close()
        code = self.process.wait(timeout=60)
        self.log.close()
        if code:
            raise RuntimeError(f'video encoder exited {code}: {self.path.name}')
        probe = subprocess.run([
            'ffprobe', '-v', 'error', '-count_frames', '-select_streams', 'v:0',
            '-show_entries', 'stream=width,height,nb_read_frames', '-of', 'json', str(self.path)],
            capture_output=True, text=True, check=True, timeout=60)
        stream = json.loads(probe.stdout)['streams'][0]
        if int(stream['nb_read_frames']) != self.frames:
            raise ValueError('VIDEO_FRAME_COUNT_MISMATCH')
        subprocess.run(['ffmpeg', '-v', 'error', '-xerror', '-i', str(self.path), '-threads', '1',
                        '-f', 'null', '-'], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                       check=True, timeout=60)
        return dict(path=self.path.name, frames=self.frames, width=stream['width'],
                    height=stream['height'], readable=True)


class DualViewRecorder:
    
    def __init__(self, robot, out, injected):
        self.robot, self.out = robot, Path(out)
        self.raw = self.marked = None
        self.injected = injected
        self.index = (self.out / 'video_frames.jsonl').open('w')
        try:
            self.font = ImageFont.truetype('DejaVuSans.ttf', 16)
        except OSError:
            self.font = ImageFont.load_default()
        self.fps = float(robot.env.env.control_freq)
        self.last_step = None
        self.first_step = None
        self.previous_frame = None
        self.started_monotonic = time.monotonic()
        self.source_thumbnails = []

    def capture(self, row, state):
        from collision_guardian.vendor.encore.tools.collision_video_quality import capture_pair,validate_frame_timing
        frame, thumbnail, content = capture_pair(self.robot)
        self.previous_frame=validate_frame_timing(self.previous_frame,row,content,self.fps)
        if self.first_step is None:self.first_step=row['sim_steps']
        self.source_thumbnails.append(thumbnail)
        h, w = frame.shape[:2]
        if self.raw is None:
            self.raw = MP4Stream(self.out / 'raw_dual.mp4', w, h, self.fps)
            if self.injected:
                self.marked = MP4Stream(self.out / 'annotated_dual.mp4', w, h + 88, self.fps)
        self.raw.write(frame)
        
        if self.raw.frames == 1 or row['sim_steps'] % 5 == 0:
            pending = self.out / 'live_frame.pending'
            Image.fromarray(frame).save(pending, format='JPEG', quality=82)
            pending.replace(self.out / 'live_frame.jpg')
            from collision_guardian.common import write_json as write_live_json
            write_live_json(self.out / 'live_frame.json', dict(
                native_step=row['sim_steps'], sim_time_s=row['sim_time_s'],
                wall_time_s=row['wall_time_s']))
        if self.marked is not None:
            marked = Image.new('RGB', (w, h + 88), '#171b23')
            marked.paste(Image.fromarray(frame), (0, 88))
            draw = ImageDraw.Draw(marked)
            draw.text((10, 5), f"step={row['sim_steps']} sim={row['sim_time_s']:.3f}s "
                      f"wall={row['monotonic_s']-self.started_monotonic:.2f}s "
                      f"cmd={row.get('command_id')}/{row.get('command_step')} "
                      f"{state.get('status', 'RUNNING')}", font=self.font, fill='white')
            draw.text((10, 31), f"INSERT={state.get('insertion_step', '-')}  "
                      f"CONTACT_GT={state.get('first_contact_step', '-')}  "
                      f"XYZ_ALARM={state.get('xyz_alarm_step', '-')}  "
                      f"GMO_ALARM={state.get('gmo_alarm_step', '-')}  STOP={state.get('stop_step', '-')}",
                      font=self.font, fill='#ffcb69')
            draw.text((10, 59), f"{state.get('gmo_version','GMO')} active={state.get('gmo_active',False)} "
                      f"enabled={state.get('gmo_enabled',True)} observe_only={state.get('observe_only',False)} "
                      ' | LEFT=agentview RIGHT=top',font=self.font,fill='#89ccff')
            self.marked.write(np.asarray(marked))
        index = dict(frame=self.raw.frames - 1, **{k: row[k] for k in
                     ('sim_steps', 'sim_time_s', 'wall_time_s', 'monotonic_s')}, **state, camera_content=content)
        self.index.write(json.dumps(index) + '\n')
        self.index.flush()
        self.last_step = row['sim_steps']

    def close(self, final_step):
        self.index.close()
        if self.raw is None:
            raise ValueError('VIDEO_MISSING')
        results, errors = [], []
        for writer in (self.raw, self.marked):
            if writer is None:
                continue
            try:
                results.append(writer.close())
            except Exception as exc:
                errors.append(f'{type(exc).__name__}: {exc}')
        if self.last_step != final_step:
            errors.append('FINAL_STEP_NOT_RECORDED')
        result = dict(status='PASS' if not errors else 'ARTIFACT_FAILED',
                      videos=results, errors=errors, last_frame_step=self.last_step,
                      final_sim_steps=final_step, control_fps=self.fps)
        from collision_guardian.vendor.encore.tools.collision_video_quality import QUALITY_SCHEMA, verify_encoded_content
        source=np.asarray(self.source_thumbnails,np.uint8)
        np.savez_compressed(self.out/'video_source_thumbnails.npz',rgb=source)
        content_results=[]
        for item in results:
            try:
                content_results.append(verify_encoded_content(self.out/item['path'],source,
                    header_height=88 if item['path']=='annotated_dual.mp4' else 0))
            except Exception as exc:
                errors.append('VIDEO_CONTENT:'+str(exc))
        if any(value['status']!='PASS' for value in content_results):
            errors.append('VIDEO_CONTENT_MISMATCH')
        result['content_validation']=dict(schema=QUALITY_SCHEMA,source_frames_checked=len(source),
            repeatability_passed=True,distinct_views_passed=True,encoded_videos=content_results,
            contiguous_control_steps=True,first_step=self.first_step,last_step=self.last_step,
            expected_frames=self.last_step-self.first_step+1)
        result['status']='PASS' if not errors else 'ARTIFACT_FAILED'
        write_json(self.out / 'video_validation.json', result)
        return result


class DetectionRuntime:
    
    def detector_config(self):
        if getattr(self,'detector','xyz-v1').startswith('gmo-'):
            return dict(version=self.detector,gain_s_inv=20.,sample_hz=500.,
                        persistence_s=.01,release_s=.05,calibration=self.gmo_calibration)
        if getattr(self,'compare_detectors',False):
            return dict(version='xyz-v1',window_steps=5,min_progress_m=.005,
                        min_residual_m=.03,short_enabled=False)
        return detector_config()

    def on_command_end(self, context, status):
        pass

    def __init__(self, robot, out, *, injected=False, scenario=None, deadline=None,
                 detector='xyz-v1',gmo_calibration=None,gmo_raw=False,
                 observe_only=False,compare_detectors=False,private_candidate=False):
        from collision_guardian.vendor.encore.tools.floating_board_scenarios import PrivateEvidence, FloatingBoardInjector
        if detector not in ('xyz-v1','gmo-v1','gmo-v2'):raise ValueError('invalid collision detector')
        if compare_detectors and not observe_only:
            raise ValueError('dual-detector comparison requires observe-only mode')
        self.xyz_detection_step=None;self.gmo_detection_step=None
        self.detector,self.gmo_calibration=detector,str(gmo_calibration) if gmo_calibration else None
        self.observe_only,self.compare_detectors=observe_only,compare_detectors
        self.private_candidate=bool(private_candidate)
        if self.private_candidate and not (injected and observe_only):
            raise ValueError('private candidates require uninterrupted injected certification')
        self.gmo=None;self.private_micro=None;self.gmo_alarm_count=0;self.private_contact_tap=None
        robot._collision_detector=detector
        self.robot, self.out = robot, Path(out)
        self.injected = injected
        self.deadline = deadline
        self.current = None
        self.command_id = 0
        self.stop_status = None
        self.detection_step = None
        self.alarms = []
        self.events = (self.out / 'events.jsonl').open('w')
        self.commands = (self.out / 'commands.jsonl').open('w')
        self.trace = (self.out / 'detection_steps.jsonl').open('w')
        self.private = PrivateEvidence(robot, self.out, record_states=not injected)
        if injected and scenario.get('schema') == 'bridge-exploratory-halfway-v1':
            from collision_guardian.vendor.bridge_halfway import HalfwayInjector
            self.injector = HalfwayInjector(robot, out, scenario, self.event)
        else:
            self.injector = (FloatingBoardInjector(robot,out,scenario,self.event,private_candidate=private_candidate)
                             if injected else None)
        self.recorder = DualViewRecorder(robot, self.out, injected)
        self.event('EPISODE_OBSERVATION_START', injected=injected,
                   detector=self.detector_config(),
                   services=dict(ds=False, vla=False, recovery=False))
        self.record_step(initial=True)
        self.install()
        if detector.startswith('gmo-') or compare_detectors or gmo_raw:
            from collision_guardian.vendor.encore.tools.guardian_gmo_stream import GMOStream
            from collision_guardian.vendor.encore.tools.guardian_gmo_audit import MicroContactAudit
            self.private_micro=MicroContactAudit(robot,self.out)
            self.gmo=GMOStream(robot,self.out,calibration=gmo_calibration,raw_only=gmo_raw,
                enabled=self.detection_enabled,
                context=lambda:None if self.current is None else self.current['context'],
                private_callback=self.private_micro.observe,
                expected_version=detector if detector.startswith('gmo-') and not gmo_raw else None)
        if (self.injected and scenario and scenario.get('sampling_policy',{}).get('mode')=='task-preserving-v3'
                and self.private_micro is None):
            from collision_guardian.vendor.encore.tools.task_preserving_rrt import PrivateContactTap
            self.private_contact_tap=PrivateContactTap(robot,self.out)

    def clock(self):
        return clock_fields(self.robot.sim_steps, self.robot.env.env.sim.data.time)

    def event(self, event, **fields):
        row = dict(event=event, **self.clock(), **fields)
        self.events.write(json.dumps(row) + '\n')
        self.events.flush()
        return row

    def motion_monitor(self, start, goal):
        if self.compare_detectors:return XYZStallMonitor(start,goal,short_enabled=False,min_progress_m=.005)
        if self.detector.startswith('gmo-'):return DirectionOnlyMonitor(start,goal)
        return XYZStallMonitor(start, goal)

    def detection_enabled(self):
        return True

    @contextmanager
    def motion(self, goal, rotation, seconds, arm, source):
        if self.current is not None:
            
            yield
            return
        self.command_id += 1
        start = np.asarray(self.robot.get_cartesian(arm), float)
        goal = np.asarray(goal, float)
        monitor = self.motion_monitor(start, goal)
        context = dict(command_id=self.command_id, source=source, start=start.tolist(),
                       goal=goal.tolist(), rotation=None if rotation is None else np.asarray(rotation).tolist(),
                       seconds=float(seconds), gripper_command=float(self.robot._grip_cmd),
                       short_enabled=monitor.short_enabled,
                       detection_enabled=monitor.enabled,
                       translation=monitor.direction is not None, step_start=self.robot.sim_steps,
                       direction=None if monitor.direction is None else monitor.direction.tolist())
        self.current = dict(context=context, monitor=monitor, offset=0)
        self.event('COMMAND_START', **context)
        end_status = 'COMPLETE'
        try:
            yield
        except DiagnosticStop as exc:
            end_status = exc.status
            raise
        except BaseException:
            end_status = 'ERROR'
            raise
        finally:
            end = dict(**context, step_end=self.robot.sim_steps, status=end_status,
                       actual_end=self.robot.get_cartesian(arm).tolist(),
                       native_motion_report=dict(getattr(self.robot,'last_motion_report',{})), **self.clock())
            self.commands.write(json.dumps(end) + '\n')
            self.commands.flush()
            self.event('COMMAND_END', command_id=self.command_id, status=end_status)
            try:
                self.on_command_end(context, end_status)
            finally:
                self.current = None

    def install(self):
        robot = self.robot
        
        cartesian, pose = robot.move_cartesian, robot.move_pose
        def move(arm, xyz, seconds=2.0, **kwargs):
            
            kwargs.pop('stall_monitor', None)
            with self.motion(xyz, None, seconds, arm, 'move'):
                return cartesian(arm, xyz, seconds=seconds, **kwargs)
        def move_pose(arm, xyz, rotation=None, seconds=3.0, **kwargs):
            kwargs.pop('stall_monitor', None)
            with self.motion(xyz, rotation, seconds, arm, 'move_pose'):
                return pose(arm, xyz, rotation=rotation, seconds=seconds, **kwargs)
        robot.move_cartesian, robot.move_pose = move, move_pose
        original_step = robot._step_env
        def step(delta_pos, delta_rot=None):
            if self.stop_status:
                raise DiagnosticStop(self.stop_status)
            if self.deadline is not None and time.time() > self.deadline:
                self.stop_status = 'WALL_TIMEOUT'
                self.event('WALL_TIMEOUT')
                raise DiagnosticStop(self.stop_status)
            if robot.terminated:
                return original_step(delta_pos, delta_rot)
            before = robot.sim_steps
            if self.injector is not None:
                self.injector.before_step(self.current)
            
            robot._injection_native_action = np.r_[
                np.clip(np.asarray(delta_pos, float), -1, 1),
                np.zeros(3) if delta_rot is None else np.clip(np.asarray(delta_rot, float), -1, 1),
                float(robot._grip_cmd)].tolist()
            result = original_step(delta_pos, delta_rot)
            if robot.sim_steps > before:
                self.record_step()
            return result
        robot._step_env = step

    def move_path(self, arm, points, rotation=None, seconds=4.0):
        




        if hasattr(self.robot, 'move_path'):
            
            return self.robot.move_path(arm, points, rotation=rotation, seconds=seconds)
        points = list(points)
        if not points:
            raise ValueError('move_path requires at least one point')
        rotations = None if rotation is None else np.asarray(rotation, float)
        for i, point in enumerate(points):
            r = None if rotations is None else (rotations if rotations.ndim == 2 else rotations[i])
            if r is None:
                self.robot.move_cartesian(arm, point, seconds=seconds / len(points))
            else:
                self.robot.move_pose(arm, point, rotation=r, seconds=seconds / len(points))

    def record_step(self, initial=False):
        point = np.asarray(self.robot.get_cartesian('arm'), float)
        c = self.current
        row = dict(**self.clock(), eef=point.tolist(), command_id=None,
                   command_step=None, goal=None, direction=None, monitored=False)
        if c is not None:
            c['offset'] += 1
            ctx = c['context']
            row.update(command_id=ctx['command_id'], command_step=c['offset'],
                       goal=ctx['goal'], direction=ctx['direction'],
                       **c['monitor'].observe(point))
        if row.get('alarm'):
            event = self.event('STALL_DETECTED', command_id=row['command_id'],
                               command_step=row['command_step'], goal=row['goal'],
                               eef=row['eef'], residual_m=row['residual_m'],
                               window_progress_m=row['window_progress_m'],
                               step_progress_m=row['step_progress_m'],short_streak=row['short_streak'],
                               trigger_branches=row['trigger_branches'])
            self.xyz_detection_step=self.robot.sim_steps
            self.alarms.append(event)
            self.detection_step = self.robot.sim_steps
            self.on_alarm(event,row)
        if self.gmo is not None:
            for alert in self.gmo.pop():
                self.gmo_alarm_count+=1
                self.gmo_detection_step=self.robot.sim_steps
                event=self.event('GMO_ALARM',**alert,stop_boundary_time_s=row['sim_time_s'],
                                 intervention_enabled=not self.observe_only and self.detector.startswith('gmo-'))
                if self.detector.startswith('gmo-'):
                    self.alarms.append(event)
                    self.detection_step=self.robot.sim_steps
                    if not self.observe_only:self.on_alarm(event,row)
        
        audit = self.private.observe(row)
        state = dict(status=self.stop_status or 'RUNNING',xyz_alarm_step=self.xyz_detection_step,
                     gmo_alarm_step=self.gmo_detection_step,
                     gmo_version=None if self.gmo is None else self.gmo.version,
                     gmo_active=bool(self.gmo is not None and self.gmo.alarm is not None and self.gmo.alarm.latched),
                     gmo_enabled=bool(self.gmo is not None and self.detection_enabled()),observe_only=self.observe_only)
        state.update(self.video_annotation())
        if self.injector is not None:
            if audit['moving_board_contacts'] and self.injector.placed and self.injector.first_contact_step is None:
                self.injector.first_contact_step = self.robot.sim_steps
                self.event('FIRST_CONTACT', contacts=audit['moving_board_contacts'])
            state.update(insertion_step=self.injector.insertion_step,
                         first_contact_step=self.injector.first_contact_step)
        if self.detection_step is not None:
            state['detection_step'] = self.detection_step
        if self.stop_status:
            state['stop_step'] = self.robot.sim_steps
        self.trace.write(json.dumps(row) + '\n')
        self.trace.flush()
        self.recorder.capture(row, state)
        self.after_recorded_step(row)
        if self.stop_status:
            raise DiagnosticStop(self.stop_status)

    def on_alarm(self,event,row):
        if self.injected and not self.observe_only:
            self.stop_status = 'DETECTED_STOP'
            self.event('DETECTED_STOP', command_id=row['command_id'])

    def video_annotation(self):
        if self.private_candidate:
            return dict(status='PRIVATE_ORIGINAL_PROGRAM_NO_INTERRUPT')
        if self.injector is not None and getattr(self.injector,'strict',False):
            return dict(status='ORIGINAL_PROGRAM_NO_INTERRUPT')
        return {}

    def after_recorded_step(self,row):
        pass

    def finish(self):
        if (self.injector is not None and not self.stop_status and
                getattr(self.injector, 'status', None) == 'ARMED'):
            
            
            self.stop_status = 'REFERENCE_DIVERGED'
            self.injector.status = 'REFERENCE_DIVERGED'
            self.event('REFERENCE_DIVERGED', reason='PROGRAM_ENDED_BEFORE_REFERENCE_ACTIVATION')
        self.event('EPISODE_OBSERVATION_END', status=self.stop_status or 'PROGRAM_ENDED',
                   alarm_count=len(self.alarms))
        if self.private_contact_tap is not None:self.private_contact_tap.close()
        gmo_result=self.gmo.close() if self.gmo is not None else None
        if self.private_micro is not None:self.private_micro.close()
        self.private.close()
        video = self.recorder.close(self.robot.sim_steps)
        result = dict(status=self.stop_status or 'PROGRAM_ENDED', alarm_count=len(self.alarms),
                      detector=self.detector_config(),
                      observe_only=self.observe_only,private_candidate=self.private_candidate,
                      gmo=gmo_result,gmo_alarm_count=self.gmo_alarm_count,
                      alarms=self.alarms, final_step=self.robot.sim_steps,
                      video_status=video['status'], no_post_stop_physics=(None if self.observe_only else
                          self.detection_step is None or not self.injected or self.robot.sim_steps == self.detection_step),
                      injection=self.injector.summary() if self.injector is not None else None,
                      services_called=dict(ds=0, recovery=0, retreat=0, vla=0))
        write_json(self.out / 'diagnostic_summary.json', result)
        self.events.close()
        self.commands.close()
        self.trace.close()
        return result
