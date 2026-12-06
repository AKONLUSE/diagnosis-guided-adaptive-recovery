






from __future__ import annotations
import base64
from contextlib import contextmanager
from functools import wraps
import io
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace as NS
import numpy as np

ROOT = Path(__file__).resolve().parent


def enabled():
    return os.environ.get('PYRUA_RECOVERY_AGENT') == '1'


def package_path():
    path = str(ROOT/'runtime')
    if path not in sys.path:
        sys.path.insert(0, path)


def pack(arrays):
    b = io.BytesIO()
    np.savez_compressed(b, **{str(i): a for i, a in enumerate(arrays)})
    return base64.b64encode(b.getvalue()).decode()


def unpack(value):
    with np.load(io.BytesIO(base64.b64decode(value)), allow_pickle=False) as z:
        return [z[str(i)].copy() for i in range(len(z.files))]


def frame_arrays(frame):
    return [frame.rgb, frame.depth, frame.intrinsics, frame.t_base_cam]


class PublicFrame:
    def __init__(self, arrays):
        self.rgb, self.depth, self.intrinsics, self.t_base_cam = arrays

    def deproject(self, u, v):
        d = float(self.depth[v, u])
        if not np.isfinite(d) or d <= 0:
            return None
        ray = np.linalg.solve(self.intrinsics, [u, v, 1.])*d
        return (self.t_base_cam@np.r_[ray, 1.])[:3]


def attach_worker(facade, robot, out, deadline):
    
    package_path()
    from recovery_agent.server import Coordinator
    from recovery_agent.errors import AgentPhysicalStop
    from recovery_agent.skill_runtime import json_record

    class NativeCoordinator(Coordinator):
        def unavailable(self):
            if getattr(robot,'_terminal_native_stop',None):return robot._terminal_native_stop
            reason = super().unavailable()
            if reason is None and self.owner == 'BRIDGE' and self.horizon-int(robot.sim_steps) < 230:
                return 'INSUFFICIENT_AGENT_BUDGET'
            return reason

        def enter(self):
            if self.owner == 'BRIDGE':
                if facade.command is not None:
                    raise ValueError('old program/recovery transaction is still active')
                reason = self.unavailable()
                if reason:
                    raise AgentPhysicalStop(reason)
                
                
                from collision_guardian.env_server import close_avoidance_worker
                observer=getattr(robot,'_rgbd_payload_observer',None)
                if observer is not None:
                    
                    
                    observer.before_action=lambda *a,**kw:None
                close_avoidance_worker(robot)
                robot._recovery_agent_owner = 'AGENT'
            return super().enter()

    coordinator = NativeCoordinator(robot, robot.cfg.libero.horizon, Path(out)/'recovery_agent', deadline)
    robot._terminal_agent = coordinator
    robot.cameras = ('cam_high','cam_arm_wrist')
    from terminal_context import NativeHistory
    history=NativeHistory(robot,coordinator.folder/'native_history')
    reference_step=history.reference_step
    original_step = robot._step_env
    grip_closed = robot._grip_cmd > 0
    grip_epoch = 0

    def native_step(*args, **kwargs):
        nonlocal grip_closed, grip_epoch
        if getattr(robot,'_terminal_native_stop',None):raise AgentPhysicalStop(robot._terminal_native_stop)
        closed = robot._grip_cmd > 0
        if closed != grip_closed:
            grip_epoch += 1
            grip_closed = closed
        native=coordinator.owner=='BRIDGE'
        if native:history.before_step()
        before=int(robot.sim_steps)
        try:result=original_step(*args, **kwargs)
        except Exception as exc:
            robot._terminal_native_stop='NATIVE_PHYSICS_EXCEPTION'
            coordinator.service_error('physics',type(exc).__name__)
            raise
        if int(robot.sim_steps)==before and not robot.terminated:
            robot._terminal_native_stop='STREAM_NOT_ADVANCING'
            coordinator.service_error('physics','STREAM_NOT_ADVANCING')
        if native:history.after_step()
        return result
    robot._step_env = native_step
    dispatch = facade._dispatch
    replay_requests = 0

    def public():
        return dict(eef=robot.get_cartesian().tolist(), rotation=robot.get_tool_rotation().tolist(),
            gripper=robot.get_gripper(), steps=int(robot.sim_steps),
            closed_command=bool(robot._grip_cmd > 0), instruction=robot.task_language,
            terminated=bool(robot.terminated), owner=coordinator.owner,
            horizon=int(robot.cfg.libero.horizon), deadline=deadline)

    def adapted(method, args, kwargs):
        nonlocal replay_requests
        if method == 'env.terminal_agent':
            op = kwargs['op']
            if op == 'public':
                return dict(data=public(), arrays='')
            if op == 'reference':
                data,arrays=history.wire()
                return dict(data=data,arrays=pack(arrays))
            if op == 'local_grasp_replay':
                pick_steps=kwargs.get('pick_end_steps') or [kwargs.get('pick_end_step')]
                clip=next((history.replay_clips[s] for s in pick_steps[:4] if s in history.replay_clips),None)
                pick_end, _ = history.last_program_pick_close or (None, None)
                if (coordinator.owner != 'BRIDGE' or facade.command is not None
                        or (clip is None and (pick_end is None or pick_end not in pick_steps))):
                    return dict(data=dict(reason='NO_ORIGINAL_PICK_CLIP'),arrays='')
                from guardian_runtime.grasp_replay import make_plan
                replay_requests += 1
                folder=coordinator.folder/'local_replay'/f"step_{robot.sim_steps:05d}_{replay_requests:03d}"
                plan=make_plan(clip, robot, kwargs['query'], folder,
                               clean_frame=history.folder/'initial_rgbd.npz', clean_step=reference_step)
                return dict(data=dict(plan,horizon=coordinator.horizon),arrays='')
            if op == 'local_geometry_target':
                if coordinator.owner != 'BRIDGE' or facade.command is not None:
                    raise ValueError('local recovery does not own this observation boundary')
                from guardian_runtime.local_target import observe_geometry_target
                replay_requests += 1
                folder=coordinator.folder/'local_geometry'/f"step_{robot.sim_steps:05d}_{replay_requests:03d}"
                target=observe_geometry_target(robot, folder, history.folder/'initial_rgbd.npz', reference_step)
                return dict(data=target, arrays='')
            if op == 'local_initial_hold':
                if coordinator.owner!='BRIDGE' or facade.command is not None:
                    raise ValueError('local recovery does not own this observation boundary')
                pick_step,clip=history.last_program_pick_close or (None,None)
                if pick_step!=kwargs['pick_end_step']:
                    return dict(data=dict(verified=False, reason='PICK_HISTORY_STALE'), arrays='')
                gap=robot.get_gripper()['width_m']
                if not clip or clip.get('before_frame') is None:
                    return dict(data=dict(verified=False, reason='NO_NATIVE_CLOSE_REFERENCE'), arrays='')
                if (robot._grip_cmd <= 0 or not .003 < gap < .070 or history.close is None
                        or history.close['pose']['step'] != clip['close_step']):
                    return dict(data=dict(verified=False, reason='CLOSE_OR_GAP_UNCONFIRMED'), arrays='')
                from guardian_runtime.local_target import (
                    bind_initial_pick_source, bind_pick_source, pose_evidence, reference_cloud, saved_frame, shape_fit,
                )
                from guardian_runtime.terminal_relations import placement_roles
                roles = placement_roles(robot.task_language) or {}
                replay_requests += 1
                folder = coordinator.folder/'local_initial_hold'/f"step_{pick_step:05d}_{replay_requests:03d}"
                clean = saved_frame(history.folder/'initial_rgbd.npz')
                before = saved_frame(clip['before_frame'])
                reference = bind_pick_source(clean, before, clip['close_xyz'], roles.get('target_query'),
                    folder, clip['before_step'], robot.table_z)
                if reference is None:
                    reference = bind_initial_pick_source(clean, before, clip['close_xyz'], roles, folder,
                        reference_step, clip['before_step'], robot.table_z)
                if reference is None:
                    return dict(data=dict(verified=False,reason='RECORDED_TARGET_UNBOUND'),arrays='')
                recorded = reference['recorded']
                fit = shape_fit(recorded['points'],recorded['colors'],reference['support'])
                if fit is None:
                    return dict(data=dict(verified=False, reason='RECORDED_SHAPE_UNUSABLE'), arrays='')
                pose = history.pose()
                frame = robot.capture('cam_high')
                report = pose_evidence(frame, fit, clip['close_xyz'], clip['close_rotation'],
                                       pose['xyz'], pose['rotation'], gap, lifting=True)
                views = clip.get('lift_views', [])
                if not report['verified'] and views:
                    from guardian_runtime.hold_tracking import verify_lift_track
                    for camera in ('cam_high', 'cam_arm_wrist'):
                        samples = [(sample, frames[camera]) for sample, frames in views if camera in frames]
                        if not samples:
                            continue
                        if camera != 'cam_high':
                            try:
                                frame = robot.capture(camera)
                            except (RuntimeError, ValueError, OSError):
                                continue
                        measured = verify_lift_track(reference, fit, samples, pose, frame,
                                                     folder/'lift_tracking'/camera, camera=camera)
                        if measured is not None:
                            report = measured
                            break
                report['hold_observation_steps'] = [sample['step'] for sample, _ in views]
                if report['verified']:
                    report.setdefault('camera', 'cam_high')
                    report.setdefault('fit', fit)
                    report.update(tool=pose['xyz'],rotation=pose['rotation'],
                        native_step=pose['step'],close_step=clip['close_step'],
                        close_rotation=clip['close_rotation'], binding=reference['method'],
                        target_reference=reference_cloud(recorded['points'],recorded['colors']))
                return dict(data=report,arrays='')
            if op == 'local_hold_evidence':
                if coordinator.owner!='BRIDGE' or facade.command is not None:
                    raise ValueError('local recovery does not own this observation boundary')
                from guardian_runtime.local_target import pose_evidence
                close_step=kwargs.get('close_step')
                tracking=close_step is not None
                if tracking and (robot._grip_cmd<=0 or history.close is None
                                 or history.close['pose']['step']!=close_step):
                    return dict(data=dict(verified=False,reason='CLOSE_CONTEXT_CHANGED'),arrays='')
                tool,rotation=robot.get_cartesian(),robot.get_tool_rotation()
                cameras=('cam_high','cam_arm_wrist') if tracking else ('cam_high',)
                gap=robot.get_gripper()['width_m']
                for camera in cameras:
                    report=pose_evidence(robot.capture(camera),kwargs['fit'],
                        tool if kwargs['before'] is None else kwargs['before'],
                        rotation if kwargs['rotation_before'] is None else kwargs['rotation_before'],tool,rotation,
                        gap,lifting=kwargs['lifting'],tracking=tracking)
                    if report['verified']:
                        break
                if report['verified']:
                    report.update(tool=tool.tolist(),rotation=rotation.tolist(),
                                  native_step=int(robot.sim_steps))
                return dict(data=report,arrays='')
            if op == 'capture':
                if coordinator.owner == 'DONE':
                    raise ValueError('Agent finished')
                return dict(data={}, arrays=pack(frame_arrays(robot.capture(kwargs.get('camera','cam_high')))))
            if op == 'hold_observation':
                camera = kwargs['camera']
                if coordinator.owner != 'AGENT' or camera not in robot.cameras:
                    raise ValueError('terminal hold observation unavailable')
                frame = robot.capture(camera)
                self_mask = getattr(frame, 'robot_self_mask', None)
                if self_mask is None:
                    raise ValueError('robot mask unavailable')
                return dict(data=dict(step=int(robot.sim_steps), epoch=grip_epoch, closed=robot._grip_cmd > 0),
                            arrays=pack([*frame_arrays(frame), self_mask]))
            if op in ('grip','settle','graspvla'):
                if coordinator.owner != 'AGENT':
                    raise ValueError('Agent does not own this episode')
                reason = coordinator.unavailable()
                if reason:
                    raise AgentPhysicalStop(reason)
                start = int(robot.sim_steps)
                native_result=None
                if op == 'grip':
                    robot.set_gripper(kwargs.get('arm') or 'arm', float(kwargs['width_m']))
                elif op == 'settle':
                    for _ in range(max(1, int(60*float(kwargs.get('seconds',.5))))):
                        robot._step_env(np.zeros(3))
                else:
                    from rpent.utils.http_rpc import HttpRpcClient
                    from rpent.utils.vla_client import VLAClient
                    vla_rpc=HttpRpcClient(os.environ['PYRUA_SHARED_VLA_ENDPOINT'])
                    original_vla_call=vla_rpc.call
                    def vla_call(*a,**kw):
                        kw['timeout_s']=max(.01,min(120,deadline-time.time()))
                        return original_vla_call(*a,**kw)
                    vla_rpc.call=vla_call
                    robot.prim.model = VLAClient(vla_rpc)
                    robot.prim.set_obs(robot.client.observation())
                    limit=min(int(kwargs.get('max_native_steps',200)),coordinator.horizon-start-150)
                    if limit < 1:raise ValueError('bounded VLA budget refused')
                    class VlaCap(Exception):pass
                    step=robot._step_env
                    def bounded(*a,**kw):
                        if int(robot.sim_steps)-start>=limit:raise VlaCap()
                        return step(*a,**kw)
                    robot._step_env=bounded
                    try:
                        result=robot.prim.pi0_pick(str(kwargs['text']),max_chunks=max(1,limit))
                    except VlaCap:
                        result=dict(success=False,status='BOUNDED_VLA_LIMIT')
                    finally:
                        robot._step_env=step
                    native_result=json_record(result)
                    coordinator.event('AGENT_VLA',result=json_record(result),native_steps=int(robot.sim_steps)-start)
                if int(robot.sim_steps) == start:
                    raise AgentPhysicalStop('STREAM_NOT_ADVANCING')
                coordinator.event('AGENT_PRIMITIVE', op=op, native_steps=int(robot.sim_steps)-start)
                return dict(data=dict(public(),gripper_command_closed=bool(robot._grip_cmd>0),
                    native_steps=int(robot.sim_steps)-start,native_skill_result=native_result), arrays='')
            if op.startswith('agent_'):
                data, arrays = coordinator.dispatch(kwargs)
                if op == 'agent_checked_move':
                    coordinator.event('AGENT_CHECKED_MOVE',motion=data['motion'])
                return dict(data=json_record(data), arrays=pack(arrays) if arrays else '')
            raise ValueError('unknown terminal Agent operation: '+str(op))
        if coordinator.owner != 'BRIDGE' and method not in ('env.record_finish','env.elapsed_steps','env.get_env_meta'):
            coordinator.event('OLD_RPC_REJECTED', method=method)
            raise ValueError('old control path is closed after terminal Agent takeover')
        result=dispatch(method,args,kwargs)
        if coordinator.owner=='BRIDGE':
            if method=='env.program_command_start':history.start(kwargs['name'],json_record(kwargs['parameters']))
            elif method=='env.program_command_end':history.finish()
        return result
    facade._dispatch = adapted
    for manifest in (Path(out)/'live_environment.json',Path(out)/'clean_environment.json'):
        if not manifest.exists():continue
        data = json.loads(manifest.read_text())
        data.update(terminal_recovery_agent_enabled=True, recovery_agent_source='ZIP full recovery_agent',
                    control_lifecycle=['BRIDGE','AGENT','DONE'])
        manifest.write_text(json.dumps(data, indent=2)+'\n')
    coordinator.event('AGENT_ARMED', model=os.environ.get('BRIDGE_AGENT_MODEL'), initial_reference_step=reference_step)
    return coordinator


def install_worker():
    if not enabled():
        return
    package_path()
    from guardian_runtime import terminal_progress
    terminal_progress.install()
    from guardian_runtime import terminal_geometry
    terminal_geometry.install_prompt()
    from collision_guardian import env_server
    original = env_server.build_facade
    @wraps(original)
    def build(config, out, **kwargs):
        facade, robot = original(config, out, **kwargs)
        attach_worker(facade, robot, out, float(os.environ['PYRUA_EPISODE_DEADLINE']))
        return facade, robot
    env_server.build_facade = build


class TerminalHandoff(BaseException):
    pass


def recovery_exhausted(name, result, legacy, manager, event_start):
    
    events = list(legacy.events[event_start:]) if legacy is not None else []
    last_regrasp=next((e for e in reversed(events) if e.get('code') in
        ('REGRASP_RESULT','GEOMETRY_GRASP_RESULT','GRASP_REPLAY_RESULT','REGRASP_BUDGET_EXHAUSTED')),None)
    last_resume=next((e for e in reversed(events) if e.get('code')=='RESUME_MOVE'),None)
    if last_resume is not None and last_resume.get('success') is False:
        return 'LEGACY_RESUME_UNREACHED'
    if legacy is not None:
        
        
        
        local_boundary = next((i for i in range(len(events)-1, -1, -1)
            if events[i].get('code') in ('LOCAL_REGRASP_CHAIN_EXHAUSTED',
                'INITIAL_HOLD_VERIFIED_BY_POSE','LOCAL_TARGET_REFERENCE_UPDATED')
            or (events[i] is last_regrasp and last_regrasp.get('success'))), None)
        if local_boundary is not None and events[local_boundary].get('code')=='LOCAL_REGRASP_CHAIN_EXHAUSTED':
            preserved_unknown = (local_boundary > 0 and
                events[local_boundary-1].get('code')=='LOCAL_GRASP_RESTART_BLOCKED')
            if preserved_unknown or not legacy.hold_verified:
                return 'LOCAL_REGRASP_CHAIN_EXHAUSTED'
    fresh_loss=any(e.get('code')=='DIAGNOSIS' and e.get('diag') in
        ('HOLD_LOST_AFTER_VERIFIED','GRASP_CONTACT_LOST','OBJECT_SLIPPED','TARGET_IDENTITY_DRIFT','EMPTY_GRASP') for e in events)
    if legacy is not None and (not legacy.hold_verified or fresh_loss) and legacy.regrasps >= 4:
        fresh = any(e.get('code') == 'REGRASP_BUDGET_EXHAUSTED' or
                    e.get('code') in ('REGRASP_RESULT','GEOMETRY_GRASP_RESULT') and not e.get('success')
                    for e in events)
        if fresh:
            return 'LEGACY_REGRASP_CHAIN_EXHAUSTED'
    if legacy is not None:
        release_fault = any(e.get('code')=='DIAGNOSIS' and e.get('diag') in
                            ('GOAL_REGION_MOVED','PLACED_OUTSIDE_REGION','RELEASE_NOT_COMPLETED') for e in events)
        no_strategy = any(e.get('code') in ('REPLACE_BUDGET_EXHAUSTED','REPLACE_NO_FRESH_ANCHOR') for e in events)
        if release_fault and no_strategy:
            return 'LEGACY_PLACEMENT_RECOVERY_UNAVAILABLE'
    if manager is not None and manager.ceiling is None:
        
        
        if name in ('pi0_pick','pi0_doubled') and last_regrasp is not None and last_regrasp.get('success') and legacy.hold_verified:return None
        
        
        
        if name=='move_to' and result.get('_terminal_original_goal_residual',float('inf'))<=.012:
            return None
        
        fresh_failures = [e.get('result',e) for e in result.get('_terminal_collision_events', [])
                          if e.get('event') in ('AVOIDANCE_FINISH','AVOIDANCE_DECLINED')]
        if fresh_failures:
            reason = fresh_failures[-1].get('reason')
            if fresh_failures[-1].get('status','failed')=='failed' and reason in ('CANDIDATES_EXHAUSTED','MAX_RECOVERY_EVENTS','RECONTACT_OR_STALL'):
                return 'COLLISION_RECOVERY_EXHAUSTED:'+str(reason)
    return None


class NativePublicApi:
    cameras = ('cam_high','cam_arm_wrist')
    def __init__(self, client):
        self.client = client
    def _call(self, op, **kwargs):
        
        deadline = getattr(self, 'deadline', time.time()+3600)
        result = self.client.call('env.terminal_agent', kwargs=dict(op=op, **kwargs),
                                  timeout_s=max(.01,min(180,deadline-time.time())))
        return result['data'], unpack(result['arrays']) if result.get('arrays') else []
    def public(self):
        return self._call('public')[0]
    def steps(self):return self.public()['steps']
    def eef(self):return np.asarray(self.public()['eef'])
    def tool_rotation(self):return np.asarray(self.public()['rotation'])
    def gripper(self):return self.public()['gripper']
    def proprio(self):
        p=self.public()
        return dict(eef=p['eef'],rotation=p['rotation'],gripper=p['gripper'])
    def capture(self,camera):return PublicFrame(self._call('capture',camera=camera)[1])
    def capture_hold(self, camera):
        state, arrays = self._call('hold_observation', camera=camera)
        frame = PublicFrame(arrays[:4])
        frame.robot_self_mask = arrays[4]
        return state, frame
    def grip(self,width_m,arm=None):return self._call('grip',width_m=float(width_m),arm=arm)[0]
    def settle(self,seconds=.5):return self._call('settle',seconds=float(seconds))[0]


@contextmanager
def finish_owned(api):
    context=[]
    try:
        yield context
    finally:
        active_error=sys.exc_info()[0] is not None
        result=getattr(context[0],'_agent_result',dict(reason='AGENT_INITIALIZATION_ERROR')) if context else dict(reason='AGENT_INITIALIZATION_ERROR')
        try:api._call('agent_finish',result=result)
        except Exception:
            if not active_error:raise


def execute_terminal(prim, reason, folder, hints=None):
    package_path()
    from guardian_runtime.terminal_evidence import install as install_terminal_evidence
    install_terminal_evidence()
    from guardian_runtime.terminal_geometry import install as install_terminal_geometry
    install_terminal_geometry()
    from recovery_agent.budget import AgentBudget
    from recovery_agent.encore_agent import run_agent, observe
    from rpent.utils.logging import get_output_dir
    api=NativePublicApi(prim.env._client)
    p=api.public();api.deadline=p['deadline']
    legacy=NS(api=api,horizon=p['horizon'],ceiling=None,physical_stopped=p['terminated'],
              closed_command=p['closed_command'],remaining=lambda:max(0,p['horizon']-api.steps()))
    budget=AgentBudget(legacy)
    ready,_=api._call('agent_status')
    if not ready['can_enter']:
        raise RuntimeError('TERMINAL_AGENT_UNAVAILABLE:'+ready['reason'])
    budget.enter_llm_phase()
    with finish_owned(api) as owner:
        ref,arrays=api._call('reference')
        from terminal_context import measured_context,reference_source
        context=measured_context(ref,arrays,PublicFrame,hints or {})
        folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
        reference=folder/'native_reference.py'
        reference.write_text(reference_source(p['instruction'],ref['tools']))
        os.environ.update(GD_GUARD_FROZEN=str(reference),GD_AGENT_SAM3='1',GD_AGENT_MEMORY='1',GD_LLM_FINAL_ENABLED='1')
        native_output = get_output_dir()
        g=NS(api=budget,_budget_left=budget.remaining,_instruction=p['instruction'],_origin='PROGRAM',
             _native_segment_directory=None if native_output is None else native_output/'segments',
             _protect_unconfirmed_grip=True,
             _recovery_handoff=(hints or {}).get('recovery_handoff'),**context)
        owner.append(g)
        (folder/'context_inventory.json').write_text(json.dumps(dict(history_entries=len(ref['history']),
            native_tools=len(ref['tools']),initial_step=ref['step'],close_pose_recorded=ref.get('close_pose') is not None,
            close_geometry_measured=context['_pose_fit_at_close'] is not None,
            locked_source_transferred=context.get('_locked_source') is not None,
            release_intent_recorded=context['_recovery'].placement is not None,
            legacy_hints={k:v for k,v in (hints or {}).items() if k!='locked_reference'}),indent=2))
        def log(message):
            print(message,flush=True)
            with (folder/'agent_events.log').open('a') as f:f.write(message+'\n')
        g._log=log
        log('[AGENT_HANDOFF] '+json.dumps(dict(reason=reason,**budget.budget_snapshot())))
        run_agent(g)


def install_agent():
    if not enabled():
        return
    from robots.libero.toolkit import LiberoToolkit
    import guardian_collision_rpent as recorder
    import rpent.cli.main as native_cli
    from collision_guardian.recovery_feedback import recovery_record
    from guardian_runtime.handoff_policy import (ObservationStreak, handoff_admission,
                                                  planner_exit_reason)
    if getattr(native_cli.main, '_pyrua_terminal_installed', False):
        return
    original_recording=recorder.install_recording
    state={}
    from tool_serialization import TOOL_LOCK, install as install_tool_serialization
    install_tool_serialization()
    lock=TOOL_LOCK
    observations=ObservationStreak()

    original_execute_tool=LiberoToolkit.execute_tool
    @wraps(original_execute_tool)
    def execute_tool(toolkit,name,input_dict):
        
        
        
        with lock:
            if state.get('entered'):
                raise TerminalHandoff('terminal Agent already owns control')
            return original_execute_tool(toolkit,name,input_dict)
    LiberoToolkit.execute_tool=execute_tool

    def request(prim, reason, legacy, manager, record=None):
        api=NativePublicApi(prim.env._client)
        info=api.public()
        ready,_=api._call('agent_status')
        refused=handoff_admission(info, ready, manager.ceiling, time.time())
        events=state.get('events')
        if refused:
            if events is not None:
                events.write('TERMINAL_AGENT_HANDOFF_DECLINED', reason=reason,
                             refusal=refused, native_step=info['steps'])
            return False
        from terminal_context import legacy_hints
        hints = legacy_hints(legacy)
        hints['recovery_handoff'] = dict(reason=reason, native_step=info['steps'],
                                        last_recovery=record)
        state.update(prim=prim,reason=reason,entered=True,hints=hints)
        if events is not None:
            events.write('TERMINAL_AGENT_HANDOFF_REQUESTED',reason=reason,native_step=info['steps'])
        return True

    @wraps(original_recording)
    def install_recording(tape,events):
        instances=original_recording(tape,events)
        state['events']=events
        state['last_recovery_record']=None
        original=LiberoToolkit._step
        def completed_boundary(toolkit,name,**kwargs):
            if state.get('entered'):
                raise TerminalHandoff('terminal Agent already owns control')
            from guardian_avoidance_rpent import _LEGACY,manager_for
            prim=toolkit._primitives
            manager=manager_for(prim)
            before_step=int(prim.env._client.call('env.elapsed_steps',timeout_s=30))
            before_xyz=np.asarray(prim._last_obs_eef_pos,float).copy()
            cursor=len(_LEGACY.events) if _LEGACY is not None else 0
            collision_cursor=len(manager.events)
            result=original(toolkit,name,**kwargs)
            faults=dict(_terminal_collision_events=manager.events[collision_cursor:],
                _terminal_native_result=(_LEGACY.last_pick if name=='pi0_pick' else _LEGACY.last_move if name in ('move_to','move_pose') else {}) if _LEGACY else {})
            if name in ('move_to','move_pose') and kwargs.get('xyz') is not None:
                faults['_terminal_original_goal_residual']=float(np.linalg.norm(np.asarray(prim._last_obs_eef_pos)-np.asarray(kwargs['xyz'])))
            native_step=int(prim.env._client.call('env.elapsed_steps',timeout_s=30))
            tool_result = (result.get('log') or {}).get('result') or {}
            feedback = tool_result.get('local_recovery') or {}
            record = tool_result.get('recovery_record')
            if record is not None:
                state['last_recovery_record'] = record
            resolved = feedback.get('status') == 'recovered' and feedback.get('native_step') == native_step
            if resolved:
                observations.reset()
                state['stalls'] = 0
                reason = None
            else:
                reason = recovery_exhausted(name,faults,_LEGACY,manager,cursor)
                unknown_reason = observations.update([] if _LEGACY is None else _LEGACY.events[cursor:],
                    native_step, getattr(_LEGACY, 'pick_prompt', None))
                reason = reason or unknown_reason
            if name in ('move_to','move_pose') and reason is None and not resolved:
                report=(_LEGACY.last_move or {}) if _LEGACY else {}
                advanced=native_step-before_step
                residual=report.get('final_dist_m')
                stalled=(advanced>0 and residual is not None and residual>.035 and
                    np.linalg.norm(np.asarray(prim._last_obs_eef_pos)-before_xyz)<.01)
                goal=kwargs.get('xyz')
                same=goal is not None and state.get('stalled_goal') is not None and np.linalg.norm(np.asarray(goal)-state['stalled_goal'])<.03
                state['stalls']=(state.get('stalls',0)+1 if same else 1) if stalled else 0
                state['stalled_goal']=goal
                
                
                if state['stalls']>=2 and not (_LEGACY and _LEGACY.pick_prompt) and not manager.events[collision_cursor:]:
                    reason='REPEATED_UNREACHED_NATIVE_MOTION_NO_LEGACY_STRATEGY'
            events.write('TERMINAL_AGENT_BOUNDARY',name=name,reason=reason,
                native_step=native_step,
                collision_events=len(manager.events)-collision_cursor,legacy_events=0 if _LEGACY is None else len(_LEGACY.events)-cursor,
                original_goal_residual=faults.get('_terminal_original_goal_residual'),
                unobservable_boundaries=observations.count)
            if reason:
                if record is None:
                    collision_event = next((e for e in reversed(faults['_terminal_collision_events'])
                        if e.get('event') in ('AVOIDANCE_FINISH', 'AVOIDANCE_DECLINED')), None)
                    record = recovery_record(name, native_step,
                        [] if _LEGACY is None else _LEGACY.events[cursor:],
                        faults['_terminal_native_result'] or {}, collision_event=collision_event)
                    state['last_recovery_record'] = record
                if request(prim,reason,_LEGACY,manager,record):
                    raise TerminalHandoff(reason)
            return result

        @wraps(original)
        def boundary(toolkit,name,**kwargs):
            
            
            with lock:
                return completed_boundary(toolkit,name,**kwargs)
        LiberoToolkit._step=boundary
        return instances
    recorder.install_recording=install_recording

    original_build=native_cli.build_planner
    @wraps(original_build)
    def build_planner(*args,**kwargs):
        planner=original_build(*args,**kwargs)
        original_solve=planner.solve
        @wraps(original_solve)
        def solve(*args,**kwargs):
            result=original_solve(*args,**kwargs)
            with lock:
                reason=planner_exit_reason(result,kwargs.get('max_turns',0))
                state.update(planner_exit=reason,planner_prim=kwargs['toolkit']._primitives)
                if state.get('events') is not None:
                    state['events'].write('TERMINAL_AGENT_PLANNER_EXIT', reason=reason,
                        turns_used=(getattr(result,'stats',None) or {}).get('turns_used'),
                        max_turns=kwargs.get('max_turns'),
                        has_error=bool(getattr(result,'error',None)))
            return result
        planner.solve=solve
        return planner
    native_cli.build_planner=build_planner

    original_main=native_cli.main
    @wraps(original_main)
    def main():
        try:
            code=original_main()
        except BaseException as exc:
            def handoff_only(error):
                if isinstance(error,TerminalHandoff):return True
                nested=getattr(error,'exceptions',None)
                return bool(nested) and all(handoff_only(e) for e in nested)
            if not state.get('entered') or not handoff_only(exc):raise
        else:
            with lock:
                if state.get('planner_exit') and not state.get('entered'):
                    from guardian_avoidance_rpent import _LEGACY,manager_for
                    prim=state['planner_prim']
                    request(prim,state['planner_exit'],_LEGACY,manager_for(prim),
                            state.get('last_recovery_record'))
                if not state.get('entered'):
                    return code
        
        
        for key in list(os.environ):
            if key in ('OPENAI_API_KEY','COLLISION_API_KEY') or key.startswith('BRIDGE_AGENT_') and 'KEY' in key:
                os.environ.pop(key,None)
        execute_terminal(state['prim'],state['reason'],Path(os.environ['AVOIDANCE_OUT'])/'terminal_policy',state['hints'])
        return 0
    main._pyrua_terminal_installed=True
    native_cli.main=main
