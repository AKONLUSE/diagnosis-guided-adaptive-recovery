
from __future__ import annotations
from dataclasses import dataclass, replace
from functools import wraps
import os
import hashlib,json,math,time
from pathlib import Path
import numpy as np

PENDING=None
LOCAL_HANDOFF = None
CAMERA_PATHS = {
    'agentview': ('image_cam_hi_path', 'image_cam_path'),
    'wrist': ('image_wrist_hi_path', 'image_wrist_path'),
}
DRIVER_STATE_RULE = ("Don't call `view_driver_state` immediately after a primitive tool already\n"
                     "  returned the new state.")
REOBSERVE_RULE = (
    'Use the latest primitive state. When Guardian marks reobserve_required, first call '
    'view_driver_state for the indicated step or localize with current segment or back_project. '
    'Review the returned observation before any motion.'
)
REASON='BRIDGE_VLA_INTERRUPTED_MAIN_REPLAN'

def emit(runtime,event,**fields):
    runtime.event(event,**fields)
    path=runtime.out/'main_planner_handoff.jsonl'
    def default(x):
        if hasattr(x,'tolist'):return x.tolist()
        if isinstance(x,Path):return str(x)
        raise TypeError(type(x).__name__)
    with path.open('a') as f:
        f.write(json.dumps(dict(event=event,monotonic_s=time.monotonic(),wall_time_s=time.time(),**fields),
            default=default,ensure_ascii=False,allow_nan=False)+'\n');f.flush()

def register_ticket(runtime,*,tool_name,prompt,recovery):
    native_step=int(runtime.manager().state()['native_step'])
    ticket=dict(id=f'{native_step}-{time.monotonic_ns()}',tool_name=tool_name,
        original_instruction=prompt,task_completed=False,native_step=native_step,
        eef=np.asarray(runtime.prim._last_obs_eef_pos,float).tolist(),
        last_gripper_command=float(getattr(runtime.prim,'_bridge_last_gripper_command',-1)),
        holding=runtime.manager().holding_evidence().as_dict(),recovery=recovery,
        reason=REASON,private_gt_used=False)
    runtime._main_planner_ticket=ticket
    return ticket

def install_bridge_runtime():
    from collision_guardian.bridge_contract import BridgeCollisionRuntime,RecoveryStopped
    if getattr(BridgeCollisionRuntime,'_main_planner_yield_installed',False):return
    original_recover=BridgeCollisionRuntime._recover_chunk
    original_skill=BridgeCollisionRuntime._skill
    @wraps(original_recover)
    def recover(runtime,interruption,*,skill_origin):
        from vla_detour import recover_vla_chunk
        result=recover_vla_chunk(runtime,interruption,skill_origin=skill_origin,
                                 recover_chunk=original_recover)
        if result.get('status')=='recovered' and not runtime.prim.env.episode_terminated:
            ticket=register_ticket(runtime,tool_name=runtime._main_tool_name,
                prompt=runtime._main_instruction,recovery=result)
            emit(runtime,'BRIDGE_CANCEL_VLA',ticket=ticket,
                interrupted_native_step=interruption.get('native_step'),
                remaining_old_chunk_executed=False)
            
            
            raise RecoveryStopped(dict(status='interrupted',reason=REASON,
                recovery_outcome=result,ticket_id=ticket['id']))
        return result
    @wraps(original_skill)
    def skill(runtime,native,prompt,kwargs,*,tool_name,default_chunks):
        global PENDING
        runtime._main_instruction=prompt;runtime._main_tool_name=tool_name
        runtime._main_planner_ticket=None
        result=original_skill(runtime,native,prompt,kwargs,
            tool_name=tool_name,default_chunks=default_chunks)
        ticket=runtime._main_planner_ticket
        if ticket is None:return result
        result=dict(result,status='interrupted',success=False,task_completed=False,
            requires_main_planner_replan=True,interruption_reason=REASON)
        result['bridge_handoff']=dict(ticket_id=ticket['id'],destination='main_planner',
            original_instruction=prompt,vla_cancelled=True,old_chunk_discarded=True,
            recovery_outcome=ticket['recovery'],
            next_step='Reobserve current cameras and state, then replan the unfinished task. Preserve the current gripper command while carrying.')
        result['bridge_recovery']=dict(result.get('bridge_recovery') or {},
            status='interrupted',reason=REASON,vla_resumed=False,
            returned_to_planner=True,requires_main_planner_replan=True)
        PENDING=(runtime,ticket)
        emit(runtime,'BRIDGE_VLA_TOOL_YIELDED',ticket_id=ticket['id'],
            native_step=ticket['native_step'],tool_name=tool_name,instruction=prompt,
            native_success=False,vla_resumed=False)
        return result
    BridgeCollisionRuntime._recover_chunk=recover
    BridgeCollisionRuntime._skill=skill
    BridgeCollisionRuntime._main_planner_yield_installed=True

@dataclass
class _LocalHandoff:
    toolkit: object
    primitive: object
    observation: dict
    feedback: dict
    notified: bool = False
    inspection: str | None = None
    inspection_camera: str | None = None

    def instruction(self):
        step = self.observation['step']
        return (f'Before any motion, call view_driver_state(step={step}) or obtain '
                f'a valid segment or back_project result at step {step}. Review the returned '
                'evidence in a new turn. ' + self.feedback['next_step'])


def _feedback(observation):
    result = (observation.get('log') or {}).get('result') or {}
    return result.get('local_recovery')


def _install_tool_boundary():
    from robots.libero.toolkit import LiberoToolkit
    from robots.libero.tools import PRIMITIVE_TOOL_NAMES
    from rpent.tools.toolkit import ToolResult
    from tool_serialization import TOOL_LOCK
    from collision_guardian.recovery_feedback import xyz

    original = LiberoToolkit.execute_tool
    if getattr(original, '_local_recovery_observation_boundary', False):
        return

    @wraps(original)
    def execute(toolkit, name, input_dict):
        global LOCAL_HANDOFF
        with TOOL_LOCK:
            active = LOCAL_HANDOFF
            primitive = getattr(toolkit, '_primitives', None)
            if active is not None and (active.toolkit is not toolkit or active.primitive is not primitive):
                active = None
            physical = name in PRIMITIVE_TOOL_NAMES
            if active is not None and physical:
                instruction = (active.instruction() if active.notified else
                               'Wait for the post-recovery observation before selecting another action.')
                return ToolResult(name=name, result=dict(
                    error='RECOVERY_OBSERVATION_REQUIRED', step=active.observation['step'],
                    instruction=instruction))

            result = original(toolkit, name, input_dict)
            observation = result.result
            if not isinstance(observation, dict):
                return result
            if physical:
                feedback = _feedback(observation)
                if feedback and isinstance(observation.get('step'), int):
                    LOCAL_HANDOFF = _LocalHandoff(toolkit, primitive, observation, feedback)
            elif (active is not None and active.notified and not observation.get('error')
                    and observation.get('step') == active.observation['step']):
                if name == 'view_driver_state':
                    active.observation = observation
                    active.inspection = 'driver_state'
                elif ((name == 'back_project' or (name == 'segment' and observation.get('found')))
                      and observation.get('camera') in CAMERA_PATHS
                      and xyz(observation.get('world_xyz')) is not None):
                    active.inspection = 'localized'
                    active.inspection_camera = observation['camera']
            return result

    execute._local_recovery_observation_boundary = True
    LiberoToolkit.execute_tool = execute


def install_model_boundary():
    
    from collision_guardian import planner_trace
    from collision_guardian.recovery_feedback import KEEP_GRIP
    from pydantic_ai.models.openai import OpenAIChatModel
    from pydantic_ai.messages import ModelRequest, UserPromptPart
    from pydantic_ai import BinaryContent

    def bind_request():
        original_request = OpenAIChatModel.request
        if getattr(original_request, '_local_recovery_model_boundary', False):
            return

        @wraps(original_request)
        async def request(model, messages, model_settings, model_request_parameters):
            global PENDING, LOCAL_HANDOFF
            pending = PENDING
            local = LOCAL_HANDOFF
            if local is not None and local.toolkit._primitives is not local.primitive:
                LOCAL_HANDOFF = local = None
            if pending is None and local is None:
                return await original_request(model, messages, model_settings, model_request_parameters)

            runtime, ticket = pending or (None, None)
            if local is None:
                from robots.libero.tools import view_driver_state
                observation = view_driver_state()
            else:
                observation = local.observation
            current = {k: observation.get(k) for k in (
                'step', 'task_language', 'state', 'libero_terminated', 'episode_truncated')}
            images = []
            for camera, keys in CAMERA_PATHS.items():
                for key in keys:
                    if observation.get(key):
                        path = Path(observation[key])
                        try:
                            images.append((camera, path, BinaryContent.from_path(path)))
                        except OSError:
                            continue
                        break

            feedback = local.feedback if local is not None else None
            
            
            if ticket is not None and feedback is not None:
                handoff = (observation['log']['result'].get('bridge_handoff') or {})
                if handoff.get('ticket_id') == ticket['id']:
                    ticket = dict(id=ticket['id'], tool_name=ticket['tool_name'],
                        original_instruction=ticket['original_instruction'],
                        old_chunk_discarded=True, task_completed=False,
                        native_step=feedback['native_step'], holding=feedback['holding'],
                        eef=(current['state'] or {}).get('robot0_eef_pos'),
                        private_gt_used=False)
                else:
                    runtime, ticket = None, None

            state = current['state'] or {}
            missing_state = []
            for field, count in (('robot0_eef_pos', 3), ('robot0_eef_quat', 4),
                                 ('robot0_gripper_qpos', 2)):
                values = state.get(field)
                if (not isinstance(values, (list, tuple)) or len(values) != count
                        or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in values)):
                    missing_state.append(field)
            image_views = [camera for camera, _, _ in images]
            complete_view = len(images) == 2 and not missing_state
            requires_inspection = not complete_view or (
                feedback is not None and feedback['reobserve_required'])
            inspected = (local is not None and
                         ((local.inspection == 'driver_state' and complete_view)
                          or (local.inspection == 'localized' and not missing_state
                              and local.inspection_camera in image_views)))
            if local is not None and requires_inspection and not inspected:
                instruction = local.instruction()
            elif feedback is not None:
                instruction = feedback['next_step'] if not requires_inspection else (
                    'Use the just-returned current observation to select a defensible next action. '
                    'If the target or receiver is still unclear, use same-step segment or back_project. '
                    + KEEP_GRIP)
            else:
                instruction = (
                    'The interrupted VLA chunk was discarded. Inspect the current public state '
                    'and available camera views before replanning the remaining task. ' + KEEP_GRIP
                )
            reobserve = requires_inspection and not inspected
            if feedback is not None:
                if ((observation.get('log') or {}).get('result') or {}).get('recovery_record'):
                    instruction += (' The tool result contains a recovery_record of past attempts. '
                                    'Use current observations and holding evidence for the next decision.')
                feedback = dict(feedback, reobserve_required=reobserve, next_step=instruction)
            payload = dict(current=current, local_recovery=feedback, handoff=ticket,
                           reobserve_required=reobserve, missing_state_fields=missing_state,
                           image_views=image_views)
            text = instruction + '\n' + json.dumps(payload, ensure_ascii=False)
            instructions = None
            if reobserve:
                
                
                parts = getattr(model_request_parameters, 'instruction_parts', None)
                if parts:
                    model_request_parameters = replace(model_request_parameters,
                        instruction_parts=[replace(part, content=part.content.replace(
                            DRIVER_STATE_RULE, REOBSERVE_RULE)) for part in parts])
                elif parts is None:
                    instructions = next((message.instructions.replace(DRIVER_STATE_RULE, REOBSERVE_RULE)
                        for message in reversed(messages)
                        if isinstance(message, ModelRequest) and message.instructions), None)
            augmented = [*messages, ModelRequest(parts=[UserPromptPart(
                content=[text, *[content for _, _, content in images]])], instructions=instructions)]
            if ticket is not None:
                emit(runtime, 'BRIDGE_MAIN_REPLAN_REQUEST', ticket_id=ticket['id'],
                    native_step=int(runtime.manager().state()['native_step']),
                    driver_step=current['step'],
                    images=[dict(path=str(path), sha256=hashlib.sha256(content.data).hexdigest(),
                                 bytes=len(content.data)) for _, path, content in images],
                    source='existing-post-tool-public-driver-state', main_model=model.model_name)
            try:
                result = await original_request(model, augmented, model_settings, model_request_parameters)
            except BaseException as exc:
                if ticket is not None:
                    emit(runtime, 'BRIDGE_MAIN_REPLAN_ERROR', ticket_id=ticket['id'],
                         error_type=type(exc).__name__)
                raise
            if ticket is not None:
                emit(runtime, 'BRIDGE_MAIN_REPLAN_RESPONSE', ticket_id=ticket['id'],
                     native_step=int(runtime.manager().state()['native_step']))
            if PENDING is pending:
                PENDING = None
            if LOCAL_HANDOFF is local and local is not None:
                local.notified = True
                if not requires_inspection or inspected:
                    LOCAL_HANDOFF = None
            return result

        request._local_recovery_model_boundary = True
        OpenAIChatModel.request = request

    original_install = planner_trace.install

    @wraps(original_install)
    def install_trace(*args, **kwargs):
        trace_result = original_install(*args, **kwargs)
        bind_request()
        return trace_result

    planner_trace.install = install_trace
    if os.environ.get('PYRUA_TRACE_PLANNER_REQUESTS') != '1':
        bind_request()


def install():
    install_bridge_runtime()
    _install_tool_boundary()
    install_model_boundary()
