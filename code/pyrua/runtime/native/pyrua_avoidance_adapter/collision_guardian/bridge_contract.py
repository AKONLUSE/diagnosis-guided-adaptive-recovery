




import json
import os
from pathlib import Path
import time

import numpy as np

from avoidance.adapter import Interrupted
from avoidance.diagnostic_core import Context, CollisionEvidence
from .tape import ProgramTape
from .vla_boundary import boundary_for


class RecoveryStopped(RuntimeError):
    def __init__(self, result):
        self.result = result
        super().__init__(result.get('reason') or 'COLLISION_RECOVERY_FAILED')


class BridgeCollisionRuntime:
    def __init__(self, prim, out=None):
        self.prim = prim
        self.out = Path(out or os.environ.get('AVOIDANCE_ENDPOINT_OUT',
                        Path(os.environ.get('AVOIDANCE_OUT', 'results'))/'task_endpoint'))
        self.out.mkdir(parents=True, exist_ok=True)
        self.ceiling = None
        self.events = []

    def event(self, name, **fields):
        row = dict(event=name, monotonic_s=time.monotonic(), wall_time_s=time.time(), **fields)
        self.events.append(row)
        with (self.out/'recovery_events.jsonl').open('a') as stream:
            stream.write(json.dumps(row, default=lambda v: np.asarray(v).tolist())+'\n')

    def manager(self):
        from guardian_avoidance_rpent import manager_for
        return manager_for(self.prim)

    def motion(self, manager, interrupted, original_goal, kwargs, pose):
        goal = np.asarray(original_goal, float).reshape(3).copy()
        self.event('BRIDGE_ORIGINAL_GOAL', original_goal=goal.tolist(),
                   semantic_target_resolution=False, endpoint_refresh=False)
        with ProgramTape.recovery():
            return manager.recover(interrupted, goal, kwargs, pose)

    def _recover_chunk(self, interruption, *, skill_origin):
        
        from .grasp_recovery import GraspRecoveryRuntime
        manager = self.manager()
        evidence = GraspRecoveryRuntime._evidence(
            interruption, manager.command_id, motion_origin=skill_origin)
        diagnosis = manager.diagnoser.diagnose(Context(
            int(evidence['native_step']), manager.cfg.horizon, 'GRASP',
            collision=CollisionEvidence(**evidence)))
        if diagnosis.action != 'RECOVER_COLLISION':
            raise RecoveryStopped(dict(status='failed', reason=diagnosis.code))
        action = np.asarray(interruption.get('action') or (), float)
        gripper = float(action[-1]) if action.shape == (7,) else float(
            getattr(self.prim, '_bridge_last_gripper_command', -1.))
        self.ceiling = min(manager.cfg.horizon-manager.cfg.completion_reserve,
                           int(evidence['native_step'])+manager.cfg.recovery_cap)
        self.event('BRIDGE_VLA_HANDOFF_START', native_step=evidence['native_step'],
                   original_cartesian_goal=None, semantic_target_resolution=False,
                   skill_origin=np.asarray(skill_origin).tolist(),
                   direction_source=evidence['escape_direction_source'])
        with ProgramTape.recovery():
            result = manager.recover(Interrupted(diagnosis, evidence), evidence['eef'],
                dict(gripper=gripper, max_steps=manager.cfg.move_max_steps), False,
                resume_vla_after_retreat=True)
        self.event('BRIDGE_VLA_HANDOFF_FINISH', result=result)
        return result

    def _skill(self, native, prompt, kwargs, *, tool_name, default_chunks):
        boundary = boundary_for(self.prim, create=True)
        if boundary is None:
            raise RuntimeError('VLA chunk boundary is not installed')
        env = self.prim.env
        sentinel = object()
        previous_handler = getattr(self.prim, '_bridge_collision_handler', sentinel)
        previous_live = getattr(self.prim, '_bridge_collision_live_resume', sentinel)
        previous_limit = getattr(env, '_bridge_collision_remaining_steps', sentinel)
        start_chunks = boundary.chunk_invocations
        skill_origin = np.asarray(self.prim._last_obs_eef_pos, float).copy()
        transactions, last_interrupted_chunk = [], None
        self.ceiling = None

        def remaining():
            value = self.ceiling-int(self.manager().state()['native_step'])
            if callable(previous_limit):
                other = previous_limit()
                if other is not None:
                    value = min(value, int(other))
            return value

        def handle(interruption):
            nonlocal last_interrupted_chunk
            result = self._recover_chunk(interruption, skill_origin=skill_origin)
            transactions.append(result)
            if result.get('status') not in ('recovered', 'episode_ended'):
                raise RecoveryStopped(result)
            last_interrupted_chunk = boundary.chunk_invocations
            self.prim._bridge_collision_live_resume = True
            env._bridge_collision_remaining_steps = remaining

        self.prim._bridge_collision_handler = handle
        result = None
        try:
            
            
            result = native(self.prim, prompt, **kwargs)
        except RecoveryStopped as exc:
            result = dict(name='pick' if tool_name == 'pi0_pick' else tool_name,
                instruction=prompt, success=False, libero_terminated=bool(env.episode_terminated),
                chunks_used=boundary.chunk_invocations-start_chunks,
                max_chunks=int(kwargs.get('max_chunks', default_chunks)))
            result['bridge_recovery'] = dict(status='failed', reason=exc.result.get('reason'),
                transactions=transactions or [exc.result], endpoint_reached=False,
                returned_to_planner=True)
        except RuntimeError as exc:
            if str(exc) != 'RECOVERY_PHYSICAL_BUDGET_EXHAUSTED':
                raise
            result = dict(name='pick' if tool_name == 'pi0_pick' else tool_name,
                instruction=prompt, success=False, libero_terminated=bool(env.episode_terminated),
                chunks_used=boundary.chunk_invocations-start_chunks,
                max_chunks=int(kwargs.get('max_chunks', default_chunks)),
                bridge_recovery=dict(status='failed', reason=str(exc), transactions=transactions,
                                     endpoint_reached=False, returned_to_planner=True))
        finally:
            for obj, name, value in (
                (self.prim, '_bridge_collision_handler', previous_handler),
                (self.prim, '_bridge_collision_live_resume', previous_live),
                (env, '_bridge_collision_remaining_steps', previous_limit)):
                if value is sentinel:
                    if hasattr(obj, name): delattr(obj, name)
                else:
                    setattr(obj, name, value)
        if not transactions and 'bridge_recovery' not in result:
            return result
        result = dict(result)
        recovered = all(t.get('status') == 'recovered' for t in transactions)
        last = transactions[-1] if transactions else {}
        result.setdefault('bridge_recovery', dict(status='recovered' if recovered else last.get('status','failed'),
            reason=None if recovered else last.get('reason'),
            transactions=transactions, endpoint_reached=False, returned_to_planner=True))
        result['bridge_recovery']['vla_resumed'] = bool(last_interrupted_chunk is not None and
            boundary.chunk_invocations > last_interrupted_chunk)
        result['bridge_recovery']['contract'] = 'bridge-original-goal-or-native-vla'
        result['physical_holding'] = self.manager().holding_evidence().as_dict()
        self.event('BRIDGE_NATIVE_SKILL_RETURNED', tool_name=tool_name,
                   native_success=result.get('success'), recovery=result['bridge_recovery'],
                   physical_holding=result['physical_holding'])
        return result

    def pick(self, native, prompt, kwargs):
        return self._skill(native, prompt, kwargs, tool_name='pi0_pick', default_chunks=24)

    def doubled(self, native, prompt, kwargs):
        return self._skill(native, prompt, kwargs, tool_name='pi0_doubled', default_chunks=20)
