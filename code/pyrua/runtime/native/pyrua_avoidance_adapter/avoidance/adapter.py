
from collections import deque
from contextlib import contextmanager
import json
import time
import numpy as np

from .config import Config
from .diagnostic_core import GenericDiagnoser, Context, CollisionEvidence
from .planner import Planner
from .retreat import (
    RetreatResult,
    auxiliary_directions,
    feasible_target,
    origin_retreat_direction,
    projected_progress,
    signal_is_clear,
    unit_direction,
)
from collision_guardian.holding import (
    HOLDING,
    HoldingEvidence,
)
from collision_guardian.legacy_hold import observer_for, hold_packet


class Interrupted(Exception):
    def __init__(self, diagnosis, evidence):
        self.diagnosis, self.evidence = diagnosis, evidence


class PhysicalStop(Exception):
    pass


class Adapter:
    def __init__(self, prim, native_move, native_pose, *, config=None,
                 legacy=None, planner_factory=Planner, endpoint_recovery=None):
        self.prim = prim
        self.native_move, self.native_pose = native_move, native_pose
        self.cfg = config or Config.from_env()
        self.legacy = legacy
        self.diagnoser = legacy.diagnoser if legacy is not None else GenericDiagnoser()
        self.planner_factory = planner_factory
        self.endpoint_recovery = endpoint_recovery
        self._carrying = self._verified_carrying = False
        self.current = None
        self.phase = 'PROGRAM'
        self.ceiling = None
        self.session = None
        self.last_alarm = 0
        self.transactions = self.command_id = self.steps_executed = 0
        self.window = deque(maxlen=self.cfg.stall_window)
        self.events = []
        self.hold_observer = observer_for(prim, legacy)
        self.cfg.out.mkdir(parents=True, exist_ok=True)
        self.state()
        
        prim.env.elapsed_steps = lambda: self.state()['native_step']

    def log(self, event, **fields):
        row = dict(event=event, monotonic_s=time.monotonic(), phase=self.phase, **fields)
        self.events.append(row)
        with (self.cfg.out/'avoidance.jsonl').open('a') as file:
            file.write(json.dumps(row, default=lambda x: np.asarray(x).tolist())+'\n')

    def state(self):
        packet = self.prim.env._client.call('env.avoidance_state', timeout_s=30)
        if packet.get('schema') != 'pyrua-avoidance-sensors-v1':
            raise RuntimeError('new avoidance env server/worker is required')
        if packet.get('detector') != self.cfg.detector:
            raise RuntimeError('agent and worker detector modes differ; no implicit fallback')
        if packet.get('horizon', self.cfg.horizon) != self.cfg.horizon:
            raise RuntimeError('adapter and native physical horizons differ')
        if self.cfg.detector == 'gmo-v2' and packet.get('status') != 'READY':
            raise RuntimeError('GMO_INPUT_UNAVAILABLE: '+str(packet.get('error')))
        if self.session != packet['session']:
            self.session = packet['session']
            self.last_alarm = 0
            self.transactions = 0
            self.window.clear()
        
        
        packet = dict(packet)
        packet['hold'] = hold_packet(self.hold_observer.evidence(packet))
        return packet

    def ended(self):
        env = self.prim.env
        return bool(
            getattr(env, 'terminated', False)
            or getattr(env, 'truncated', False)
            or getattr(env, 'episode_terminated', False)
            or getattr(env, 'episode_truncated', False)
        )

    def holding_evidence(self, packet=None) -> HoldingEvidence:
        packet = self.state() if packet is None else packet
        return self.hold_observer.evidence(packet)

    def holding(self):
        return self.holding_evidence().status == HOLDING

    def set_phase(self, phase):
        self.phase = phase
        self.prim.env._client.call('env.avoidance_phase', kwargs={'phase':phase}, timeout_s=30)

    @contextmanager
    def budget(self):
        old = self.ceiling
        n = self.state()['native_step']
        self.ceiling = min(self.cfg.horizon-self.cfg.completion_reserve, n+self.cfg.recovery_cap,
                           old if old is not None else self.cfg.horizon)
        try:
            yield
        finally:
            self.ceiling = old

    def before_step(self):
        if self.ended():
            raise PhysicalStop('ENVIRONMENT_TERMINATED')
        n = self.state()['native_step']
        if n >= (self.ceiling if self.ceiling is not None else self.cfg.horizon):
            raise PhysicalStop('RECOVERY_BUDGET_EXHAUSTED')

    def after_step(self):
        packet = self.state()
        self.steps_executed += 1
        if self.current is None or self.ended():
            return
        cur = np.asarray(self.prim._last_obs_eef_pos, float)
        self.window.append(cur.copy())
        diagnosis = evidence = None
        alert = packet.get('alert')
        n = packet['native_step']
        if self.cfg.detector == 'gmo-v2' and alert and alert['event_id'] > self.last_alarm:
            self.last_alarm = alert['event_id']
            evidence = dict(alert, detector='gmo-v2', native_step=n,
                            start=self.current['start'], goal=self.current['goal'],
                            original_goal=self.current['goal'], source=self.current['source'],
                            command_id=self.current['id'], eef=cur.tolist())
            if self.phase == 'PROGRAM':
                try:
                    forward, source = origin_retreat_direction(
                        self.current['start'], cur, packet.get('recent_motion_world'))
                except ValueError:
                    forward, source = np.zeros(3), 'unavailable'
                evidence.update(escape_direction_world=forward.tolist(),
                                escape_direction_source=source,
                                actual_displacement_world=(cur-np.asarray(self.current['start'])).tolist(),
                                direction_native_step=n)
            diagnosis = self.diagnoser.diagnose(Context(n,self.cfg.horizon,'TRANSPORT',
                                               collision=CollisionEvidence(**evidence)))
        elif (self.cfg.detector == 'motion' and len(self.window) == self.window.maxlen
              and np.linalg.norm(cur-self.window[0]) < self.cfg.stall_progress_m
              and np.linalg.norm(cur-self.current['goal']) > .035):
            evidence = dict(detector='encoder-progress', native_step=n,
                            start=self.current['start'], goal=self.current['goal'],
                            window_steps=len(self.window), tool_progress_m=float(np.linalg.norm(cur-self.window[0])))
            diagnosis = self.diagnoser.diagnose(Context(n,self.cfg.horizon,'TRANSPORT',
                movement_attempted=True, desired_xyz=self.current['goal'], achieved_xyz=cur,
                native_steps_advanced=n-self.current['step_start'], tool_motion=evidence['tool_progress_m']))
        if diagnosis is not None:
            self.log('DIAGNOSIS', diagnosis=diagnosis.as_dict(), evidence=evidence,
                     passive=self.cfg.passive)
            self.window.clear()
            if not self.cfg.passive and self.phase != 'RETREAT':
                raise Interrupted(diagnosis, evidence)

    def _raw_move(self, xyz, kwargs, *, final=False, pose=False):
        if self.ended():
            raise PhysicalStop('ENVIRONMENT_TERMINATED')
        
        
        
        options = {k:v for k,v in kwargs.items() if k in
                   ('gripper','step_clip','tol','action_scale')}
        options['max_steps'] = min(int(kwargs.get('max_steps',self.cfg.move_max_steps)),self.cfg.move_max_steps)
        if final:
            options.update(kwargs)
            options['max_steps'] = min(int(options['max_steps']),self.cfg.move_max_steps)
        function = self.native_pose if final and pose else self.native_move
        
        if not (final and pose):
            for k in ('target_pitch','pitch_step','yaw_step','ori_tol'):
                options.pop(k,None)
        from collision_guardian.bridge_motion import PROFILE, execute_segmented
        if self.phase == 'DETOUR' and self.state().get('motion_api') == PROFILE:
            return execute_segmented(self.prim, function, xyz, options,
                                     lambda: self.state()['native_step'])
        
        return function(self.prim,np.asarray(xyz,float).reshape(3).tolist(),**options)

    def _go(self, xyz, kwargs, *, final=False, pose=False,
            require_convergence=True):
        old = self.current
        self.current = dict(start=np.asarray(self.prim._last_obs_eef_pos,float).tolist(),
            goal=np.asarray(xyz,float).tolist(),source='recovery', id=self.command_id,
            step_start=self.state()['native_step'])
        self.window.clear()
        try:
            continuations = 0
            while True:
                segment_start = self.state()['native_step']
                result = self._raw_move(xyz,kwargs,final=final,pose=pose)
                residual = float(np.linalg.norm(np.asarray(xyz)-self.prim._last_obs_eef_pos))
                packet = self.state()
                progress = (
                    float(np.linalg.norm(np.asarray(xyz)-self.window[0])) - residual
                    if len(self.window) >= 2 else 0.0
                )
                self.log('RECOVERY_MOVE', target=xyz, residual_m=residual,
                         native_step=packet['native_step'],
                         continuation=continuations, last_window_progress_m=progress)
                if self.ended():
                    raise PhysicalStop('ENVIRONMENT_TERMINATED')
                if not require_convergence or residual < float(kwargs.get('tol', self.cfg.tolerance)):
                    break
                if (
                    continuations >= self.cfg.move_max_continuations
                    or packet['native_step'] <= segment_start
                    or progress < self.cfg.stall_progress_m
                    or (self.cfg.detector == 'gmo-v2' and not signal_is_clear(packet))
                ):
                    break
                continuations += 1
                self.log('RECOVERY_MOVE_CONTINUED', target=xyz, residual_m=residual,
                         native_step=packet['native_step'], continuation=continuations,
                         last_window_progress_m=progress)
                self.window.clear()
            if continuations:
                result = dict(result, steps_used=packet['native_step']-self.current['step_start'],
                              continuation_segments=continuations)
            if require_convergence and residual >= float(
                kwargs.get('tol', self.cfg.tolerance)
            ):
                raise RuntimeError('NOT_CONVERGED')
            if final and any(kwargs.get(k) is not None for k in ('target_pitch','target_yaw')):
                from scipy.spatial.transform import Rotation
                q=np.asarray(self.prim.env.raw_obs()['robot0_eef_quat'],float)
                matrix=Rotation.from_quat(q).as_matrix()
                measured=dict(target_pitch=float(np.arctan2(matrix[1,2],-matrix[2,2])),
                              target_yaw=float(np.arctan2(matrix[1,0],matrix[0,0])))
                for key,value in measured.items():
                    if kwargs.get(key) is None:continue
                    error=abs((float(kwargs[key])-value+np.pi)%(2*np.pi)-np.pi)
                    if error>float(kwargs.get('ori_tol',.05)):
                        raise RuntimeError('ORIENTATION_NOT_REACHED')
            
            
            
            return result
        finally:
            self.current = old

    def _retreat_geometry(self):
        
        
        sensors = self.state()
        try:
            packet = self.prim.env._client.call(
                'env.avoidance_geometry',
                timeout_s=30,
            )
        except Exception:
            packet = {}
        if not isinstance(packet, dict):
            packet = {}
        packet = dict(packet)
        packet['gmo_current'] = sensors.get('gmo_current') or {'available': False}
        return packet

    def _retreat_step(self, xyz, kwargs):
        options = dict(kwargs)
        options['max_steps'] = min(
            int(options.get('max_steps', self.cfg.move_max_steps)),
            self.cfg.retreat.per_segment_native_step_cap,
        )
        return self._go(
            xyz,
            options,
            final=False,
            pose=False,
            require_convergence=False,
        )

    def retreat(self, interrupted, kwargs, *, geometry=None):
        
        evidence = interrupted.evidence
        primary = evidence.get('escape_direction_world')
        if primary is None:
            primary = (
                np.asarray(evidence.get('goal', []), float)
                - np.asarray(evidence.get('start', []), float)
            )
        try:
            blocked_direction = unit_direction(primary)
        except ValueError:
            return RetreatResult(
                status='failed',
                requested_distance_m=0.0,
                projected_progress_m=0.0,
                auxiliary_distance_m=0.0,
                residual_to_requested_target_m=0.0,
                direction_source=evidence.get(
                    'escape_direction_source',
                    'unavailable',
                ),
                segments=[],
                signal_clear=False,
                termination_reason='RETREAT_DIRECTION_UNAVAILABLE',
                final_eef=np.asarray(
                    self.prim._last_obs_eef_pos, float
                ).tolist(),
            )
        direction = -blocked_direction
        start = np.asarray(self.prim._last_obs_eef_pos, float).copy()
        packet = geometry or self._retreat_geometry() or {}
        cfg = self.cfg.retreat
        requested = cfg.requested(True)
        minimum = cfg.minimum_projected(True)
        previous_count = None
        current_packet = packet.get('gmo_current') or {}
        if current_packet.get('sample_count') is not None:
            previous_count = int(current_packet['sample_count'])
        rows = []
        auxiliary_distance = 0.0
        escape_progress = 0.0
        escape_direction = direction
        final_signal_clear = False
        reason = 'RETREAT_NOT_CLEAR'
        self.log(
            'RETREAT_DIRECTION_SELECTED',
            direction=direction.tolist(),
            blocked_direction=blocked_direction.tolist(),
            source=evidence.get(
                'escape_direction_source',
                'blocked_command',
            ),
            requested_m=requested,
        )
        cumulative = 0.0
        while cumulative < requested - 1e-9:
            cumulative = min(requested, cumulative + cfg.segment_length_m)
            target, limit = feasible_target(
                start,
                direction,
                cumulative,
                packet,
            )
            if limit is not None:
                reason = limit
                break
            before = np.asarray(self.prim._last_obs_eef_pos, float).copy()
            self._retreat_step(target, kwargs)
            after = np.asarray(self.prim._last_obs_eef_pos, float).copy()
            packet = self._retreat_geometry() or packet
            current = packet.get('gmo_current') or {}
            sample_count = current.get('sample_count')
            progress = projected_progress(start, after, direction)
            signal_clear = (
                self.cfg.detector != 'gmo-v2'
                if not (packet.get('gmo_current') or {}).get('available')
                else signal_is_clear(
                    packet,
                    previous_sample_count=previous_count,
                )
            )
            row = dict(
                index=len(rows) + 1,
                requested_cumulative_m=float(cumulative),
                start=before.tolist(),
                target=target.tolist(),
                end=after.tolist(),
                projected_progress_m=float(progress),
                moved_m=float(np.linalg.norm(after - before)),
                signal_clear=bool(signal_clear),
                sample_count=sample_count,
                vertical_target_clamped=bool(
                    not np.allclose(target, start + direction * cumulative)
                ),
            )
            rows.append(row)
            self.log('RETREAT_SEGMENT', **row)
            if sample_count is not None:
                previous_count = int(sample_count)
            if progress >= minimum and signal_clear:
                final_signal_clear = True
                escape_progress = progress
                reason = 'RETREAT_CLEAR'
                break
            if np.linalg.norm(after - before) <= 1e-5:
                break
        if not final_signal_clear and not (
            packet.get('gmo_current') or {}
        ).get('available') and self.cfg.detector != 'gmo-v2':
            
            
            progress = projected_progress(
                start,
                self.prim._last_obs_eef_pos,
                direction,
            )
            if progress >= minimum:
                final_signal_clear = True
                escape_progress = progress
                reason = 'RETREAT_CLEAR'
        if not final_signal_clear:
            
            for alternative in auxiliary_directions(
                direction,
                attempts=cfg.local_direction_attempts,
            ):
                alternative_start = np.asarray(self.prim._last_obs_eef_pos, float).copy()
                cumulative = 0.0
                while cumulative < requested - 1e-9:
                    cumulative = min(requested, cumulative + cfg.segment_length_m)
                    target, limit = feasible_target(
                        alternative_start, alternative, cumulative, packet,
                    )
                    if limit is not None:
                        break
                    before = np.asarray(self.prim._last_obs_eef_pos, float).copy()
                    try:
                        self._retreat_step(target, kwargs)
                    except PhysicalStop:
                        raise
                    except Exception as exc:
                        self.log('RETREAT_ALTERNATIVE_ERROR', error=str(exc)[:200])
                        break
                    after = np.asarray(self.prim._last_obs_eef_pos, float).copy()
                    moved = float(np.linalg.norm(after - before))
                    auxiliary_distance += moved
                    packet = self._retreat_geometry() or {}
                    current = packet.get('gmo_current') or {}
                    sample_count = current.get('sample_count')
                    signal_clear = signal_is_clear(packet, previous_sample_count=previous_count)
                    if not current.get('available') and self.cfg.detector != 'gmo-v2':
                        signal_clear = True
                    alternative_progress = projected_progress(alternative_start, after, alternative)
                    row = dict(
                        index=len(rows) + 1, direction='auxiliary',
                        escape_direction_world=alternative.tolist(),
                        requested_cumulative_m=cumulative,
                        start=before.tolist(), target=target.tolist(), end=after.tolist(),
                        projected_progress_m=projected_progress(start, after, direction),
                        escape_projected_progress_m=alternative_progress,
                        moved_m=moved, signal_clear=signal_clear, sample_count=sample_count,
                    )
                    rows.append(row)
                    self.log('RETREAT_SEGMENT', **row)
                    if sample_count is not None:
                        previous_count = int(sample_count)
                    if alternative_progress >= minimum and signal_clear:
                        final_signal_clear = True
                        escape_progress, escape_direction = alternative_progress, alternative
                        reason = 'RETREAT_AUXILIARY_CLEAR'
                        break
                    if moved <= 1e-5:
                        break
                if final_signal_clear:
                    break
        if not final_signal_clear and self.cfg.detector == 'gmo-v2' and not (
            packet.get('gmo_current') or {}
        ).get('available'):
            reason = 'GMO_CURRENT_UNAVAILABLE'
        final = np.asarray(self.prim._last_obs_eef_pos, float)
        progress = projected_progress(start, final, direction)
        result = RetreatResult(
            status='clear' if final_signal_clear else 'failed',
            requested_distance_m=requested,
            projected_progress_m=float(progress),
            auxiliary_distance_m=float(auxiliary_distance),
            residual_to_requested_target_m=float(
                max(0.0, requested - progress)
            ),
            direction_source=evidence.get(
                'escape_direction_source',
                'blocked_command',
            ),
            segments=rows,
            signal_clear=bool(final_signal_clear),
            termination_reason=reason,
            final_eef=final.tolist(),
            escape_projected_progress_m=float(escape_progress),
            escape_direction_world=escape_direction.tolist(),
        )
        self.log(
            'RETREAT_CLEAR' if final_signal_clear else 'RETREAT_FAILED',
            **result.as_dict(),
        )
        return result

    def recover(
        self,
        interrupted,
        xyz,
        kwargs,
        pose,
        route_validator=None,
        endpoint_refresher=None,
        resume_vla_after_retreat=False,
    ):
        if self.transactions >= self.cfg.max_events:
            self.log('AVOIDANCE_DECLINED',reason='MAX_RECOVERY_EVENTS')
            return dict(status='failed',reason='MAX_RECOVERY_EVENTS')
        event_id = interrupted.evidence.get('event_id')
        if event_id is not None:
            try:
                self.prim.env._client.call(
                    'env.avoidance_ack',
                    kwargs={'event_id': int(event_id)},
                    timeout_s=30,
                )
            except Exception as exc:
                self.log(
                    'AVOIDANCE_ACK_FAILED',
                    event_id=event_id,
                    error_type=type(exc).__name__,
                )
        self.transactions += 1
        event_out = self.cfg.out/self.session/('collision_%03d' % self.transactions)
        event_out.mkdir(parents=True,exist_ok=False)
        packet = self.state()
        hold_evidence = self.holding_evidence(packet)
        self._verified_carrying = hold_evidence.status == HOLDING
        requested_carry = (float(kwargs.get('gripper',-1.)) > 0
                           and float(self.prim._last_obs_gripper) > .003)
        self._carrying = self._verified_carrying
        if requested_carry and not self._verified_carrying:
            self.log('HOLD_UNCERTAIN_CONTINUE',
                     gripper_command=float(kwargs['gripper']),
                     finger_gap_m=float(self.prim._last_obs_gripper),
                     payload_envelope='fixed-original-tool-ignore-holding-v1')
        direction = np.asarray(interrupted.evidence.get('escape_direction_world',
            np.asarray(interrupted.evidence['goal'])-np.asarray(interrupted.evidence['start'])), float)
        length = float(np.linalg.norm(direction))
        if length < 1e-6:
            self.log('AVOIDANCE_DECLINED', reason='RETREAT_DIRECTION_UNAVAILABLE',
                     native_step=self.state()['native_step'])
            return dict(status='failed',reason='RETREAT_DIRECTION_UNAVAILABLE')
        outcome = dict(status='failed',reason='CANDIDATES_EXHAUSTED',attempts=[])
        self.log('AVOIDANCE_BEGIN', trigger=interrupted.diagnosis.code, event_id=self.transactions,
                 native_step=self.state()['native_step'])
        try:
            with self.budget():
                self.set_phase('RETREAT')
                cur = np.asarray(self.prim._last_obs_eef_pos,float)
                self.log('RETREAT_BEGIN', start=cur)
                retreat = self.retreat(interrupted, kwargs)
                outcome['retreat'] = retreat.as_dict()
                if retreat.status != 'clear':
                    return dict(
                        status='failed',
                        reason=retreat.termination_reason,
                        retreat=retreat.as_dict(),
                    )
                self.log(
                    'RETREAT_FINISH',
                    eef=self.prim._last_obs_eef_pos,
                    retreat=retreat.as_dict(),
                )
                if resume_vla_after_retreat:
                    
                    
                    outcome.update(status='recovered', reason=None,
                                   recovered_by='retreat_then_vla', endpoint_reached=False)
                else:
                    if endpoint_refresher is not None:
                        xyz = np.asarray(endpoint_refresher(), float).reshape(3)
                        if not np.isfinite(xyz).all():
                            raise RuntimeError('TARGET_MOVED_ENDPOINT_INVALID')
                        self.log(
                            'ENDPOINT_REFRESHED',
                            target=xyz.tolist(),
                            native_step=self.state()['native_step'],
                        )
                    self.set_phase('DETOUR')
                    planner = self.planner_factory(self.prim,event_out)
                    feedback = []
                    for mode in ('over','left','right'):
                        attempt = dict(mode=mode, executed=False)
                        outcome['attempts'].append(attempt)
                        try:
                            points = planner.propose(mode,np.asarray(xyz,float),feedback,self._carrying)
                            attempt.update(executed=True,waypoints=[p.tolist() for p in points])
                            if route_validator is not None:
                                route = [
                                    np.asarray(self.prim._last_obs_eef_pos, float).tolist(),
                                    *[np.asarray(point, float).tolist() for point in points],
                                    np.asarray(xyz, float).tolist(),
                                ]
                                attempt['route_validation'] = route_validator(
                                    route, planner
                                )
                            self.log('DETOUR_BEGIN', mode=mode, waypoints=points)
                            for point in points:
                                self._go(point,kwargs)
                            result = self._go(xyz,kwargs,final=True,pose=pose)
                            attempt['status'] = 'recovered'
                            outcome.update(status='recovered',reason=None,recovered_by=mode,
                                           final_dist_m=result.get('final_dist_m'))
                            break
                        except Interrupted:
                            attempt.update(status='failed',reason='RECONTACT_OR_STALL')
                        except PhysicalStop:
                            raise
                        except Exception as exc:
                            attempt.update(status='failed',reason=str(exc)[:200])
                        feedback.append(dict(attempt))
                        self.log('DETOUR_REJECTED', **attempt)
        except PhysicalStop as exc:
            outcome.update(status='episode_ended' if self.ended() else 'failed',reason=str(exc))
        except Exception as exc:
            outcome.update(
                status='failed',
                reason=getattr(exc, 'reason', None)
                or 'RETREAT_OR_SENSOR_FAILURE',
                detail=str(exc)[:200],
            )
        finally:
            try:
                self.set_phase('PROGRAM')
            except Exception as exc:
                outcome.update(status='failed',reason='SENSOR_PHASE_RESET_FAILED',detail=str(exc)[:200])
        self.log('AVOIDANCE_FINISH', result=outcome,native_step=self.state()['native_step'])
        (event_out/'SUMMARY.json').write_text(json.dumps(outcome,indent=2))
        return outcome

    def motion(self, native, xyz, kwargs, pose=False):
        goal = json.loads(xyz) if isinstance(xyz,str) else xyz
        goal = np.asarray(goal,float).reshape(3)
        if not np.isfinite(goal).all():
            raise ValueError('motion target must contain three finite world coordinates')
        packet = self.state()
        alert = packet.get('alert')
        self.last_alarm = max(self.last_alarm,alert['event_id'] if alert else 0)
        self.command_id += 1
        self.current = dict(start=np.asarray(self.prim._last_obs_eef_pos,float).tolist(),
            goal=goal.tolist(),source='move_pose' if pose else 'move_to',
            id=self.command_id,step_start=packet['native_step'])
        self.window.clear()
        try:
            return native(self.prim,xyz,**kwargs)
        except Interrupted as alarm:
            if self.endpoint_recovery is None:
                recovery = self.recover(alarm,goal.tolist(),kwargs,pose)
            else:
                recovery = self.endpoint_recovery(self,alarm,goal.tolist(),kwargs,pose)
            result = dict(name='move_pose' if pose else 'move_to',target_xyz=goal.tolist(),
                final_eef_pos=np.asarray(self.prim._last_obs_eef_pos).tolist(),
                final_dist_m=float(np.linalg.norm(goal-self.prim._last_obs_eef_pos)),
                avoidance=recovery,libero_terminated=self.ended(),
                steps_used=self.state()['native_step']-packet['native_step'])
            if self.legacy is not None:
                self.legacy.last_move = result
            return result
        except PhysicalStop as exc:
            return dict(name='move_pose' if pose else 'move_to',avoidance=dict(status='stopped',reason=str(exc)),
                        final_dist_m=float(np.linalg.norm(goal-self.prim._last_obs_eef_pos)),
                        libero_terminated=self.ended())
        finally:
            self.current = None
