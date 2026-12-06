import os
import numpy as np

from diagnostic_core import CollisionEvidence
from recovery_budget import RecoveryBudgetExceeded, RecoveryFailed
from recovery_handoff import OnlineRecoveryHandoff
from collision_l3 import run_collision_l3


PLACEMENT_CONTACT = 'PLACEMENT_CONTACT_POSSIBLE'


class PlacementResumeInterrupted(Exception):
    pass


class CollisionGeometryInvalidated(RecoveryFailed):
    pass


class CollisionGeometry:
    def __init__(self, guardian):
        self.g = guardian

    def placement_contact(self):
        g = self.g
        if g._pose_open:
            return False
        verdict = g._measure_hold()
        code = getattr(verdict, 'code', None)
        if code == PLACEMENT_CONTACT:
            g._last_hold = verdict
            return True
        g._recovery.emit('COLLISION_DIAGNOSIS_NOT_A_GATE', diagnosis=code)
        return False

    def signature(self):
        attached = not self.g._pose_open
        return dict(holding=attached, payload_mode='FIXED_TOOL',
                    geometry_valid=True, foot=.04, h=.02,
                    envelope=dict(radius=.05, xy_padding=.082, down=.02, up=.07),
                    source='fixed tool size; omit OBBs containing current EEF from planner input')


class CollisionSkill:
    def __init__(self, guardian):
        self.g = guardian
        self.geometry = CollisionGeometry(guardian)
        self.active = False
        self._placement_resuming = False
        self._geometry_revision = 0
        self._entry_revision = None
        self._entry_open = None
        self._l3_entered = False

    def clear(self, reason):
        self._geometry_revision += 1
        self.g.api._call('collision_clear_payload', reason=reason)

    def _check_geometry_lifecycle(self):
        if (self._entry_revision != self._geometry_revision
                or self._entry_open != self.g._pose_open):
            raise CollisionGeometryInvalidated('PAYLOAD_GEOMETRY_INVALIDATED')

    def _resume_placement(self, event, motion, *, detour_active=False):
        g = self.g
        start = int(g.api.steps())
        result = dict(status='failed', reason='PLACEMENT_CONTACT_UNRESOLVED')
        g._recovery.emit('PLACEMENT_CONTACT_RECOGNIZED', event_id=event['event_id'],
                         diagnosis=getattr(g._last_hold, 'code', None))
        try:
            if detour_active:
                g.api._call('collision_cancel', reason=PLACEMENT_CONTACT)
            if g.api.done:
                result = dict(status='placement_contact_episode_ended', reason='ENVIRONMENT_TERMINATED')
                return result
            region = getattr(getattr(g, '_goal', None), 'current', None)
            valid_region = (region is not None and region.relation in ('ON', 'IN')
                            and len(region.center) == len(region.size) == 2
                            and np.isfinite([*region.center, *region.size, region.surface_z,
                                             region.confidence]).all()
                            and min(region.size) > 0 and region.confidence >= .7)
            if (g.api.physical_stopped or g._pose_open or not g._holding_evidence
                    or not getattr(g, '_transport_phase', False) or not valid_region):
                result['reason'] = 'PLACEMENT_CONTACT_CONTEXT_UNAVAILABLE'
                return result
            if motion is None or motion.get('operation') != 'move':
                result['reason'] = 'PLACEMENT_CONTACT_UNSUPPORTED_MOTION'
                return result
            if motion.get('placement_resume_used'):
                result['reason'] = 'PLACEMENT_CONTACT_RESUME_ALREADY_USED'
                return result
            if motion['remaining_steps'] < 60:
                result['reason'] = 'PLACEMENT_CONTACT_COMMAND_BUDGET'
                return result
            g.api._check('move', .5)
            motion['placement_resume_used'] = True
            g._recovery.emit('PLACEMENT_CONTACT_RESUME', event_id=event['event_id'],
                goal=np.asarray(motion['goal']).tolist(),
                rotation=None if motion['rotation'] is None else np.asarray(motion['rotation']).tolist(),
                seconds=.5, max_native_steps=60, original_remaining_steps=motion['remaining_steps'])
            self._placement_resuming = True
            try:
                residual = g.api.move_bounded(motion['goal'], rotation=motion['rotation'],
                                               seconds=.5, arm=motion['arm'])
            finally:
                self._placement_resuming = False
            result['residual'] = float(residual)
            if g.api.done:
                result.update(status='placement_contact_episode_ended', reason='ENVIRONMENT_TERMINATED')
                return result
            self._check_geometry_lifecycle()
            result.update(status='placement_contact_continued', reason='ORIGINAL_PROGRAM_CONTINUES')
            return result
        except CollisionGeometryInvalidated:
            result['reason'] = 'PAYLOAD_GEOMETRY_INVALIDATED'
            return result
        except PlacementResumeInterrupted:
            result['reason'] = 'PLACEMENT_CONTACT_REPEATED_ALARM'
            return result
        except RecoveryBudgetExceeded:
            result['reason'] = 'PLACEMENT_CONTACT_EXEC_BUDGET'
            return result
        except (RuntimeError, ValueError, RecoveryFailed) as exc:
            result['reason'] = 'PLACEMENT_CONTACT_SERVICE_ERROR'
            result['error_type'] = type(exc).__name__
            return result
        finally:
            self._placement_resuming = False
            g._recovery.emit('PLACEMENT_CONTACT_RESULT', event_id=event['event_id'],
                consumed_native_steps=int(g.api.steps())-start, **result)

    def recover(self, event, motion=None):
        g = self.g
        reason = 'CALLER_ABORTED'
        self.active = True
        self._l3_entered = False
        g._collision_l3_handoff = None
        self._entry_revision = self._geometry_revision
        self._entry_open = g._pose_open
        try:
            with g._recovery.transaction('GMO_COLLISION_ALARM', cap=650):
                if self.geometry.placement_contact():
                    result = self._resume_placement(event, motion)
                    reason = result['reason']
                    return result
                signature = self.geometry.signature()
                if signature is None:
                    reason = 'PAYLOAD_GEOMETRY_UNAVAILABLE'
                    self.clear(reason)
                    return dict(status='failed', reason=reason)
                self._check_geometry_lifecycle()
                g._recovery.emit('COLLISION_GEOMETRY_ASSUMED', payload_mode=signature['payload_mode'],
                    geometry_source=signature.get('source'),
                    template_points=len(signature.get('payload_local_points', [])))
                def advance(reply, defer_placement=False):
                    g.api.move_bounded(reply['xyz'], rotation=reply.get('rotation'), seconds=float(reply['seconds']))
                    self._check_geometry_lifecycle()
                    if self.geometry.placement_contact():
                        if defer_placement:return dict(placement_pending=True)
                        return self._resume_placement(event, motion, detour_active=True)

                g._recovery.emit('L2_COLLISION_RETREAT_BEGIN', event_id=event['event_id'])
                reply = {}; placement_pending = False
                try:
                    reply, _ = g.api._call('collision_start', evidence=event, signature=signature)
                    while reply.get('status') == 'move_required':
                        if advance(reply, defer_placement=True) is not None:
                            placement_pending = True
                            break
                        reply, _ = g.api._call('collision_next', geometry_valid=True)
                finally:
                    g._recovery.emit('L2_COLLISION_RETREAT_END', event_id=event['event_id'],
                        status='placement_contact' if placement_pending else reply.get('status','interrupted'),
                        retreat=reply.get('retreat'))
                if placement_pending:
                    result = self._resume_placement(event, motion, detour_active=True)
                    reason = result['reason']
                    return result
                if reply.get('status') == 'retreat_finished':
                    if os.environ.get('GD_LLM_FINAL_ENABLED', '0') == '1':
                        self._l3_entered = True
                        reply = run_collision_l3(g, event, reply, advance)
                    else:
                        reply, _ = g.api._call('collision_next', geometry_valid=True, decision='resume_native')
                reason = reply.get('reason', reply.get('status', 'UNRESOLVED'))
                g._recovery.emit('COLLISION_RECOVERY_RETURNED', status=reply.get('status'), reason=reply.get('reason'))
                return reply
        except CollisionGeometryInvalidated:
            reason = 'PAYLOAD_GEOMETRY_INVALIDATED'
            return dict(status='failed', reason=reason)
        except RecoveryBudgetExceeded:
            reason = 'EXEC_BUDGET'
            return dict(status='failed', reason=reason)
        except (RuntimeError, ValueError, RecoveryFailed) as exc:
            reason = 'COLLISION_SERVICE_ERROR'
            g._recovery.emit(reason, error_type=type(exc).__name__)
            return dict(status='failed', reason=reason)
        finally:
            try:
                g.api._call('collision_cancel', reason=reason)
            except RuntimeError as exc:
                g._recovery.emit('COLLISION_CANCEL_ERROR', error_type=type(exc).__name__)
            finally:
                self.active = False
                self._entry_revision = self._entry_open = None

    def handle(self, event, goal=None, rotation=None, motion=None):
        g = self.g
        final = event.get('original_goal') or goal
        residual = lambda: float(np.linalg.norm(np.asarray(g.api.eef())-np.asarray(final))) if final is not None else None
        if self._placement_resuming:
            g._recovery.emit('PLACEMENT_CONTACT_RESUME_INTERRUPTED', event_id=event['event_id'])
            raise PlacementResumeInterrupted()
        if self.active:
            return residual()
        diagnose=getattr(g,'_diagnose_collision',None)
        diagnosis = (diagnose(event) if diagnose is not None else
                     g._diagnose('GRASP' if g._pose_open else 'TRANSPORT', collision=CollisionEvidence(**event)))
        if diagnosis.action == 'RECOVER_COLLISION' and g._actions_enabled:
            result = self.recover(event, motion) if motion is not None else self.recover(event)
        else:
            result = dict(status='failed', reason=diagnosis.code)
        if result.get('status') in ('recovered', 'resume_native'):
            return residual()
        if result.get('status') in ('placement_contact_continued', 'placement_contact_episode_ended'):
            return result.get('residual', residual())
        enabled = os.environ.get('GD_LLM_FINAL_ENABLED') == '1'
        if not enabled and not g.api.physical_stopped and not g.api.done and g.api.remaining() > 0:
            g._recovery.emit('COLLISION_RESUME_NATIVE', event_id=event['event_id'],
                             reason=result.get('reason'), residual=residual())
            return residual()
        if enabled and not self._l3_entered and not g.api.physical_stopped and not g.api.done:
            self._l3_entered = True
            result = run_collision_l3(g, event, result)
        g._online_handoff_reason = 'COLLISION_' + str(result.get('reason', 'UNRESOLVED'))
        if (os.environ.get('GD_LLM_FINAL_ENABLED') == '1' and not getattr(g, '_llm_final_called', False)
                and not g.api.physical_stopped and not g.api.done
                and g.api.total_horizon-int(g.api.steps()) >= 80):
            raise OnlineRecoveryHandoff(g._online_handoff_reason)
        raise RecoveryFailed(g._online_handoff_reason)
