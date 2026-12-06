import os

from recovery_budget import RecoveryBudgetExceeded, RecoveryFailed
from target_matching import primitive_upper_steps


def run_collision_l3(g, event, boundary, advance=None):
    if os.environ.get('GD_LLM_FINAL_ENABLED', '0') != '1':
        raise RecoveryFailed('collision L3 is disabled')
    start = int(g.api.steps())
    result = dict(status='failed', reason='COLLISION_SERVICE_ERROR')
    reply = {}
    g._recovery.emit('L3_COLLISION_BEGIN', event_id=event['event_id'],
                     original_goal=event.get('original_goal'), retreat=boundary.get('retreat'))
    try:
        if boundary.get('status') != 'retreat_finished':
            result = boundary
            return result
        if getattr(g.api, 'done', False) or g.api.physical_stopped:
            result = dict(status='episode_ended', reason='ENVIRONMENT_TERMINATED')
            return result
        if g.api.available_steps() < primitive_upper_steps('move', .5):
            result = dict(status='failed', reason='EXEC_BUDGET')
            return result
        reply, _ = g.api._call('collision_next', geometry_valid=True, decision='plan')
        while reply.get('status') == 'move_required':
            continued = advance(reply)
            if continued is not None:
                result = continued
                return result
            reply, _ = g.api._call('collision_next', geometry_valid=True)
        result = reply
        return result
    except RecoveryBudgetExceeded:
        result = dict(status='failed', reason='EXEC_BUDGET')
        return result
    except RecoveryFailed as exc:
        result = dict(status='failed', reason=str(exc))
        return result
    except (RuntimeError, ValueError) as exc:
        result = dict(status='failed', reason='COLLISION_SERVICE_ERROR', error_type=type(exc).__name__)
        return result
    finally:
        summary = dict(event_id=event['event_id'], original_goal=event.get('original_goal'),
                       retreat=boundary.get('retreat'), attempts=[])
        summary.update(result.get('collision_summary') or reply.get('collision_summary') or {})
        if result.get('status') == 'failed':
            summary['attempts'] = [dict(a, status='interrupted', reason=result.get('reason'))
                if a.get('status') is None else a for a in summary['attempts']]
        summary.update(status=result.get('status'), reason=result.get('reason'),
                       residual=result.get('residual'), physical_steps=int(g.api.steps())-start,
                       remaining_total_steps=g.api.total_horizon-int(g.api.steps()))
        resolved = result.get('status') in ('recovered', 'placement_contact_continued',
                                           'placement_contact_episode_ended', 'episode_ended')
        g._collision_l3_handoff = None if resolved else summary
        g._recovery.emit('L3_COLLISION_END', **summary)
