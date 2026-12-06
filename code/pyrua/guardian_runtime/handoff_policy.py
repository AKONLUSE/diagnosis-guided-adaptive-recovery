
UNKNOWN_DIAGNOSES = {'HOLD_UNOBSERVABLE', 'PLACEMENT_UNOBSERVABLE'}
UNKNOWN_BOUNDARIES = 3


def planner_exit_reason(result, max_turns):
    if getattr(result, 'error', None):
        return None  
    finish = getattr(result, 'finish_result', None)
    if finish is not None:
        if isinstance(finish, dict) and finish.get('status') in ('failure', 'stuck'):
            return 'MAIN_PLANNER_DECLARED_UNRESOLVED'
        return None
    turns = (getattr(result, 'stats', None) or {}).get('turns_used', 0)
    if isinstance(turns, (int,float)) and not isinstance(turns, bool) and turns > 0:
        if max_turns > 0 and turns >= max_turns:
            return 'MAIN_PLANNER_TURN_LIMIT'
        
        
        return 'MAIN_PLANNER_ENDED_WITHOUT_FINISH'
    return None


def handoff_admission(public, status, ceiling, now):
    if ceiling is not None:
        return 'OLD_RECOVERY_TRANSACTION_ACTIVE'
    if public.get('owner') != 'BRIDGE':
        return 'OWNER_NOT_BRIDGE'
    if public.get('terminated'):
        return 'NATIVE_STREAM_STOPPED'
    if public['horizon']-public['steps'] < 230:
        return 'INSUFFICIENT_AGENT_BUDGET'
    if now >= public['deadline']:
        return 'WALL_CLOCK_EXPIRED'
    if not status.get('can_enter'):
        return status.get('reason') or 'AGENT_UNAVAILABLE'
    return None


class ObservationStreak:
    def __init__(self):
        self.key = None
        self.last_step = None
        self.count = 0

    def reset(self):
        self.key, self.last_step, self.count = None, None, 0

    def update(self, events, native_step, target):
        if self.key is not None and self.key[1] != target:
            self.reset()
        diagnoses = [(i, e) for i, e in enumerate(events) if e.get('code') == 'DIAGNOSIS']
        index, diagnosis = diagnoses[-1] if diagnoses else (-1, {})
        if any(e.get('code') in ('REGRASP_RESULT', 'GEOMETRY_GRASP_RESULT', 'RESUME_MOVE')
               and e.get('success') for e in events[index+1:]):
            self.reset()
            return None
        if not diagnoses:
            return None
        code = diagnosis.get('diag')
        if code not in UNKNOWN_DIAGNOSES:
            self.reset()
            return None
        
        
        reading = next((e for e in reversed(events[:index])
                        if e.get('code') in ('GUARDIAN_FRESH_PERCEPTION',
                                            'GUARDIAN_FRESH_PERCEPTION_UNAVAILABLE',
                                            'GUARDIAN_FRESH_RESULT_INVALIDATED')), None)
        if (reading is None or reading.get('code') != 'GUARDIAN_FRESH_PERCEPTION'
                or reading.get('native_step') != native_step):
            self.reset()
            return None
        key = (code, target)
        if key != self.key:
            self.key, self.last_step, self.count = key, None, 0
        if native_step == self.last_step:
            return None  
        self.last_step = native_step
        self.count += 1
        return 'PERSISTENT_'+code if self.count >= UNKNOWN_BOUNDARIES else None
