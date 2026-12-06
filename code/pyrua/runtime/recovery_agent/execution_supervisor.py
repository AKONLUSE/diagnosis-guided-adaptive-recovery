
import re
import numpy as np


class ActionPostconditionFailed(Exception):
    def __init__(self, report):
        self.report = report
        super().__init__(report['code'] + ': ' + report['instruction'])


def motion_profile(name='free', distance=0.):
    profiles = {
        'free': (.020, .012, .15, .08, .050),
        'approach': (.006, .004, .12, .08, .018),
        'lift': (.008, .005, .12, .08, .008),
        'carry': (.010, .006, .12, .08, .012),
        'placement': (.005, .003, .10, .06, .005),
        'retreat': (.003, .0015, .12, .08, .005),
        'contact': (.004, .002, .12, .08, .004),
    }
    if name not in profiles:raise ValueError('unknown motion profile')
    outer, inner, angle, inner_angle, speed = profiles[name]
    minimum = .70*float(distance) if name == 'retreat' else 0.
    return dict(name=name,position_tolerance_m=outer,rotation_tolerance_rad=angle,
                min_displacement_m=minimum,control=dict(position_tolerance_m=inner,
                    rotation_tolerance_rad=inner_angle,min_displacement_m=minimum,
                    max_translation_step_m=speed))


def motion_postcondition(requested, actual, before, target_rotation=None,
                         actual_rotation=None, controller_status=None, profile=None):
    position = float(np.linalg.norm(np.asarray(requested)-actual))
    displacement = float(np.linalg.norm(np.asarray(actual)-before))
    angle = 0.
    if target_rotation is not None:
        relative = np.asarray(target_rotation) @ np.asarray(actual_rotation).T
        angle = float(np.arccos(np.clip((np.trace(relative)-1)/2, -1., 1.)))
    profile = profile or motion_profile()
    position_tolerance = profile['position_tolerance_m']
    angle_tolerance = profile['rotation_tolerance_rad']
    minimum = profile.get('min_displacement_m', 0.)
    interrupted = controller_status in ('PAYLOAD_LOST','PAYLOAD_UNCERTAIN','PAYLOAD_SLIP')
    reached = position <= position_tolerance and angle <= angle_tolerance and displacement >= minimum and not interrupted
    code = 'ARRIVED' if reached else ('MOTION_STALLED' if displacement < .003 or
                                    controller_status == 'STALLED' else 'MOTION_NOT_REACHED')
    if interrupted:code=controller_status
    return dict(code=code, reached=reached, position_error_m=position,
                rotation_error_rad=angle, actual_displacement_m=displacement,
                position_tolerance_m=position_tolerance, rotation_tolerance_rad=angle_tolerance,
                minimum_displacement_m=minimum,profile=profile['name'],
                controller_status=controller_status,
                instruction=('Postcondition satisfied.' if reached else
                    'Dependent close/place commands were interrupted. Use the actual pose. '
                    'Inspect contact and reachability; shorten or change the approach. '
                    'For a stall, use a measured short retreat, preserving cargo; '
                    'do not repeat the same blocked destination.'))


class ProgressSupervisor:
    
    def __init__(self):
        self.seen_information = set()
        self.interface_repairs = {}
        self.failures = {}
        self.idle = 0
        self.information_rounds = 0
        self.replanned = False
        self.best_approach_distance = None

    def update(self, commands, information, error=None, failure=None, before=None, after=None, skills=None):
        novel = set(information)-self.seen_information
        self.seen_information.update(information)
        moved = any(c.get('postcondition', {}).get('reached', False) and
                    c.get('postcondition', {}).get('actual_displacement_m',0.) >= .003 and
                    c.get('end_step',0)>c.get('start_step',0)
                    for c in commands)
        goal_progress = False
        approach_progress = False
        if before is not None and after is not None:
            old = (before.get('holding') or {}).get('status')
            new = (after.get('holding') or {}).get('status')
            goal_progress = (new == 'HOLD_VERIFIED_BY_MOTION' and old != new) or (
                after.get('completion_verified',False) and not before.get('completion_verified',False))
            bp,ap=before.get('placement') or {},after.get('placement') or {}
            goal_progress |= any(ap.get(k,False) and not bp.get(k,False) for k in (
                'footprint_within_boundary','support_geometry_consistent','detached_from_tool','stable_across_distinct_steps'))
            
            
            old_offset=(before.get('holding') or {}).get('measured_object_to_tool_offset_world')
            new_offset=(after.get('holding') or {}).get('measured_object_to_tool_offset_world')
            if (old_offset is not None and new_offset is not None and
                    after.get('identity',{}).get('status')=='LIKELY_TARGET' and
                    new not in ('HOLD_VERIFIED_BY_MOTION','HOLD_INFERRED_OCCLUDED')):
                old_distance=float(np.linalg.norm(old_offset));new_distance=float(np.linalg.norm(new_offset))
                if self.best_approach_distance is None:self.best_approach_distance=old_distance
                approach_progress=moved and new_distance<self.best_approach_distance-.008
                self.best_approach_distance=min(self.best_approach_distance,new_distance)
            if new=='HOLD_VERIFIED_BY_MOTION':self.best_approach_distance=None
        goal_progress |= any(s.get('effect_verified',False) for s in (skills or []))
        signature = (failure or {}).get('code')
        if signature:
            
            last = next((c for c in reversed(commands) if c.get('op') == 'move'), {})
            xyz = last.get('requested', {}).get('xyz', [])
            signature += ':' + str(tuple(np.round(np.asarray(xyz)/.03).astype(int)))
            self.failures[signature] = self.failures.get(signature, 0)+1
        error_kind = (error or '').split(':', 1)[0].split('.')[-1]
        repair = error_kind in ('TypeError','AttributeError','KeyError','IndexError','NameError','ValueError')
        error_key = re.sub(r'[-+]?\d+(?:\.\d+)?', '#', error or '')[:180]
        repair_credit = repair and self.interface_repairs.get(error_key, 0)<1
        if repair_credit:self.interface_repairs[error_key] = 1
        if goal_progress and not failure:
            self.idle=0; self.information_rounds=0
            kind='SUBGOAL_EFFECT_VERIFIED'
        elif approach_progress and not failure:
            self.idle=0;self.information_rounds=0
            kind='MEASURED_APPROACH_PROGRESS'
        elif moved and not failure:
            
            self.idle+=1; self.information_rounds=0
            kind='MOTION_ONLY_PROGRESS'
        elif novel and self.information_rounds<4:
            self.information_rounds+=1; kind='NEW_SENSOR_INFORMATION'
        elif repair_credit:
            kind='INTERFACE_REPAIR'
        else:
            self.idle+=1; kind='REPEATED_NO_PROGRESS'
        repeats=self.failures.get(signature,0)
        replan=(self.idle>=3 or repeats>=2) and not self.replanned
        if replan:
            self.replanned=True;self.idle=0;self.failures.clear()
        stop=self.replanned and (self.idle>=3 or repeats>=4) and not replan
        return dict(kind=kind,new_information=len(novel),idle_rounds=self.idle,
                    physical_motion=moved,subgoal_effect_verified=bool(goal_progress),
                    approach_progress=bool(approach_progress),best_approach_distance_m=self.best_approach_distance,
                    repeated_failure_count=repeats,replan=replan,stop=stop,
                    instruction=('Discard the remaining local plan and stale derived coordinates. '
                      'Replan from current observations and original task goal, with a different approach; '
                      'a blocked pose is not a waypoint already achieved.' if replan else
                      'Use measured postconditions and fresh evidence; repeated failed motion is not progress.'))
