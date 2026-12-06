





from functools import wraps
import math

from avoidance.diagnostic_core import Context
from .holding import EMPTY, HOLDING, UNKNOWN, HoldingEvidence


LOSS_CODES = frozenset((
    'HOLD_LOST_AFTER_VERIFIED', 'GRASP_CONTACT_LOST', 'OBJECT_SLIPPED',
    'TARGET_IDENTITY_DRIFT', 'EMPTY_GRASP', 'CONTACT_WITHOUT_LIFT',
))


class LegacyHoldObserver:
    def __init__(self, prim, legacy, *, observation_only=False):
        self.prim, self.legacy = prim, legacy
        self.observation_only = observation_only
        self.session = None
        self.event_cursor = len(legacy.events)
        self.ever_verified = self.lost = False
        self.diagnosis = 'HOLD_UNOBSERVABLE'
        self.checked = None
        self.table_z = None
        if legacy.prim is None:
            legacy.prim = prim
        if observation_only:
            
            
            legacy._regrasp = lambda *args, **kwargs: False

    def reset(self):
        self.legacy.hold_verified = False
        self.legacy.pick_prompt = None
        self.legacy.last_pick = None
        self.legacy.target_before = None
        self.legacy.segments.clear()
        self.legacy.pick_fail_streak = 0
        self.event_cursor = len(self.legacy.events)
        self.ever_verified = self.lost = False
        self.diagnosis = 'HOLD_UNOBSERVABLE'
        self.checked = None

    def _events(self):
        events = self.legacy.events
        for event in events[self.event_cursor:]:
            if event.get('code') == 'DIAGNOSIS':
                code = event.get('diag')
                
                
                accepted_pick = (event.get('point') == 'after_pick'
                                 and bool((self.legacy.last_pick or {}).get('success')))
                if not accepted_pick:
                    self.diagnosis = code
                    if code in LOSS_CODES:
                        self.lost = self.ever_verified
                    elif code == 'HOLD_VERIFIED' and self.legacy.hold_verified:
                        self.lost = False
            if event.get('code') in ('REGRASP_RESULT', 'GEOMETRY_GRASP_RESULT') and event.get('success'):
                self.lost = False
                self.ever_verified = True
                self.diagnosis = 'HOLD_VERIFIED'
        self.event_cursor = len(events)

    def after_tool(self, name, result, parameters):
        self.checked = None
        if name == 'reset':
            self.reset()
            return
        if name in ('pi0_pick', 'pi0_doubled'):
            if name == 'pi0_pick':
                self.legacy.last_pick = result
                self.legacy.pick_prompt = parameters.get('prompt') or self.legacy.pick_prompt
            if self.observation_only:
                self.legacy.after_pick(result if name == 'pi0_pick' else {}, name)
            if name == 'pi0_pick' and isinstance(result, dict) and result.get('success'):
                self.ever_verified = True
                self.lost = False
                self.diagnosis = 'HOLD_VERIFIED'
        elif name == 'release' or (name == 'set_gripper' and float(parameters.get('gripper', -1)) < 0):
            self.legacy.hold_verified = False
            self.ever_verified = False
            self.lost = False
            self.diagnosis = 'RELEASED'
        elif self.observation_only and name in ('move_to', 'move_pose'):
            self.verify()

    def verify(self, packet=None):
        
        if not self.legacy.hold_verified or self.legacy.terminated():
            return
        gap = self.legacy.gap()
        if gap is None or not math.isfinite(gap):
            return
        step = self.legacy._steps() if packet is None else packet.get('native_step')
        key = (step, gap, tuple(self.prim._last_obs_eef_pos),
               self.legacy.pick_prompt, self.legacy.regrasps)
        if self.checked == key:
            return
        self.checked = key
        self.ever_verified = True
        now = None
        if self.legacy.limits.finger_empty < gap < self.legacy.limits.finger_open:
            now = self.legacy._seg_target()
            if now is not None and now.follows_tool is False:
                confirm = self.legacy._seg_target()
                now = confirm
        diagnosis = self.legacy.diagnoser.diagnose(Context(
            consumed=0 if step is None else int(step), horizon=10000,
            phase='TRANSPORT', gripper_closed_command=True,
            finger_gap=gap, previous_hold_verified=True, target_now=now,
            identity_consistent=now.follows_tool if now is not None else None,
        ))
        self.diagnosis = diagnosis.code
        if diagnosis.code == 'HOLD_VERIFIED':
            self.lost = False
        elif diagnosis.code in LOSS_CODES:
            self.lost = True
        self.legacy._log('COLLISION_HOLD_DIAGNOSIS', diagnosis=diagnosis.as_dict())
        
        

    def evidence(self, packet):
        session = str(packet.get('session', ''))
        if self.session is not None and self.session != session:
            self.reset()
        self.session = session
        if self.observation_only and self.table_z is None:
            import os
            table_z = packet.get('table_z', os.environ.get('GUARDIAN_TABLE_Z'))
            if table_z is not None:
                from .legacy_support import install as install_support
                self.legacy = install_support(self.legacy, float(table_z))
                self.table_z = float(table_z)
        self._events()
        gap = self.legacy.gap()
        finite = gap is not None and math.isfinite(gap)
        previous = self.ever_verified or self.legacy.hold_verified
        if finite and gap <= self.legacy.limits.finger_empty:
            self.lost = bool(previous)
            status = EMPTY
            reason = 'HOLD_LOST_AFTER_VERIFIED' if previous else 'EMPTY_GRASP'
        elif (finite and self.legacy.limits.finger_empty < gap < self.legacy.limits.finger_open
              and self.legacy.hold_verified and not self.lost):
            self.ever_verified = True
            status, reason = HOLDING, self.diagnosis
        else:
            status, reason = UNKNOWN, self.diagnosis
        return HoldingEvidence(
            status=status, confirmed=status == HOLDING,
            held_bodies=(), possible_bodies=(),
            gripper_command=float((packet.get('hold') or {}).get('gripper_command', -1)),
            finger_gap_m=gap if finite else None, source='legacy_guardian',
            session=session, native_step=int(packet.get('native_step', -1)),
            lost_after_verified=bool(self.lost), expected_target_held=None,
            reason=reason,
        )


def observer_for(prim, legacy=None):
    observer = getattr(prim, '_legacy_hold_observer', None)
    if observer is None:
        if legacy is None:
            import guardian_avoidance_rpent
            legacy = guardian_avoidance_rpent._LEGACY
        observation_only = legacy is None
        if observation_only:
            from guardian_avoidance_rpent import legacy_module
            from .legacy_compat import install as install_compat
            legacy = install_compat(legacy_module().Guardian())
        observer = LegacyHoldObserver(prim, legacy, observation_only=observation_only)
        prim._legacy_hold_observer = observer
    return observer


def hold_packet(evidence):
    return dict(source='legacy_guardian', status=evidence.status,
                confirmed=evidence.confirmed, bodies=[], possible_bodies=[],
                gripper_command=evidence.gripper_command,
                finger_gap_m=evidence.finger_gap_m,
                lost_after_verified=evidence.lost_after_verified,
                reason=evidence.reason)


def install(primitive_class):
    
    for name in ('pi0_pick', 'pi0_doubled', 'move_to', 'move_pose',
                 'release', 'set_gripper', 'reset'):
        native = getattr(primitive_class, name, None)
        if native is None or getattr(native, '_legacy_hold_observed', False):
            continue

        @wraps(native)
        def invoke(self, *args, _native=native, _name=name, **kwargs):
            depth = getattr(self, '_legacy_hold_depth', 0)
            self._legacy_hold_depth = depth + 1
            try:
                result = _native(self, *args, **kwargs)
            finally:
                self._legacy_hold_depth = depth
            if not depth:
                import inspect
                parameters = dict(inspect.signature(_native).bind(self, *args, **kwargs).arguments)
                observer = observer_for(self)
                try:
                    observer.after_tool(_name, result, parameters)
                except Exception as exc:
                    observer.diagnosis = 'HOLD_UNOBSERVABLE'
                    observer.legacy._log('GUARDIAN_ERROR', error=repr(exc)[:200])
            return result

        invoke._legacy_hold_observed = True
        setattr(primitive_class, name, invoke)
