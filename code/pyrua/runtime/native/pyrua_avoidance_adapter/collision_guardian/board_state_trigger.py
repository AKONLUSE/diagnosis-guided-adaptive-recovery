
from collections import deque
import numpy as np

MODE = 'gt-held-preboard-v1'
EARLY_MODE = 'gt-grasp-clearance-v2'


def policy_for(reference):
    return dict(mode=MODE, initial_payload_z_m=float(reference['A']['pose'][2][3]),
                hold_steps=3, min_lift_m=.03, max_preboard_distance_m=.30,
                min_preboard_distance_m=.015, min_approach_progress_m=.0005,
                corridor_margin_m=.10)


def early_policy_for(reference):
    
    return dict(policy_for(reference), mode=EARLY_MODE, hold_steps=1,
                min_lift_m=0., min_approach_progress_m=0.)


class StateTrigger:
    def __init__(self, scene):
        self.policy = dict(scene['activation_policy'])
        p = self.policy
        expected = set(policy_for(dict(A=dict(pose=np.eye(4).tolist()))))
        early = p.get('mode') == EARLY_MODE
        if set(p) != expected or p['mode'] not in (MODE, EARLY_MODE):
            raise ValueError('INVALID_STATE_TRIGGER_POLICY')
        numeric = [v for k, v in p.items() if k != 'mode']
        if not np.isfinite(numeric).all() or p['hold_steps'] != (1 if early else 3):
            raise ValueError('INVALID_STATE_TRIGGER_POLICY')
        if (p['min_lift_m'] < (0. if early else .03) or p['min_preboard_distance_m'] < .01
                or p['max_preboard_distance_m'] <= p['min_preboard_distance_m']
                or p['min_approach_progress_m'] < 0
                or (not early and p['min_approach_progress_m'] == 0)
                or p['corridor_margin_m'] < 0):
            raise ValueError('INVALID_STATE_TRIGGER_POLICY')
        if early and (p['min_lift_m'] != 0. or p['min_approach_progress_m'] != 0.):
            raise ValueError('INVALID_STATE_TRIGGER_POLICY')
        self.payload = scene['payload']
        self.center = np.asarray(scene['center'], float)
        self.rotation = np.asarray(scene['rotation'], float)
        self.size = np.asarray(scene['board_size_m'], float)
        if (self.center.shape != (3,) or self.rotation.shape != (3, 3)
                or self.size.shape != (3,) or not np.isfinite(self.rotation).all()
                or not np.isfinite(self.center).all() or not np.isfinite(self.size).all()
                or np.any(self.size <= 0)
                or not np.allclose(self.rotation.T @ self.rotation, np.eye(3), atol=1e-6)
                or not np.isclose(np.linalg.det(self.rotation), 1., atol=1e-6)):
            raise ValueError('INVALID_STATE_TRIGGER_GEOMETRY')
        self.normal = self.rotation[:, 1]
        self.history = deque(maxlen=p['hold_steps'])
        self.last_step = None
        self.decision = dict(ready=False, reason='WAITING_FOR_TARGET_HOLD', hold_steps=0)

    def observe(self, state):
        step = int(state['step'])
        if step == self.last_step:
            return dict(self.decision)
        if self.last_step is not None and step != self.last_step + 1:
            self.history.clear()
        self.last_step = step
        hold = state['hold_gt']
        if not hold.get('confirmed') or self.payload not in hold.get('bodies', []):
            self.history.clear()
            self.decision = dict(ready=False, reason='WAITING_FOR_TARGET_HOLD', hold_steps=0)
            return dict(self.decision)
        position = np.asarray(state['object_poses'][self.payload], float)[:3, 3]
        eef = np.asarray(state['eef_pose'], float)[:3, 3]
        if not np.isfinite(position).all() or not np.isfinite(eef).all():
            raise ValueError('NONFINITE_STATE_TRIGGER_POSE')
        self.history.append(position.copy())
        signed = float((position - self.center) @ self.normal)
        lift = float(position[2] - self.policy['initial_payload_z_m'])
        progress = float((position - self.history[0]) @ self.normal)
        local = (np.asarray([position, eef]) - self.center) @ self.rotation
        margin = self.policy['corridor_margin_m']
        in_corridor = bool(np.any((np.abs(local[:, 0]) <= self.size[0] / 2 + margin)
                                 & (np.abs(local[:, 2]) <= self.size[2] / 2 + margin)))
        if len(self.history) < self.policy['hold_steps']:
            reason = 'WAITING_FOR_STABLE_HOLD'
        elif self.policy['mode'] == MODE and lift < self.policy['min_lift_m']:
            reason = 'WAITING_FOR_LIFT'
        elif signed >= -self.policy['min_preboard_distance_m']:
            reason = 'OUTSIDE_PREBOARD_SIDE'
        elif signed < -self.policy['max_preboard_distance_m']:
            reason = 'WAITING_FOR_PREBOARD_REGION'
        elif not in_corridor:
            reason = 'OUTSIDE_BOARD_CORRIDOR'
        elif progress < self.policy['min_approach_progress_m']:
            reason = 'WAITING_FOR_APPROACH'
        else:
            reason = 'STATE_READY'
        self.decision = dict(ready=reason == 'STATE_READY', reason=reason,
                             hold_steps=len(self.history), signed_board_distance_m=signed,
                             lift_m=lift, approach_progress_m=progress,
                             in_board_corridor=in_corridor, native_step=step)
        return dict(self.decision)
