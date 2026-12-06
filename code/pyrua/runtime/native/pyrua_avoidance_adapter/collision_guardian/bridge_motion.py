





from pathlib import Path
import json
import numpy as np

from avoidance.vendor.collision_geometry import sample_route

PROFILE = 'bridge-achieved-segmented-v1'
SPACING_M = .04
RECOVERY_PHASES = ('RETREAT', 'DETOUR')


class MotionPolicy:
    def __init__(self, robot, out):
        self.robot, self.out = robot, Path(out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.profile = PROFILE
        self.updates = 0
        self.seen_phases = set()
        self.save()

    def save(self):
        value = dict(profile=self.profile, orientation_reference='current achieved pose',
                     phases=list(RECOVERY_PHASES), waypoint_spacing_m=SPACING_M,
                     orientation_reference_updates=self.updates,
                     physics='unchanged; robosuite version remains pinned',
                     budget='existing per-call and transaction step ceilings')
        (self.out/'motion_api.json').write_text(json.dumps(value, indent=2)+'\n')

    def before_action(self, action, phase):
        if phase not in RECOVERY_PHASES or np.any(np.asarray(action)[3:6] != 0):
            return
        inner = self.robot.env.env
        for native in inner.robots:
            for controller in native.part_controllers.values():
                if not bool(getattr(controller, 'use_ori', False)):
                    continue
                if hasattr(controller, 'input_type'):
                    if controller.input_type != 'delta':
                        raise RuntimeError('BRIDGE_MOTION_REQUIRES_DELTA_OSC')
                    controller.set_goal_update_mode('achieved')
                else:
                    if not getattr(controller, 'use_delta', False):
                        raise RuntimeError('BRIDGE_MOTION_REQUIRES_DELTA_OSC')
                    
                    
                    
                    site = controller.sim.model.site_name2id(controller.eef_name)
                    controller.goal_ori = np.asarray(
                        controller.sim.data.site_xmat[site],float).reshape(3,3).copy()
        self.updates += 1
        if phase not in self.seen_phases:
            self.seen_phases.add(phase)
            with (self.out/'motion_api_events.jsonl').open('a') as stream:
                stream.write(json.dumps(dict(event='ACHIEVED_ORIENTATION_ACTIVE',
                    phase=phase, native_step=int(self.robot.sim_steps), profile=PROFILE))+'\n')
            self.save()


def install(robot, out):
    robot._bridge_motion_policy = MotionPolicy(robot, out)
    return robot._bridge_motion_policy


def close(robot):
    policy = getattr(robot, '_bridge_motion_policy', None)
    if policy is not None:
        policy.save()
        robot._bridge_motion_policy = None


def profile(robot):
    return getattr(getattr(robot, '_bridge_motion_policy', None), 'profile', None)


def execute_segmented(prim, native_move, goal, options, native_steps):
    





    goal = np.asarray(goal, float)
    start = np.asarray(prim._last_obs_eef_pos, float).copy()
    subgoals = sample_route([start, goal], spacing=SPACING_M)[1:]
    first_step = int(native_steps())
    limit = int(options['max_steps'])
    tolerance = float(options.get('tol', .012))
    result, completed = {}, 0
    for point in subgoals:
        remaining = limit-(int(native_steps())-first_step)
        if remaining <= 0:
            break
        result = native_move(prim, point.tolist(), **dict(options, max_steps=remaining))
        actual = np.asarray(prim._last_obs_eef_pos, float)
        if np.linalg.norm(point-actual) >= tolerance:
            break
        completed += 1
    return dict(result, target_xyz=goal.tolist(),
                final_dist_m=float(np.linalg.norm(goal-prim._last_obs_eef_pos)),
                steps_used=int(native_steps())-first_step,
                motion_api=PROFILE, subgoals_completed=completed,
                subgoals_requested=len(subgoals))
